using System.Text;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// Registry and memory-aware host for several models sharing the same devices. Models are registered by name and loaded eagerly
/// or on first use. Before a model is loaded its footprint is estimated (<see cref="IPreparedModel.Requirements"/>) and checked
/// against the live free memory of each pool minus its reserve (<see cref="ModelHostOptions.ReserveFor"/>, at least
/// the load's own placement reserve, <see cref="IPreparedModel.PlacementReserveBytes"/>); if it does not fit, the least
/// recently used idle models are unloaded, then (if the loader can) layers are offloaded to the fallback device, else the
/// request fails with <see cref="ModelDoesNotFitException"/>. Models idle for <see cref="ModelHostOptions.IdleTimeout"/> are unloaded.
/// Loads are serialized (so accounting never races); inference on loaded models is fully concurrent.
/// Thread-safe. Dispose the host to unload every model it loaded.
/// </summary>
/// <example>
/// <code>
/// using var host = new ModelHost(new ModelHostOptions { IdleTimeout = TimeSpan.FromMinutes(10) });
/// host.Register(new ModelRegistration
/// {
///     Name = "qwen3-4b",
///     Loader = new LlmChatModelLoader(loader, "qwen3-4b", "qwen3-4b-q4_k_m.gguf", loadOptions, new ChatModelOptions { Slots = 4 }),
/// });
/// using var lease = await host.AcquireAsync("qwen3-4b");   // loads on first use
/// var chat = lease.As&lt;IChatModel&gt;().Service;
/// </code>
/// </example>
public sealed class ModelHost : IDisposable
{
    private sealed class Entry(ModelRegistration reg)
    {
        public readonly ModelRegistration Reg = reg;
        public ModelState State;
        public LoadedModel? Instance;
        /// <summary>The instance an unload took over from <see cref="Instance"/> and is disposing (still reported while it frees its memory).</summary>
        public LoadedModel? Disposing;
        public IReadOnlyList<MemoryRequirement> Requirements = [];
        public long Estimated;
        public int Leases;
        public bool Draining;
        public DateTimeOffset? LoadedAt, LastUsed;
        public Task? LoadTask;
        /// <summary>Cancels the load in progress (<see cref="CancelLoad"/>, an unload, the host's disposal); kept with the loaded instance, whose
        /// model holds its token, and disposed when the instance is unloaded or the load fails.</summary>
        public CancellationTokenSource? LoadCancellation;
        /// <summary>
        /// Set (under the gate) when the load in progress was cancelled; <see cref="DoLoad"/> reads it under the gate before it publishes the
        /// instance, so a cancel that saw <see cref="ModelState.Loading"/> never lands on a loaded model's token (it discards the instance instead).
        /// </summary>
        public bool LoadCancelRequested;
        /// <summary>Callers of <see cref="M:Sharplight.Llm.Serving.Hosting.ModelHost.AcquireAsync(System.String,System.Nullable{Sharplight.Llm.Serving.Hosting.HostedModelKind},System.Threading.CancellationToken)"/> waiting for the load in progress (a <see cref="LoadAsync"/> caller cancels the load when it
        /// gives up as the last one).</summary>
        public int LoadWaiters;
        public string? Error;
        public TaskCompletionSource Changed = new(TaskCreationOptions.RunContinuationsAsynchronously);
    }

    private readonly Dictionary<string, Entry> _entries = new(StringComparer.Ordinal);
    private readonly List<string> _order = [];
    private readonly object _gate = new();
    private readonly SemaphoreSlim _loadGate = new(1, 1);
    private readonly ModelHostOptions _opt;
    private ITimer? _timer;
    private bool _disposed;
    /// <summary>Instances taken over by <see cref="BeginUnload"/> whose disposal has not finished; <see cref="Dispose"/> waits for them (under <see cref="_gate"/>).</summary>
    private int _unloadsInFlight;
    /// <summary>The losses that need a process restart (<see cref="RestartRequired"/>), one per device id, in the order they were reported (under <see cref="_gate"/>).</summary>
    private readonly List<DeviceLostException> _restartRequired = [];

    /// <summary>Creates an empty host.</summary>
    public ModelHost(ModelHostOptions? options = null)
    {
        _opt = options ?? new();
        if (_opt.IdleTimeout is not null)
        {
            EnsureTimer();
        }
    }

    private void SweepIdleLogged()
    {
        try
        {
            SweepIdle();
        }
        catch (Exception e)
        {
            _opt.Log?.Invoke("idle sweep failed: " + e.Message);
        }
    }

    private void EnsureTimer()
    {
        lock (_gate)
        {
            _timer ??= _opt.Time.CreateTimer(_ => SweepIdleLogged(), null, _opt.IdleCheckInterval, _opt.IdleCheckInterval);
        }
    }

    /// <summary>The host's policy.</summary>
    public ModelHostOptions Options => _opt;

    /// <summary>
    /// The device losses after which the driver refuses the device for the rest of the process (<see cref="DeviceLostException.RequiresRestart"/>,
    /// #744), one per device in the order they were reported; empty while none happened. Once a loss is listed it stays: the models of that
    /// device fail every request until the process is restarted, so health checks report it (a supervisor or orchestrator should restart the
    /// process). Added by a load or a device loss failing with such an exception, or by the owner of the devices (<see cref="ReportRestartRequired"/>).
    /// </summary>
    public IReadOnlyList<DeviceLostException> RestartRequired
    {
        get
        {
            lock (_gate)
            {
                return [.. _restartRequired];
            }
        }
    }

    /// <summary>
    /// Records a device loss that needs a process restart (<see cref="RestartRequired"/>), e.g. found by the owner of the devices when it reopens
    /// a lost device. The first report of a device logs it and calls <see cref="ModelHostOptions.RestartRequired"/> (outside the host's locks);
    /// later reports of the same device are ignored.
    /// </summary>
    /// <param name="loss">The loss; its <see cref="DeviceLostException.RequiresRestart"/> need not be set (the caller decides).</param>
    /// <returns>True when the device was not reported before.</returns>
    public bool ReportRestartRequired(DeviceLostException loss)
    {
        ArgumentNullException.ThrowIfNull(loss);
        string device = RestartDeviceKey(loss);
        lock (_gate)
        {
            if (_restartRequired.Any(known => RestartDeviceKey(known) == device))
            {
                return false;
            }

            _restartRequired.Add(loss);
        }

        _opt.Log?.Invoke($"Device {device} cannot be used again by this process ({loss.Details}); restart the process.");
        try
        {
            _opt.RestartRequired?.Invoke(loss);
        }
        catch (Exception ex)
        {
            _opt.Log?.Invoke("RestartRequired handler failed: " + ex.Message);
        }

        RaiseChanged();
        return true;
    }

    /// <summary>The id of a lost device (<c>provider:index</c>, else its name), which <see cref="ReportRestartRequired"/> keeps one loss per.</summary>
    /// <param name="loss">The loss.</param>
    public static string RestartDeviceKey(DeviceLostException loss)
    {
        ArgumentNullException.ThrowIfNull(loss);
        return loss.Info is { } info ? $"{info.Provider}:{info.Index}" : loss.Device;
    }

    /// <summary>Reports <paramref name="error"/> when it is (or wraps) a loss that needs a process restart.</summary>
    private void ReportIfRestartRequired(Exception? error)
    {
        if (DeviceLostException.Find(error) is { RequiresRestart: true } loss)
        {
            ReportRestartRequired(loss);
        }
    }

    /// <summary>
    /// Raised after a model was registered or removed, changed its state, or gained or lost a lease. Raised on a thread-pool thread
    /// (never under the host's locks), possibly coalesced and out of order: handlers re-read <see cref="List"/>. Exceptions of
    /// handlers are logged (<see cref="ModelHostOptions.Log"/>) and otherwise ignored.
    /// </summary>
    public event EventHandler? ModelsChanged;

    private void RaiseChanged()
    {
        if (ModelsChanged is { } handler)
        {
            ThreadPool.QueueUserWorkItem(_ =>
            {
                try
                {
                    handler(this, EventArgs.Empty);
                }
                catch (Exception e)
                {
                    _opt.Log?.Invoke("ModelsChanged handler failed: " + e.Message);
                }
            });
        }
    }

    // ---- registry ---------------------------------------------------------------------------------------------------

    /// <summary>Registers a model; it is loaded on first use (or at startup unless it is <see cref="ModelRegistration.Lazy"/>).</summary>
    /// <exception cref="ArgumentException">The registration has no name.</exception>
    /// <exception cref="InvalidOperationException">The name is already registered.</exception>
    public void Register(ModelRegistration registration)
    {
        if (string.IsNullOrWhiteSpace(registration.Name))
        {
            throw new ArgumentException("A model needs a name.");
        }

        lock (_gate)
        {
            if (!_entries.TryAdd(registration.Name, new Entry(registration)))
            {
                throw new InvalidOperationException($"A model named '{registration.Name}' is already registered.");
            }

            _order.Add(registration.Name);
        }
        RaiseChanged();
        if (registration.IdleTimeout is not null)
        {
            EnsureTimer();
        }
    }

    /// <summary>Registers a model that is already loaded (pinned: kept loaded and never evicted; <paramref name="instance"/> is disposed with the host).</summary>
    /// <param name="name">The name clients request.</param>
    /// <param name="instance">The loaded model.</param>
    /// <param name="description">Free text shown in listings, or null.</param>
    public void Adopt(string name, LoadedModel instance, string? description = null)
    {
        ArgumentNullException.ThrowIfNull(instance);
        Register(new ModelRegistration { Name = name, Loader = new AdoptedLoader(instance.Kind), Pinned = true, Description = description });
        lock (_gate)
        {
            var e = _entries[name];
            e.Instance = instance;
            e.LoadedAt = e.LastUsed = _opt.Time.GetUtcNow();
            SetState(e, ModelState.Loaded);
        }
    }

    /// <summary>
    /// Registers a chat service built elsewhere as a loaded, pinned chat model (<see cref="IChatModel"/>); the caller keeps ownership of its
    /// engine and model, so the host never disposes them.
    /// </summary>
    /// <param name="name">The name clients request.</param>
    /// <param name="service">The chat service.</param>
    /// <param name="description">Free text shown in listings, or null.</param>
    public void Adopt(string name, ModelService service, string? description = null)
    {
        ArgumentNullException.ThrowIfNull(service);
        Adopt(name, ChatModelInstance.Wrap(service), description);
    }

    /// <summary>
    /// Whether the host can load the model again: not an adopted one, whose owner replaces it. Such a model stays registered after its device
    /// was lost, so that requests keep failing with the loss (<see cref="LoadedModel.DeviceLost"/>) instead of a failed reload.
    /// </summary>
    private static bool Reloadable(Entry e) => e.Reg.Loader is not AdoptedLoader;

    private sealed class AdoptedLoader(HostedModelKind kind) : IHostedModelLoader
    {
        public HostedModelKind Kind => kind;
        public IPreparedModel Prepare(CancellationToken cancellationToken) => throw new InvalidOperationException("An adopted model cannot be reloaded after it was unloaded.");
    }

    /// <summary>True when a model is registered under <paramref name="name"/>.</summary>
    public bool Contains(string name)
    {
        lock (_gate)
        {
            return _entries.ContainsKey(name);
        }
    }

    /// <summary>Name of the first registered model of <paramref name="kind"/> (used when a request names no model).</summary>
    public string? DefaultName(HostedModelKind kind = HostedModelKind.Chat)
    {
        lock (_gate)
        {
            return _order.FirstOrDefault(n => _entries[n].Reg.Kind == kind);
        }
    }

    /// <summary>Snapshot of all registered models in registration order.</summary>
    public IReadOnlyList<ModelInfo> List()
    {
        lock (_gate)
        {
            return [.. _order.Select(n => Snapshot(_entries[n]))];
        }
    }

    /// <summary>Currently loaded models and their instances (for metrics; instances may be unloaded at any time, hold a lease to use one).</summary>
    public IReadOnlyList<(string Name, LoadedModel Instance)> LoadedInstances()
    {
        lock (_gate)
        {
            return [.. _order.Select(n => _entries[n]).Where(e => e.State == ModelState.Loaded && e.Instance is not null).Select(e => (e.Reg.Name, e.Instance!))];
        }
    }

    /// <summary>The state of one model, or null when it is not registered.</summary>
    public ModelInfo? Get(string name)
    {
        lock (_gate)
        {
            return _entries.TryGetValue(name, out var e) ? Snapshot(e) : null;
        }
    }

    private ModelInfo Snapshot(Entry e) => new(e.Reg.Name, e.Reg.Kind, e.State, e.Reg.Pinned, e.Reg.Lazy,
        (e.Instance ?? e.Disposing)?.ResidentBytes is > 0 and var r ? r : 0, e.Estimated, e.Leases, e.LoadedAt, e.LastUsed, e.Error, e.Reg.Description,
        [.. e.Requirements.Select(q => q.Domain.Id).Distinct(StringComparer.Ordinal)]);

    /// <summary>
    /// Current memory figures of every pool any registered model has used or declared (after at least one load attempt). A pool whose device
    /// was lost has no figures and is left out: a model's requirements keep the lost device until a reload succeeds, and on CUDA the reload
    /// fails for the rest of the process (#690), so status, metrics and admission must not fail with it.
    /// </summary>
    public IReadOnlyList<(IMemoryDomain Domain, Sharplight.Runtime.DeviceMemoryInfo Info)> MemoryPools()
    {
        lock (_gate)
        {
            var pools = new List<(IMemoryDomain Domain, Sharplight.Runtime.DeviceMemoryInfo Info)>();
            // Every domain, not one per id: another model's domain of the reopened device has the figures the lost one cannot give.
            foreach (var domain in _entries.Values.SelectMany(e => e.Requirements).Select(r => r.Domain).Distinct())
            {
                if (pools.Any(pool => pool.Domain.Id == domain.Id))
                {
                    continue;
                }

                try
                {
                    pools.Add((domain, domain.GetMemoryInfo()));
                }
                catch (Exception e) when (e is DeviceLostException or ObjectDisposedException)
                {
                    // The lost (or closed) device of a model that was unloaded after the loss.
                }
            }

            return pools;
        }
    }

    // ---- acquiring ----------------------------------------------------------------------------------------------------

    /// <summary>
    /// Returns a lease on the model, loading it first when needed (waiting for a load already in progress). Throws
    /// <see cref="ModelNotFoundException"/> for an unknown name and <see cref="ModelDoesNotFitException"/> when it cannot be made to fit.
    /// </summary>
    public Task<ModelLease> AcquireAsync(string name, HostedModelKind? kind = null, CancellationToken cancellationToken = default)
        => AcquireAsync(name, kind, cancelLoadWhenLast: false, cancellationToken);

    /// <summary>Returns a lease like <see cref="AcquireAsync(string, HostedModelKind?, CancellationToken)"/>.</summary>
    /// <param name="name">The registered name.</param>
    /// <param name="kind">The expected kind, or <see langword="null"/>.</param>
    /// <param name="cancelLoadWhenLast">When <paramref name="cancellationToken"/> ends the wait for a load in progress and no other caller waits for
    /// it any more, cancel that load too (<see cref="LoadAsync"/>); requests only stop waiting, so a client that gives up does not throw away a load
    /// the next request would need again.</param>
    /// <param name="cancellationToken">Ends the wait.</param>
    private async Task<ModelLease> AcquireAsync(string name, HostedModelKind? kind, bool cancelLoadWhenLast, CancellationToken cancellationToken)
    {
        Entry e;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _entries.TryGetValue(name, out e!);
        }
        e ??= ResolveEntry(name) ?? throw new ModelNotFoundException(name);
        if (kind is { } k && e.Reg.Kind != k)
        {
            throw new ModelKindMismatchException(name, e.Reg.Kind, k);
        }

        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Task wait;
            bool waitsForLoad = false;
            (LoadedModel? Instance, DeviceLostException Lost)? lostUnload = null;
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (e.State == ModelState.Loaded && !e.Draining && Reloadable(e) && e.Instance!.DeviceLost is { } lost)
                {
                    // Its device is gone: unload it (leases still held fail on their own) and load it again on the next pass.
                    lostUnload = (BeginUnload(e), lost);
                    wait = Task.CompletedTask;
                }
                else if (e.State == ModelState.Loaded && !e.Draining)
                {
                    e.Leases++;
                    e.LastUsed = _opt.Time.GetUtcNow();
                    return new ModelLease(name, e.Instance!, () => Release(e));
                }
                else if (e.State == ModelState.Loading)
                {
                    wait = e.LoadTask!;
                    waitsForLoad = true;
                    e.LoadWaiters++;
                }
                else if (e.State is ModelState.Unloaded or ModelState.Failed)
                {
                    SetState(e, ModelState.Loading);
                    e.Error = null;
                    e.LoadCancelRequested = false;
                    e.LoadWaiters = 0;
                    var cancellation = e.LoadCancellation = new CancellationTokenSource();
                    // A load compiles and uploads for seconds to minutes: a thread of its own, not one of the host's pool (#386).
                    wait = e.LoadTask = Task.Factory.StartNew(() => DoLoad(e, cancellation.Token), CancellationToken.None, TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
                    waitsForLoad = true;
                    e.LoadWaiters++;
                }
                else
                {
                    wait = e.Changed.Task;   // loaded but draining, or unloading: wait, then retry (which reloads)
                }
            }
            if (lostUnload is { } unload)
            {
                UnloadLost(e, unload.Instance, unload.Lost);
                continue;
            }

            if (!waitsForLoad)
            {
                await wait.WaitAsync(cancellationToken).ConfigureAwait(false);
                continue;
            }

            try
            {
                await wait.WaitAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested && !wait.IsCompleted)
            {
                CancellationTokenSource? cancel = null;
                lock (_gate)
                {
                    if (--e.LoadWaiters == 0 && cancelLoadWhenLast && e.LoadTask == wait && e.State == ModelState.Loading)
                    {
                        cancel = RequestCancelLoad(e);
                    }
                }

                if (cancel is not null)
                {
                    Cancel(cancel);
                }

                throw;
            }
            catch
            {
                lock (_gate)
                {
                    e.LoadWaiters--;
                }

                throw;
            }

            lock (_gate)
            {
                e.LoadWaiters--;
            }
        }
    }

    // caller holds _gate
    /// <summary>Marks the load in progress cancelled (<see cref="Entry.LoadCancelRequested"/>) and returns its source to cancel outside the gate.</summary>
    private static CancellationTokenSource? RequestCancelLoad(Entry e)
    {
        if (e.LoadCancellation is null)
        {
            return null;
        }

        e.LoadCancelRequested = true;
        return e.LoadCancellation;
    }

    /// <summary>
    /// Disposes the instance of a model whose device was lost (<see cref="BeginUnload"/> took it over), records the loss as the model's error and
    /// tells <see cref="ModelHostOptions.DeviceLost"/>, so that the next load opens a new device.
    /// </summary>
    private void UnloadLost(Entry e, LoadedModel? instance, DeviceLostException lost)
    {
        _opt.Log?.Invoke($"Model '{e.Reg.Name}' lost its device ({lost.Message}); unloading it to load it again.");
        try
        {
            FinishUnload(e, instance);
        }
        catch (Exception ex)
        {
            // Releasing what a lost device held may fail; the instance is gone either way.
            _opt.Log?.Invoke($"Releasing model '{e.Reg.Name}' after its device was lost failed: {ex.Message}");
        }

        lock (_gate)
        {
            if (e.State == ModelState.Unloaded)
            {
                e.Error = lost.Message;
            }
        }

        try
        {
            _opt.DeviceLost?.Invoke(e.Reg.Name, lost);
        }
        catch (Exception ex)
        {
            _opt.Log?.Invoke("DeviceLost handler failed: " + ex.Message);
        }

        ReportIfRestartRequired(lost);
    }

    /// <summary>Registers <paramref name="name"/> through <see cref="ModelHostOptions.Resolve"/>; null when it cannot be resolved.</summary>
    private Entry? ResolveEntry(string name)
    {
        if (_opt.Resolve?.Invoke(name) is not { } registration)
        {
            return null;
        }

        if (registration.Name != name)
        {
            throw new InvalidOperationException($"The resolver returned a registration named '{registration.Name}' for '{name}'.");
        }

        try
        {
            Register(registration);
        }
        catch (InvalidOperationException)
        {
            // Registered concurrently by another request: use that one.
        }

        lock (_gate)
        {
            return _entries.GetValueOrDefault(name);
        }
    }

    /// <summary>
    /// Unloads a model like <see cref="UnloadAsync"/> (pinned ones too) and removes its registration, so the name is unknown again
    /// (or resolved anew through <see cref="ModelHostOptions.Resolve"/>). Returns false when it was not registered.
    /// </summary>
    /// <param name="name">The registered name.</param>
    /// <param name="drainTimeout">How long running requests may take, or <see langword="null"/> for <see cref="ModelHostOptions.UnloadDrainTimeout"/>.</param>
    /// <param name="force">Cut running requests off after the timeout instead of throwing.</param>
    /// <param name="cancellationToken">Stops waiting for a load in progress or for running requests; the model stays loaded.</param>
    /// <returns>False when the name was not registered.</returns>
    /// <exception cref="ModelBusyException">Requests did not finish in time and <paramref name="force"/> is false.</exception>
    public async Task<bool> UnregisterAsync(string name, TimeSpan? drainTimeout = null, bool force = false, CancellationToken cancellationToken = default)
    {
        Entry? e;
        lock (_gate)
        {
            if (!_entries.TryGetValue(name, out e))
            {
                return false;
            }
        }

        await UnloadAsync(name, drainTimeout, force || e.Reg.Pinned, cancellationToken).ConfigureAwait(false);
        lock (_gate)
        {
            if (_entries.TryGetValue(name, out var current) && current == e && e.State is ModelState.Unloaded or ModelState.Failed)
            {
                _entries.Remove(name);
                _order.Remove(name);
            }
        }

        RaiseChanged();
        return true;
    }

    private void Release(Entry e)
    {
        lock (_gate)
        {
            e.Leases--;
            e.LastUsed = _opt.Time.GetUtcNow();
            Signal(e);
        }
    }

    // caller holds _gate
    private void SetState(Entry e, ModelState s)
    {
        e.State = s;
        Signal(e);
    }
    private void Signal(Entry e)
    {
        var old = e.Changed;
        e.Changed = new(TaskCreationOptions.RunContinuationsAsynchronously);
        old.TrySetResult();
        RaiseChanged();
    }

    // ---- loading ----------------------------------------------------------------------------------------------------

    /// <summary>Loads a model now (no-op when loaded).</summary>
    /// <remarks>
    /// <paramref name="cancellationToken"/> ends the wait; when no other caller (a request, another <see cref="LoadAsync"/>) waits for the load in
    /// progress any more, it also cancels that load like <see cref="CancelLoad"/>. A request's own token (<see cref="AcquireAsync(string, HostedModelKind?, CancellationToken)"/>)
    /// only ends its wait.
    /// </remarks>
    public async Task LoadAsync(string name, CancellationToken cancellationToken = default)
    {
        using var lease = await AcquireAsync(name, null, cancelLoadWhenLast: true, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Loads every model registered without <see cref="ModelRegistration.Lazy"/>, one after another; throws on the first that cannot load.</summary>
    public async Task LoadStartupModelsAsync(CancellationToken cancellationToken = default)
    {
        string[] names;
        lock (_gate)
        {
            names = [.. _order.Where(n => !_entries[n].Reg.Lazy)];
        }

        foreach (var n in names)
        {
            await LoadAsync(n, cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Cancels the load of <paramref name="name"/> in progress, also one still waiting for an earlier load to finish: the load stops at its next
    /// check (between load stages, compilations, segments, kernels and weight uploads), releases what it allocated and leaves the model
    /// <see cref="ModelState.Unloaded"/>; its waiters get <see cref="ModelLoadCanceledException"/>. A later request loads it again.
    /// </summary>
    /// <param name="name">The registered name.</param>
    /// <returns>Whether a load was in progress.</returns>
    public bool CancelLoad(string name)
    {
        CancellationTokenSource? cancellation;
        lock (_gate)
        {
            cancellation = _entries.TryGetValue(name, out var e) && e.State == ModelState.Loading ? RequestCancelLoad(e) : null;
        }

        return cancellation is not null && Cancel(cancellation);
    }

    /// <summary>Cancels a load's source, which a load that just failed may have disposed (then there is nothing left to cancel).</summary>
    private static bool Cancel(CancellationTokenSource cancellation)
    {
        try
        {
            cancellation.Cancel();
            return true;
        }
        catch (ObjectDisposedException)
        {
            return false;
        }
    }

    private void DoLoad(Entry e, CancellationToken cancellationToken)
    {
        try
        {
            _loadGate.Wait(cancellationToken);
        }
        catch (OperationCanceledException)
        {
            var canceled = new ModelLoadCanceledException(e.Reg.Name);
            FailLoad(e, null, canceled);
            throw canceled;
        }

        IPreparedModel? prepared = null;
        try
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            prepared = e.Reg.Loader.Prepare(cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            long? limit = Admit(e, prepared);
            var instance = prepared.Load(limit, cancellationToken);
            bool canceled;
            lock (_gate)
            {
                // A cancel that saw the load in progress (CancelLoad, an unload, LoadAsync's token) but whose Cancel() has not run yet:
                // drop the instance instead of publishing one whose token is about to be cancelled.
                canceled = e.LoadCancelRequested;
                if (!canceled)
                {
                    e.Instance = instance;
                    e.Requirements = prepared.Requirements;
                    e.Estimated = prepared.Requirements.Sum(r => r.Bytes);
                    e.LoadedAt = e.LastUsed = _opt.Time.GetUtcNow();
                    SetState(e, ModelState.Loaded);
                }
            }

            if (canceled)
            {
                instance.Dispose();
                throw new ModelLoadCanceledException(e.Reg.Name);
            }

            _opt.Log?.Invoke($"Model '{e.Reg.Name}' loaded in {sw.ElapsedMilliseconds} ms (estimated {e.Estimated / 1048576.0:F0} MiB, resident {instance.ResidentBytes / 1048576.0:F0} MiB{(limit is null ? "" : ", fitted to the free memory")}).");
        }
        catch (ModelLoadCanceledException canceled)
        {
            FailLoad(e, prepared, canceled);
            throw;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            var canceled = new ModelLoadCanceledException(e.Reg.Name);
            FailLoad(e, prepared, canceled);
            throw canceled;
        }
        catch (Exception ex)
        {
            FailLoad(e, prepared, ex);
            throw;
        }
        finally
        {
            prepared?.Dispose();
            _loadGate.Release();
        }
    }

    /// <summary>
    /// Records a load that did not finish: <see cref="ModelState.Unloaded"/> without an error when it was cancelled
    /// (<see cref="ModelLoadCanceledException"/>), otherwise <see cref="ModelState.Failed"/> with the error.
    /// </summary>
    private void FailLoad(Entry e, IPreparedModel? prepared, Exception ex)
    {
        bool canceled = ex is ModelLoadCanceledException;
        CancellationTokenSource? cancellation;
        lock (_gate)
        {
            e.Error = canceled ? null : ex.Message;
            if (prepared is not null)
            {
                e.Requirements = prepared.Requirements;
                e.Estimated = prepared.Requirements.Sum(r => r.Bytes);
            }
            cancellation = e.LoadCancellation;
            e.LoadCancellation = null;
            cancellation?.Dispose();
            SetState(e, canceled ? ModelState.Unloaded : ModelState.Failed);
        }
        _opt.Log?.Invoke(canceled ? $"Model '{e.Reg.Name}': the load was cancelled." : $"Model '{e.Reg.Name}' failed to load: {ex.Message}");
        if (!canceled)
        {
            ReportIfRestartRequired(ex);
        }
    }

    /// <summary>Makes room for <paramref name="p"/> (evicting idle models); returns the primary-device limit when the model must be loaded partly offloaded.</summary>
    private long? Admit(Entry self, IPreparedModel p)
    {
        string name = self.Reg.Name;
        if (_opt.MaxLoadedModels > 0)
        {
            while (LoadedCount() >= _opt.MaxLoadedModels)
            {
                if (!EvictOne(null, self))
                {
                    throw new ModelBusyException(name, $"{LoadedCount()} models are loaded (limit {_opt.MaxLoadedModels}) and none of them is idle: {Busy()}");
                }
            }
        }

        long? limit = null;
        for (int i = 0; i < p.Requirements.Count; i++)
        {
            var req = p.Requirements[i];
            while (true)
            {
                // The host's reserve (room for other applications) bounds every load; an unlimited load also needs the reserve its own
                // compilations keep free (#2414): with a smaller host reserve, a model admitted on its estimate alone fails in placement.
                long hostReserve = _opt.ReserveFor(req.Domain);
                long reserve = Math.Max(hostReserve, p.PlacementReserveBytes);
                long free = req.Domain.PlacementAvailable;
                if (free - reserve >= req.Bytes)
                {
                    break;
                }

                long avail = free - hostReserve;

                if (EvictOne(req.Domain, self))
                {
                    continue;
                }

                if (i == 0 && p.ShrinkableTo is { } least && avail >= least)
                {
                    limit = avail;
                    _opt.Log?.Invoke($"Model '{name}' needs {req.Bytes / 1048576.0:F0} MiB on {req.Domain.Name} with its default caches; {avail / 1048576.0:F0} MiB are free, so its caches shrink to fit.");
                    break;
                }

                if (i == 0 && p.CanOffload)
                {
                    limit = Math.Max(0, avail);
                    _opt.Log?.Invoke($"Model '{name}' needs {req.Bytes / 1048576.0:F0} MiB on {req.Domain.Name} but only {Math.Max(0, avail) / 1048576.0:F0} MiB are free; offloading layers.");
                    break;
                }
                var memory = req.Domain.GetMemoryInfo();
                throw new ModelDoesNotFitException(name, req.Bytes, free - reserve, reserve,
                    $"Pool {req.Domain.Name}: {memory}.{UnifiedMemory.RefusalNote(req.Domain.Name, memory, req.Bytes + reserve)} Loaded: {Loaded()}. Free memory (stop other models or applications), lower the context/slots, or configure a CPU fallback to offload layers.");
            }
        }
        return limit;
    }

    private int LoadedCount()
    {
        lock (_gate)
        {
            return _entries.Values.Count(x => x.State is ModelState.Loaded or ModelState.Unloading);
        }
    }
    private string Busy()
    {
        lock (_gate)
        {
            return string.Join(", ", _entries.Values.Where(x => x.State == ModelState.Loaded).Select(x => $"{x.Reg.Name} ({x.Leases} active)"));
        }
    }
    private string Loaded()
    {
        lock (_gate)
        {
            var l = _entries.Values.Where(x => x.State == ModelState.Loaded).Select(x => $"{x.Reg.Name} {x.Instance!.ResidentBytes / 1048576} MiB{(x.Leases > 0 || x.Reg.Pinned ? " [in use]" : "")}").ToList();
            return l.Count == 0 ? "none" : string.Join(", ", l);
        }
    }

    /// <summary>Unloads the least recently used evictable model (optionally one holding memory in <paramref name="domain"/>). False when there is none.</summary>
    private bool EvictOne(IMemoryDomain? domain, Entry requester)
    {
        Entry? victim = null;
        LoadedModel? instance;
        lock (_gate)
        {
            foreach (var x in _entries.Values)
            {
                if (x == requester || x.State != ModelState.Loaded || x.Leases > 0 || x.Draining || x.Reg.Pinned || !x.Instance!.IsIdle)
                {
                    continue;
                }

                if (domain is not null && !x.Requirements.Any(r => r.Domain.Id == domain.Id))
                {
                    continue;
                }

                if (victim is null || x.LastUsed < victim.LastUsed)
                {
                    victim = x;
                }
            }
            if (victim is null)
            {
                return false;
            }

            instance = BeginUnload(victim);
        }
        _opt.Log?.Invoke($"Evicting model '{victim.Reg.Name}' to free memory.");
        FinishUnload(victim, instance);
        return true;
    }

    /// <summary>
    /// Marks <paramref name="e"/> unloading and takes its instance over (call under <see cref="_gate"/>), so that exactly one caller disposes it
    /// (an unload, an eviction, the idle sweep or <see cref="Dispose"/>) and <see cref="Dispose"/> waits until the disposal has finished.
    /// </summary>
    private LoadedModel? BeginUnload(Entry e)
    {
        SetState(e, ModelState.Unloading);
        var instance = e.Instance;
        e.Instance = null;
        if (instance is not null)
        {
            e.Disposing = instance;
            _unloadsInFlight++;
        }

        return instance;
    }

    /// <summary>Disposes the instance <see cref="BeginUnload"/> took over and marks <paramref name="e"/> unloaded.</summary>
    private void FinishUnload(Entry e, LoadedModel? instance)
    {
        try
        {
            instance?.Dispose();
        }
        finally
        {
            lock (_gate)
            {
                e.Draining = false;
                e.LoadCancellation?.Dispose();
                e.LoadCancellation = null;
                SetState(e, ModelState.Unloaded);
                if (instance is not null)
                {
                    e.Disposing = null;
                    _unloadsInFlight--;
                    Monitor.PulseAll(_gate);
                }
            }
        }
    }

    // ---- unloading --------------------------------------------------------------------------------------------------

    /// <summary>
    /// Unloads a model and frees its device memory. New requests wait while running ones drain (up to <paramref name="drainTimeout"/>,
    /// default <see cref="ModelHostOptions.UnloadDrainTimeout"/>); if they do not finish, <paramref name="force"/> cuts them off,
    /// otherwise <see cref="ModelBusyException"/> is thrown and the model stays loaded. Returns false when it was not loaded. A load in
    /// progress is cancelled (<see cref="CancelLoad"/>; a pinned model's only with <paramref name="force"/>, otherwise the load is waited out)
    /// and the call returns once it has released what it allocated.
    /// </summary>
    /// <param name="name">The registered name.</param>
    /// <param name="drainTimeout">How long running requests may take, or <see langword="null"/> for <see cref="ModelHostOptions.UnloadDrainTimeout"/>.</param>
    /// <param name="force">Cut running requests off after the timeout instead of throwing.</param>
    /// <param name="cancellationToken">Stops waiting for a load in progress or for running requests; the model stays loaded (a load in progress
    /// is cancelled regardless).</param>
    /// <returns>False when the model was not loaded.</returns>
    /// <exception cref="ModelNotFoundException">No model has this name.</exception>
    /// <exception cref="ModelBusyException">Requests did not finish in time and <paramref name="force"/> is false.</exception>
    public async Task<bool> UnloadAsync(string name, TimeSpan? drainTimeout = null, bool force = false, CancellationToken cancellationToken = default)
    {
        Entry e;
        lock (_gate)
        {
            if (!_entries.TryGetValue(name, out e!))
            {
                throw new ModelNotFoundException(name);
            }
        }
        // Cancel a load in progress (a pinned model's only when forced) and wait until it has released what it allocated.
        Task? loading;
        CancellationTokenSource? cancel;
        lock (_gate)
        {
            loading = e.State == ModelState.Loading ? e.LoadTask : null;
            cancel = loading is not null && (force || !e.Reg.Pinned) ? RequestCancelLoad(e) : null;
        }

        if (cancel is not null)
        {
            Cancel(cancel);
        }

        if (loading is not null)
        {
            try
            {
                await loading.WaitAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (Exception) when (!cancellationToken.IsCancellationRequested)
            {
                // A failed load is reported to its own caller; the unload proceeds regardless.
            }
        }

        var deadline = _opt.Time.GetUtcNow() + (drainTimeout ?? _opt.UnloadDrainTimeout);
        lock (_gate)
        {
            if (e.State != ModelState.Loaded)
            {
                return false;
            }

            if (e.Reg.Pinned && !force)
            {
                throw new ModelBusyException(name, "it is pinned.");
            }

            e.Draining = true;
            Signal(e);
        }
        LoadedModel? instance;
        try
        {
            while (true)
            {
                Task wait;
                lock (_gate)
                {
                    if (e.State != ModelState.Loaded)
                    {
                        return false;   // unloaded meanwhile (the host was disposed)
                    }

                    if (e.Leases == 0)
                    {
                        instance = BeginUnload(e);
                        break;
                    }
                    wait = e.Changed.Task;
                }
                var left = deadline - _opt.Time.GetUtcNow();
                bool timedOut = left <= TimeSpan.Zero || await Task.WhenAny(wait, Task.Delay(left, cancellationToken)).ConfigureAwait(false) != wait;
                cancellationToken.ThrowIfCancellationRequested();
                if (timedOut)
                {
                    lock (_gate)
                    {
                        if (e.State != ModelState.Loaded)
                        {
                            return false;
                        }

                        if (e.Leases == 0 || force)
                        {
                            instance = BeginUnload(e);
                            break;
                        }
                    }

                    throw new ModelBusyException(name, $"{e.Leases} request(s) still running.");
                }
            }
        }
        catch
        {
            lock (_gate)
            {
                if (e.State == ModelState.Loaded)
                {
                    e.Draining = false;
                    Signal(e);
                }
            }

            throw;
        }
        await Task.Factory.StartNew(() => FinishUnload(e, instance), CancellationToken.None, TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default).ConfigureAwait(false);
        return true;
    }

    /// <summary>
    /// Unloads every model that has been idle longer than its timeout, and every model whose device was lost (<see cref="LoadedModel.DeviceLost"/>).
    /// Called by the host's timer (and by tests).
    /// </summary>
    internal int SweepIdle()
    {
        var now = _opt.Time.GetUtcNow();
        List<(Entry Entry, LoadedModel? Instance)> victims = [];
        List<(Entry Entry, LoadedModel? Instance, DeviceLostException Lost)> lost = [];
        lock (_gate)
        {
            foreach (var x in _entries.Values)
            {
                if (x.State == ModelState.Loaded && !x.Draining && Reloadable(x) && x.Instance!.DeviceLost is { } loss)
                {
                    // Of no use any more, pinned or not: the next request loads it again on a reopened device.
                    lost.Add((x, BeginUnload(x), loss));
                    continue;
                }

                var to = x.Reg.IdleTimeout ?? _opt.IdleTimeout;
                if (to is null || x.State != ModelState.Loaded || x.Leases > 0 || x.Draining || x.Reg.Pinned || !x.Instance!.IsIdle)
                {
                    continue;
                }

                if (now - (x.LastUsed ?? x.LoadedAt ?? now) < to)
                {
                    continue;
                }

                victims.Add((x, BeginUnload(x)));
            }
        }
        foreach (var (victim, instance) in victims)
        {
            _opt.Log?.Invoke($"Unloading idle model '{victim.Reg.Name}'.");
            FinishUnload(victim, instance);
        }

        foreach (var (victim, instance, loss) in lost)
        {
            UnloadLost(victim, instance, loss);
        }

        return victims.Count + lost.Count;
    }

    // ---- reporting / lifetime -----------------------------------------------------------------------------------------

    /// <summary>One-paragraph description of the models and memory pools (for logs).</summary>
    internal string Describe()
    {
        var sb = new StringBuilder();
        foreach (var m in List())
        {
            sb.AppendLine($"  {m.Name} [{m.Kind}] {m.State}{(m.State == ModelState.Loaded ? $" {m.ResidentBytes / 1048576} MiB" : "")}{(m.Error is null ? "" : " error: " + m.Error)}");
        }

        foreach (var (d, i) in MemoryPools())
        {
            sb.AppendLine($"  {d.Name}: {i}");
        }

        return sb.ToString().TrimEnd();
    }

    /// <summary>Drains every loaded model (waiting up to <paramref name="timeout"/> for running requests), so a host can stop gracefully.</summary>
    /// <param name="timeout">How long to wait for running requests.</param>
    /// <param name="cancellationToken">Stops waiting.</param>
    /// <returns>True when every model's running work finished in time (<see cref="LoadedModel.DrainAsync"/>).</returns>
    public async Task<bool> DrainAsync(TimeSpan timeout, CancellationToken cancellationToken = default)
    {
        List<LoadedModel> all;
        lock (_gate)
        {
            all = [.. _entries.Values.Where(x => x.Instance is not null).Select(x => x.Instance!)];
        }

        var drained = await Task.WhenAll(all.Select(m => m.DrainAsync(timeout, cancellationToken))).ConfigureAwait(false);
        return drained.All(done => done);
    }

    /// <summary>
    /// Unloads every loaded model (cancelling running requests) and stops the idle timer. Returns once every model's memory is freed: unloads
    /// already in progress (<see cref="UnloadAsync"/>, evictions, the idle sweep) are waited for, never repeated, so the process can exit after it.
    /// </summary>
    public void Dispose()
    {
        List<CancellationTokenSource> loads;
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            loads = [.. _entries.Values.Where(e => e.State == ModelState.Loading && e.LoadCancellation is not null).Select(e => RequestCancelLoad(e)!)];
        }
        _timer?.Dispose();
        foreach (var cancellation in loads)
        {
            Cancel(cancellation);
        }

        _loadGate.Wait();   // let a load in progress stop
        try
        {
            List<(Entry Entry, LoadedModel Instance)> loaded = [];
            lock (_gate)
            {
                foreach (var e in _entries.Values)
                {
                    if (e.Instance is not null)
                    {
                        loaded.Add((e, BeginUnload(e)!));
                    }
                }
            }

            List<Exception> errors = [];
            foreach (var (e, instance) in loaded)
            {
                try
                {
                    FinishUnload(e, instance);
                }
                catch (Exception ex)
                {
                    errors.Add(ex);
                }
            }

            lock (_gate)
            {
                while (_unloadsInFlight > 0)
                {
                    Monitor.Wait(_gate);
                }
            }

            if (errors.Count > 0)
            {
                throw new AggregateException("Models failed to unload.", errors);
            }
        }
        finally
        {
            _loadGate.Release();
        }
    }
}
