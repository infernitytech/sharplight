using System.Collections.Concurrent;
using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.Audio;
using Sharplight.Hosting;
using Sharplight.Hosting.Fit;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Storage;

namespace Sharplight.Native;

/// <summary>What an engine handle stands for: the service container with the registered providers and the model host.</summary>
internal sealed class NativeEngine : IDisposable
{
    private const string Category = "sharplight";

    private static readonly Dictionary<string, Action<IServiceCollection>> s_providers = new(StringComparer.Ordinal)
    {
        ["metal"] = services => services.AddMetalProvider(),
        ["vulkan"] = services => services.AddVulkanProvider(),
#if NATIVE_CUDA
        // After Vulkan, as in the CLI and Studio (docs/cuda.md, "Provider selection"): Vulkan stays the default GPU provider on NVIDIA
        // GPUs, CUDA runs when the host selects a cuda:N device or registers it without Vulkan (#1120). NVRTC comes from next to the
        // library unless SHARPLIGHT_CUDA_RUNTIME_DIR names another folder.
        ["cuda"] = services => services.AddCudaProvider(options => options.RuntimeDirectory ??= NativeLibraries.CudaRuntimeDirectory),
#endif
        // Opt-in (#2132): only when the host names it. It needs a webgpu.h library (wgpu-native / Dawn: SHARPLIGHT_WEBGPU_LIBRARY or next to
        // the library) and lists the same GPU as Vulkan; "auto" keeps choosing Vulkan.
        ["webgpu"] = services => services.AddWebGpuProvider(),
        ["cpu"] = services => services.AddCpuProvider(),
    };

    /// <summary>Providers registered only when the host names them (not by the empty list's "all").</summary>
    private static readonly HashSet<string> s_namedOnly = new(StringComparer.Ordinal) { "webgpu" };

    private readonly ServiceProvider _services;
    private readonly LogSink _log;
    /// <summary>The progress receiver of each model's load in progress, by name (<see cref="SharplightHostingOptions.ConfigureLoad"/>).</summary>
    private readonly ConcurrentDictionary<string, ProgressSink> _progress = new(StringComparer.Ordinal);
    /// <summary>The handles of the engine's models.</summary>
    private readonly ConcurrentDictionary<nint, bool> _models = new();
    /// <summary>The handles of the engine's live transcriptions (#959).</summary>
    private readonly ConcurrentDictionary<nint, bool> _live = new();
    private readonly ConcurrentDictionary<nint, bool> _conversations = new();

    /// <summary>The encoded segmentation image handles (#1499), which the engine's disposal removes.</summary>
    private readonly ConcurrentDictionary<nint, bool> _segmentationImages = new();
    /// <summary>The voice activity stream handles (#2873), which the engine's disposal removes.</summary>
    private readonly ConcurrentDictionary<nint, bool> _vadStreams = new();
    /// <summary>Cancels every load and preparation when the engine is destroyed.</summary>
    private readonly CancellationTokenSource _closing = new();
    private readonly DeviceUse _deviceUse;
    private int _providersLogged;
    private int _nextModel;

    /// <summary>Creates the engine.</summary>
    /// <param name="storageRoot">The folder of everything the engine writes.</param>
    /// <param name="providers">The providers to register; empty = all.</param>
    /// <param name="processSettings">The process-wide settings of the options as feature toggles, applied once the other options are valid.</param>
    /// <param name="log">The log; owned by the engine.</param>
    public NativeEngine(string storageRoot, IReadOnlyList<string> providers, IReadOnlyList<KeyValuePair<string, string>> processSettings, LogSink log)
    {
        if (!Path.IsPathFullyQualified(storageRoot))
        {
            throw NativeApiException.InvalidArgument($"storage_root '{storageRoot}' is not an absolute path.");
        }

        if (providers.FirstOrDefault(name => !s_providers.ContainsKey(name)) is { } unknown)
        {
            throw NativeApiException.InvalidArgument($"There is no provider '{unknown}' (known: {string.Join(", ", s_providers.Keys)}).");
        }

        if (!StorageWriteProbe.CanWrite(storageRoot))
        {
            throw new NativeApiException(NativeStatus.File, $"The storage folder '{storageRoot}' cannot be created or written.");
        }

        try
        {
            // All or none; a value already read with another one (by an earlier engine, or the environment) cannot change any more.
            FeatureToggles.Apply(processSettings);
        }
        catch (InvalidOperationException exception)
        {
            throw new NativeApiException(NativeStatus.InvalidState, $"A process-wide setting of the engine options differs from the one in use: {exception.Message}");
        }

        NativeLibraries.Register();
        _log = log;
        _log.Write(LogLevel.Debug, Category, NativeLibraries.Describe());
        if (Shaders.KernelCompiler.UnavailableReason is { } noCompiler)
        {
            // Android (#798): GPU providers run precompiled packages only.
            _log.Write(LogLevel.Information, Category, $"No kernel compiler: {noCompiler}; GPU providers run only precompiled kernels.");
        }

        _log.Write(LogLevel.Debug, Category, NativeHeapPolicy.Apply());
        var services = new ServiceCollection();
        services.AddSharplightStorage(StorageLayout.Create(StorageMode.Custom, storageRoot, StorageEnvironment.Process));
        services.AddSingleton<ILoggerFactory>(new CallbackLoggerFactory(log));
        services.AddSharplightArchitectures().AddGgufImporter().AddPackageImporter().AddSharplightTasks().AddSharplightHosting(options =>
        {
            // A worker process shares the machine: plan with the memory that is free, not the installed memory.
            options.FitMemory = FitMemoryMode.Available;
            options.ConfigureLoad = (settings, load) =>
            {
                if (_progress.TryGetValue(settings.Name, out var sink))
                {
                    load.Progress = sink;
                }
            };
        });

        // In the table's order, which is the order of preference.
        foreach (var (name, register) in s_providers)
        {
            if (providers.Count == 0 ? !s_namedOnly.Contains(name) : providers.Contains(name))
            {
                register(services);
            }
        }

        _services = services.BuildServiceProvider();
        _deviceUse = new DeviceUse(CloseDevices);
        if (log.HasCallback)
        {
            DiagnosticOutput.Attach(log);
        }

        log.Write(LogLevel.Debug, Category, $"Sharplight {NativeVersion.Text}, storage in {storageRoot}");
    }

    private void LogUnavailableProviders()
    {
        if (Interlocked.Exchange(ref _providersLogged, 1) != 0)
        {
            return;
        }

        foreach (var (provider, availability) in _services.GetRequiredService<ExecutionProviderCatalog>().Discover().Where(entry => !entry.Availability.IsAvailable))
        {
            _log.Write(LogLevel.Information, Category, $"Provider {provider.Name} is not available: {availability.Reason}");
        }
    }

    private IModelHostManager Manager => _services.GetRequiredService<IModelHostManager>();

    /// <summary>The devices with their memory, GPUs first.</summary>
    public IReadOnlyList<(HostDevice Device, DeviceStatus? Status)> Devices()
    {
        LogUnavailableProviders();
        _deviceUse.Enter();
        try
        {
            return ListDevices();
        }
        finally
        {
            _deviceUse.Exit();
        }
    }

    private IReadOnlyList<(HostDevice Device, DeviceStatus? Status)> ListDevices()
    {
        var status = Manager.GetStatus().Devices.ToDictionary(device => device.Id, StringComparer.Ordinal);
        return [.. Manager.Devices.Devices.Select(device => (device, status.GetValueOrDefault(device.Id)))];
    }

    /// <summary>The device a selection names.</summary>
    /// <param name="selection">One device specification (<see cref="DeviceSpecifications"/>).</param>
    public (HostDevice Device, DeviceStatus? Status) Select(string selection) => _deviceUse.Run(() => SelectDevice(selection));

    private (HostDevice Device, DeviceStatus? Status) SelectDevice(string selection)
    {
        IReadOnlyList<HostDevice?> resolved;
        try
        {
            resolved = Manager.Devices.Resolve(selection);
        }
        catch (InvalidOperationException error)
        {
            throw NativeApiException.InvalidArgument(error.Message);
        }

        if (resolved.Count != 1)
        {
            throw NativeApiException.InvalidArgument($"The selection '{selection}' names {resolved.Count} devices, not one.");
        }

        HostDevice device;
        try
        {
            device = resolved[0] ?? Manager.Devices.ChooseAuto();
        }
        catch (InvalidOperationException error)
        {
            // No device at all (every provider unavailable).
            throw NativeApiException.InvalidArgument(error.Message);
        }

        _log.Write(LogLevel.Information, Category, $"Selected device {device.Id} ({device.Name}) for '{selection}'");
        return (device, Manager.GetStatus().Devices.FirstOrDefault(status => status.Id == device.Id));
    }

    /// <summary>
    /// The device losses that need a process restart (<see cref="ModelHost.RestartRequired"/>, #744 / #757), one per device, in the order
    /// they were reported. Opens nothing.
    /// </summary>
    public IReadOnlyList<DeviceLostException> RestartRequired() => Manager.Host.RestartRequired;

    /// <summary>Whether a model with <paramref name="options"/> fits the device it would load on (reads the start of the file only).</summary>
    public FitReport PlanFit(HostedModelOptions options) => _deviceUse.Run(() =>
    {
        Check(options);
        return Manager.PlanFit(options, _closing.Token);
    });

    /// <summary>Refuses a model whose device names no device of the engine, whose file is missing or of an unknown format.</summary>
    private void Check(HostedModelOptions options)
    {
        if (!File.Exists(options.Path) && !Directory.Exists(options.Path))
        {
            throw new FileNotFoundException($"The model '{options.Path}' does not exist.", options.Path);
        }

        if (!_services.GetRequiredService<Models.ModelLoader>().Importers.TryFind(options.Path, out _))
        {
            throw new NotSupportedException($"No registered importer can open '{options.Path}' (formats: GGUF, .slm).");
        }

        try
        {
            Manager.Devices.Resolve(options.Device ?? DeviceSpecifications.Auto);
        }
        catch (InvalidOperationException error)
        {
            throw NativeApiException.InvalidArgument(error.Message);
        }
    }

    /// <summary>Precompiles a model for its device; devices opened for it close afterwards when no model is loaded.</summary>
    public ModelPrecompileResult Precompile(HostedModelOptions options, bool intoPackage, ProgressSink? progress, CancellationToken cancellationToken)
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _closing.Token);
        linked.Token.ThrowIfCancellationRequested();
        Check(options);
        _deviceUse.Enter();
        try
        {
            var result = Manager.PrecompileAsync(options, new ModelPrecompileOptions { Progress = progress, StoreInPackage = intoPackage }, linked.Token)
                .GetAwaiter().GetResult();
            _log.Write(LogLevel.Information, Category, $"Prepared {options.Path}: {result.Kernels} kernels ({result.KernelsCompiled} compiled), "
                + $"{result.DevicePrograms} device programs ({(result.DeviceProgramsReused is { } reused ? reused.ToString(System.Globalization.CultureInfo.InvariantCulture) : "?")} stored already) in {result.Duration.TotalMilliseconds:F0} ms");
            return result;
        }
        finally
        {
            _deviceUse.Exit(closeDevices: true);
        }
    }

    /// <summary>A new model of this engine (nothing is read or loaded).</summary>
    public NativeModel CreateModel(nint engine, HostedModelOptions options)
    {
        var name = $"model-{Interlocked.Increment(ref _nextModel)}";
        options.Name = name;
        options.Pinned = true;
        options.Lazy = true;
        // An unknown device, a missing file or an unknown format fails here, not at the load.
        Check(options);

        return new NativeModel(engine, name, options);
    }

    /// <summary>Remembers a model handle, which the engine's disposal destroys.</summary>
    public void Track(nint model) => _models[model] = true;

    /// <summary>Forgets a destroyed model handle.</summary>
    public void Forget(nint model) => _models.TryRemove(model, out _);

    /// <summary>Loads <paramref name="model"/> (no-op when loaded; joins a load in progress).</summary>
    public void Load(NativeModel model, ProgressSink? progress, CancellationToken cancellationToken)
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _closing.Token);
        bool ownsProgress = false;
        lock (model.Gate)
        {
            if (!model.Registered)
            {
                model.LastError = null;
                _deviceUse.Enter();
                try
                {
                    Manager.Register(model.Options);
                }
                catch
                {
                    _deviceUse.Exit(closeDevices: true);
                    throw;
                }

                model.Registered = true;
            }

            if (progress is not null && Manager.Host.Get(model.Name)?.State != ModelState.Loaded)
            {
                ownsProgress = _progress.TryAdd(model.Name, progress);
            }
        }

        try
        {
            using (linked.Token.Register(() => Manager.CancelLoad(model.Name)))
            {
                if (linked.IsCancellationRequested)
                {
                    throw new OperationCanceledException(linked.Token);
                }

                Manager.LoadAsync(model.Name, CancellationToken.None).GetAwaiter().GetResult();
            }

            if (ownsProgress)
            {
                progress!.Ready();
            }
        }
        catch (Exception error)
        {
            bool canceled = error is OperationCanceledException or ModelLoadCanceledException;
            lock (model.Gate)
            {
                model.LastError = canceled ? null : error.Message;
            }

            Release(model, TimeSpan.Zero);
            throw;
        }
        finally
        {
            if (ownsProgress)
            {
                _progress.TryRemove(model.Name, out _);
            }
        }
    }

    /// <summary>
    /// Unloads <paramref name="model"/> (cancelling a load in progress, cutting requests off after <paramref name="drain"/>) and removes its
    /// registration; when no model is left, the devices close.
    /// </summary>
    public void Release(NativeModel model, TimeSpan drain)
    {
        lock (model.Gate)
        {
            if (!model.Registered)
            {
                return;
            }

            if (Manager.Host.Get(model.Name)?.Devices is [var device, ..])
            {
                model.LastDevice = device;
            }

            // A live transcription does not end by itself: it gets the drain time, then it is stopped (its lease would hold the unload up).
            if (Volatile.Read(ref model.Live) is { } live)
            {
                live.WaitForEnd(drain);
                live.Abort(new NativeApiException(NativeStatus.InvalidState, "The model was unloaded during the live transcription."));
            }

            if (Volatile.Read(ref model.Conversation) is { } conversation)
            {
                conversation.WaitForEnd(drain);
                conversation.Abort(new NativeApiException(NativeStatus.InvalidState, "The model was unloaded during the speech conversation."));
            }

            // Encoded segmentation images hold no lease: they are dropped at once (a call segmenting one has its own lease and drains).
            foreach (var image in model.SegmentationImages)
            {
                image.Invalidate();
            }

            model.SegmentationImages.Clear();

            // Voice activity streams likewise (a push running on one has its own lease and drains first).
            foreach (var stream in model.VadStreams)
            {
                stream.Invalidate();
            }

            model.VadStreams.Clear();

            try
            {
                Manager.UnregisterAsync(model.Name, drain, force: true).GetAwaiter().GetResult();
            }
            finally
            {
                model.Registered = false;
                _deviceUse.Exit(closeDevices: true);
            }
        }
    }

    /// <summary>
    /// Runs <paramref name="body"/> with the chat layer of a loaded model, holding a lease on it (an unload waits for the lease up to its
    /// drain time). A model that is not loaded is an error: loading is the host's decision.
    /// </summary>
    public T OnChat<T>(NativeModel model, CancellationToken cancellationToken, Func<ModelService, CancellationToken, T> body)
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _closing.Token);
        linked.Token.ThrowIfCancellationRequested();
        ModelLease lease;
        lock (model.Gate)
        {
            var state = model.Registered ? Manager.Host.Get(model.Name)?.State : null;
            if (state != ModelState.Loaded)
            {
                throw new NativeApiException(NativeStatus.InvalidState,
                    $"The model is not loaded ({(state ?? ModelState.Unloaded).ToString().ToLowerInvariant()}); load it with sharplight_model_load() first.");
            }

            // Loaded and pinned: the lease is granted at once.
            lease = Manager.Host.AcquireAsync(model.Name, HostedModelKind.Chat, linked.Token).GetAwaiter().GetResult();
        }

        using (lease)
        {
            var service = lease.Model is IChatModel chat
                ? chat.Service
                : throw new NativeApiException(NativeStatus.ModelUnsupported, "The model is not a chat model.");
            return body(service, linked.Token);
        }
    }

    /// <summary>
    /// Starts a live transcription on a loaded speech recognition model (#959), holding a lease on it until the run ends. A model that is not loaded, is no speech
    /// recognition model or runs a transcription already is an error.
    /// </summary>
    public unsafe NativeLiveTranscription StartLive(NativeModel model, SpeechRecognitionOptions options, CancellationToken cancellationToken,
        delegate* unmanaged[Cdecl]<void*, NativeTranscriptUpdate*, void> callback, void* userData)
    {
        var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _closing.Token);
        ModelLease lease;
        ISpeechRecognizer recognizer;
        try
        {
            (lease, recognizer) = AcquireRecognizer(model, stop.Token);
        }
        catch
        {
            stop.Dispose();
            throw;
        }

        return NativeLiveTranscription.Start(model, lease, recognizer, options, stop, cancellationToken, callback, userData);
    }

    /// <summary>
    /// Starts a speech conversation (#1500) on a loaded speech-to-speech model, or on a loaded chat model that hears recordings and speaks in its own voice
    /// (<see cref="Llm.Serving.Chat.ChatSpeechConversation"/>), holding a lease on it until the run ends.
    /// </summary>
    public unsafe NativeSpeechConversation StartConversation(NativeModel model, SpeechConversationOptions options, CancellationToken cancellationToken,
        delegate* unmanaged[Cdecl]<void*, byte*, double, void> onText, delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> onAudio, void* userData)
    {
        var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _closing.Token);
        ModelLease lease;
        ISpeechConversation client;
        try
        {
            (lease, client) = AcquireConversation(model, stop.Token);
        }
        catch
        {
            stop.Dispose();
            throw;
        }

        return NativeSpeechConversation.Start(model, lease, client, options, stop, cancellationToken, onText, onAudio, userData);
    }

    /// <summary>A lease on a loaded model and its conversation client: a speech-to-speech model's, or a speaking chat model's.</summary>
    private (ModelLease Lease, ISpeechConversation Client) AcquireConversation(NativeModel model, CancellationToken cancellationToken)
    {
        if (model.Options.Kind != HostedModelKind.Chat)
        {
            return AcquireClient<ISpeechConversation>(model, Models.ModelKinds.SpeechToSpeech, cancellationToken);
        }

        cancellationToken.ThrowIfCancellationRequested();
        ModelLease lease;
        lock (model.Gate)
        {
            var state = model.Registered ? Manager.Host.Get(model.Name)?.State : null;
            if (state != ModelState.Loaded)
            {
                throw new NativeApiException(NativeStatus.InvalidState,
                    $"The model is not loaded ({(state ?? ModelState.Unloaded).ToString().ToLowerInvariant()}); load it with sharplight_model_load() first.");
            }

            lease = Manager.Host.AcquireAsync(model.Name, HostedModelKind.Chat, cancellationToken).GetAwaiter().GetResult();
        }

        try
        {
            if (lease.Model is not IChatModel chat || !Llm.Serving.Chat.ChatSpeechConversation.Supports(chat.Service))
            {
                throw new NativeApiException(NativeStatus.ModelUnsupported,
                    "The chat model cannot hold a spoken conversation: it needs audio input and a voice of its own (Qwen2.5-Omni, MiniCPM-o with their speech models), "
                    + "or create a speech-to-speech model (task \"speech-to-speech\", e.g. Moshi).");
            }

            return (lease, Llm.Serving.Chat.ChatSpeechConversation.For(chat.Service));
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    /// <summary>Remembers a speech conversation handle, which the engine's disposal ends.</summary>
    public void TrackConversation(nint conversation) => _conversations[conversation] = true;

    /// <summary>Forgets a finished speech conversation handle.</summary>
    public void ForgetConversation(nint conversation) => _conversations.TryRemove(conversation, out _);

    /// <summary>
    /// Transcribes a whole recording on a loaded speech recognition model (#982), holding a lease on it for the call. Whole-recording transcriptions of one model
    /// run one after the other (a recognizer runs one request at a time); while a live transcription runs on the model, it is an error.
    /// </summary>
    /// <returns>The transcription and the time spent waiting for the model.</returns>
    public (SpeechRecognitionResult Result, TimeSpan Wait) Transcribe(NativeModel model, AudioBuffer audio, SpeechRecognitionOptions options, CancellationToken cancellationToken)
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _closing.Token);
        var token = linked.Token;
        var (lease, recognizer) = AcquireRecognizer(model, token);
        using (lease)
        {
            var started = Stopwatch.GetTimestamp();
            ThrowIfLive(model);

            // Other whole-recording transcriptions end by themselves: wait for them. A live transcription may run for hours: refuse it, also
            // when it started while this call waited.
            while (!model.Recognizer.Wait(TimeSpan.FromMilliseconds(50), token))
            {
                ThrowIfLive(model);
            }

            try
            {
                // Not under model.Gate: an unload holds it while it waits for this call's lease.
                var wait = Stopwatch.GetElapsedTime(started);
                if (!IsLoaded(model))
                {
                    throw new NativeApiException(NativeStatus.InvalidState, "The model was unloaded while the transcription waited for it.");
                }

                var transcription = recognizer.TranscribeAsync(audio, options, token).GetAwaiter().GetResult();
                return (transcription, wait);
            }
            catch (Exception error) when (error is not (NativeApiException or OperationCanceledException) && !IsLoaded(model))
            {
                throw new NativeApiException(NativeStatus.InvalidState, "The model was unloaded during the transcription.");
            }
            finally
            {
                model.Recognizer.Release();
            }
        }
    }

    private bool IsLoaded(NativeModel model) => Manager.Host.Get(model.Name)?.State == ModelState.Loaded;

    private static void ThrowIfLive(NativeModel model)
    {
        if (Volatile.Read(ref model.Live) is not null)
        {
            throw new NativeApiException(NativeStatus.InvalidState,
                "A live transcription runs on this model; finish it first (a speech model runs one transcription at a time).");
        }
    }

    /// <summary>A lease on a loaded speech recognition model and its recognizer; a model that is not loaded or is no speech recognition model is an error.</summary>
    private (ModelLease Lease, ISpeechRecognizer Recognizer) AcquireRecognizer(NativeModel model, CancellationToken cancellationToken)
        => AcquireClient<ISpeechRecognizer>(model, Models.ModelKinds.SpeechRecognition, cancellationToken);

    /// <summary>
    /// Runs <paramref name="body"/> with the <typeparamref name="TClient"/> of a loaded task model (#1485: embeddings, reranking, text classification,
    /// speech synthesis), holding a lease on the model for the call (an unload waits for it up to its drain time). Calls of several threads run at
    /// once, as the server's endpoints call the clients. A model that is not loaded or was created for another task is an error.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="task">The task the client serves (<see cref="Models.ModelKinds"/>), for the error message.</param>
    /// <param name="cancellationToken">Cancels the call.</param>
    /// <param name="body">The work, with the client and the call's token (also cancelled when the engine is destroyed).</param>
    public T OnTask<TClient, T>(NativeModel model, string task, CancellationToken cancellationToken, Func<TClient, CancellationToken, T> body)
        where TClient : class, Tasks.ITaskClient
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _closing.Token);
        var token = linked.Token;
        var (lease, client) = AcquireClient<TClient>(model, task, token);
        using (lease)
        {
            try
            {
                return body(client, token);
            }
            catch (Exception error) when (error is not (NativeApiException or OperationCanceledException) && !IsLoaded(model))
            {
                throw new NativeApiException(NativeStatus.InvalidState, "The model was unloaded during the call.");
            }
        }
    }

    /// <summary>
    /// A lease on a loaded task model and its <typeparamref name="TClient"/>; a model that is not loaded or has no such client (another task) is an
    /// error.
    /// </summary>
    private (ModelLease Lease, TClient Client) AcquireClient<TClient>(NativeModel model, string task, CancellationToken cancellationToken)
        where TClient : class, Tasks.ITaskClient
    {
        if (model.Options.Kind == HostedModelKind.Chat)
        {
            // Not loaded is reported first, as before.
            _ = AcquireLease(model, cancellationToken, check: true);
            throw new NativeApiException(NativeStatus.ModelUnsupported,
                $"The model is a chat model, not a {task} model; create it with task \"{task}\" (sharplight_model_options.task).");
        }

        var lease = AcquireLease(model, cancellationToken)!;
        try
        {
            var client = (lease.Model as Hosting.Loaders.ITaskClientModel)?.FindClient<TClient>()
                ?? throw new NativeApiException(NativeStatus.ModelUnsupported,
                    $"The model is not a {task} model (it was created with task \"{model.Options.Task ?? model.Options.Kind.ToString().ToLowerInvariant()}\").");
            return (lease, client);
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    /// <summary>
    /// A lease on a loaded model (any kind); a model that is not loaded is an error. With <paramref name="check"/> it only checks that the model
    /// is loaded and returns <see langword="null"/>.
    /// </summary>
    private ModelLease? AcquireLease(NativeModel model, CancellationToken cancellationToken, bool check = false)
    {
        cancellationToken.ThrowIfCancellationRequested();
        lock (model.Gate)
        {
            var state = model.Registered ? Manager.Host.Get(model.Name)?.State : null;
            if (state != ModelState.Loaded)
            {
                throw new NativeApiException(NativeStatus.InvalidState,
                    $"The model is not loaded ({(state ?? ModelState.Unloaded).ToString().ToLowerInvariant()}); load it with sharplight_model_load() first.");
            }

            return check ? null : Manager.Host.AcquireAsync(model.Name, model.Options.Kind, cancellationToken).GetAwaiter().GetResult();
        }
    }

    /// <summary>
    /// Runs <paramref name="body"/> with the task clients of a loaded model (#1494), holding a lease on it for the call: the clients of a task model,
    /// <see langword="null"/> for a chat model. A model that is not loaded is an error.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="body">The work, with the model's clients.</param>
    public T OnLoaded<T>(NativeModel model, Func<Hosting.Loaders.ITaskClientModel?, T> body)
    {
        if (model.Options.Kind == HostedModelKind.Chat)
        {
            _ = AcquireLease(model, _closing.Token, check: true);
            return body(null);
        }

        using var lease = AcquireLease(model, _closing.Token)!;
        try
        {
            return body(lease.Model as Hosting.Loaders.ITaskClientModel);
        }
        catch (Exception error) when (error is not (NativeApiException or OperationCanceledException) && !IsLoaded(model))
        {
            throw new NativeApiException(NativeStatus.InvalidState, "The model was unloaded during the call.");
        }
    }

    /// <summary>
    /// Encodes an image on a loaded promptable segmentation model (#1499) for <paramref name="encoded"/>, which belongs to the model from the start
    /// of the encoding, so that an unload meanwhile invalidates it.
    /// </summary>
    public void EncodeSegmentationImage(NativeSegmentationImage encoded, Vision.RgbImage image, CancellationToken cancellationToken)
    {
        var model = encoded.Model;
        lock (model.Gate)
        {
            model.SegmentationImages.Add(encoded);
        }

        try
        {
            OnTask<Vision.IPromptableSegmenter, bool>(model, Models.ModelKinds.ImageSegmentation, cancellationToken, (segmenter, token) =>
            {
                encoded.Attach(segmenter, segmenter.EncodeImageAsync(image, token).GetAwaiter().GetResult());
                return true;
            });
        }
        catch
        {
            DetachSegmentationImage(encoded);
            throw;
        }
    }

    /// <summary>Detaches a destroyed (or failed) encoded image from its model.</summary>
    public static void DetachSegmentationImage(NativeSegmentationImage encoded)
    {
        lock (encoded.Model.Gate)
        {
            encoded.Model.SegmentationImages.Remove(encoded);
        }

        encoded.Invalidate();
    }

    /// <summary>
    /// Creates the managed stream of <paramref name="created"/> on a loaded voice activity model (#2873); it belongs to the model from the start, so that an
    /// unload meanwhile invalidates it.
    /// </summary>
    public void CreateVadStream(NativeVadStream created, int? sampleRate, CancellationToken cancellationToken)
    {
        var model = created.Model;
        lock (model.Gate)
        {
            model.VadStreams.Add(created);
        }

        try
        {
            OnTask<IVoiceActivityDetector, bool>(model, Models.ModelKinds.VoiceActivity, cancellationToken, (detector, _) =>
            {
                created.Attach(detector, detector.CreateStream(sampleRate));
                return true;
            });
        }
        catch
        {
            DetachVadStream(created);
            throw;
        }
    }

    /// <summary>Detaches a destroyed (or failed) voice activity stream from its model and disposes it.</summary>
    public static void DetachVadStream(NativeVadStream stream)
    {
        lock (stream.Model.Gate)
        {
            stream.Model.VadStreams.Remove(stream);
        }

        stream.Invalidate();
    }

    /// <summary>Remembers a voice activity stream handle, which the engine's disposal removes.</summary>
    public void TrackVadStream(nint stream) => _vadStreams[stream] = true;

    /// <summary>Forgets a destroyed voice activity stream handle.</summary>
    public void ForgetVadStream(nint stream) => _vadStreams.TryRemove(stream, out _);

    /// <summary>Remembers an encoded segmentation image handle, which the engine's disposal removes.</summary>
    public void TrackSegmentationImage(nint encoded) => _segmentationImages[encoded] = true;

    /// <summary>Forgets a destroyed encoded segmentation image handle.</summary>
    public void ForgetSegmentationImage(nint encoded) => _segmentationImages.TryRemove(encoded, out _);

    /// <summary>Remembers a live transcription handle, which the engine's disposal ends.</summary>
    public void TrackLive(nint live) => _live[live] = true;

    /// <summary>Forgets a finished live transcription handle.</summary>
    public void ForgetLive(nint live) => _live.TryRemove(live, out _);

    /// <summary>The model's state, from the host while it is registered.</summary>
    public (ModelState State, ModelInfo? Info, string? Error, string? Device) Describe(NativeModel model)
    {
        lock (model.Gate)
        {
            var info = model.Registered ? Manager.Host.Get(model.Name) : null;
            var state = info?.State ?? (model.LastError is null ? ModelState.Unloaded : ModelState.Failed);
            string? device = info?.Devices is [var first, ..] ? first : model.LastDevice;
            return (state, info, info?.Error ?? model.LastError, device);
        }
    }

    /// <summary>How the loaded model was loaded and compiled. A model that is not loaded is an error.</summary>
    public ModelLoadStatistics LoadStatistics(NativeModel model)
    {
        lock (model.Gate)
        {
            var state = model.Registered ? Manager.Host.Get(model.Name)?.State : null;
            var instance = state == ModelState.Loaded
                ? Manager.Host.LoadedInstances().FirstOrDefault(entry => entry.Name == model.Name).Instance
                : null;
            if (instance is null)
            {
                throw new NativeApiException(NativeStatus.InvalidState,
                    $"The model is not loaded ({(state ?? ModelState.Unloaded).ToString().ToLowerInvariant()}); load it with sharplight_model_load() first.");
            }

            return instance.LoadStatistics ?? ModelLoadStatistics.Empty;
        }
    }

    /// <summary>Cancels the loads and preparations in progress (the engine is being destroyed).</summary>
    public void BeginClose() => _closing.Cancel();

    /// <summary>
    /// Closes every opened device (no model is loaded and no call uses one), lets the providers release their compilers' sessions and
    /// returns freed memory to the system.
    /// </summary>
    private void CloseDevices()
    {
        var manager = Manager;
        manager.Devices.CloseDevices();
        foreach (var provider in _services.GetRequiredService<ExecutionProviderCatalog>().Providers)
        {
            provider.TrimCompilers();
        }

        GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        var heap = GC.GetGCMemoryInfo();
        _log.Write(LogLevel.Debug, Category, $"No model is loaded: closed the devices (managed heap {heap.HeapSizeBytes >> 20} MiB, committed {heap.TotalCommittedBytes >> 20} MiB)");
    }

    /// <summary>Destroys the models, unloads everything, closes the devices and ends the callbacks.</summary>
    public void Dispose()
    {
        // The live transcriptions first: they hold leases on the models (cancelled by BeginClose already).
        foreach (var handle in _live.Keys)
        {
            try
            {
                NativeHandles.LiveTranscriptions.Remove(handle)
                    .Abort(new NativeApiException(NativeStatus.InvalidState, "The engine was destroyed during the live transcription."));
            }
            catch (NativeApiException)
            {
                // Finished meanwhile.
            }
        }

        foreach (var handle in _conversations.Keys)
        {
            try
            {
                NativeHandles.SpeechConversations.Remove(handle)
                    .Abort(new NativeApiException(NativeStatus.InvalidState, "The engine was destroyed during the speech conversation."));
            }
            catch (NativeApiException)
            {
                // Finished meanwhile.
            }
        }

        foreach (var handle in _segmentationImages.Keys)
        {
            try
            {
                DetachSegmentationImage(NativeHandles.SegmentationImages.Remove(handle));
            }
            catch (NativeApiException)
            {
                // Destroyed meanwhile.
            }
        }

        foreach (var handle in _vadStreams.Keys)
        {
            try
            {
                DetachVadStream(NativeHandles.VadStreams.Remove(handle));
            }
            catch (NativeApiException)
            {
                // Destroyed meanwhile.
            }
        }

        foreach (var handle in _models.Keys)
        {
            try
            {
                NativeHandles.Models.Remove(handle);
            }
            catch (NativeApiException)
            {
                // Destroyed meanwhile.
            }
        }

        try
        {
            _services.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
        finally
        {
            DiagnosticOutput.Detach(_log);
            _log.Close();
        }
    }
}
