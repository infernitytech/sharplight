namespace Sharplight.Shaders;

/// <summary>
/// A kernel binary for one target. Kernels returned by <see cref="SlangCompiler"/> may still be compiling in the background:
/// <see cref="Code"/> blocks until the binary is ready, <see cref="IsReady"/> and <see cref="CodeTask"/> do not.
/// Thread-safe.
/// </summary>
internal sealed class CompiledKernel
{
    private readonly TaskCompletionSource<byte[]> _code = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly Lock _gate = new();
    private List<Action<byte[]>>? _whenReady = [];
    private byte[]? _ready;

    // Cancellation tokens of the requests waiting for a queued compilation (#682); null once it started or finished.
    private List<CancellationToken>? _interest = [];
    private bool _uncancellable;
    private bool _skipped;

    /// <summary>Creates a kernel whose binary is not available yet; <see cref="Complete"/> or <see cref="Fail"/> finishes it.</summary>
    internal CompiledKernel(string name, string entryPoint, ShaderTarget target, string cacheKey)
    {
        Name = name;
        EntryPoint = entryPoint;
        Target = target;
        CacheKey = cacheKey;
    }

    /// <summary>Creates a kernel from an existing binary.</summary>
    /// <param name="name">Source file or kernel name, for diagnostics.</param>
    /// <param name="entryPoint">Entry point within the module.</param>
    /// <param name="target">The target the code was generated for.</param>
    /// <param name="code">SPIR-V words, PTX or source text bytes, depending on <paramref name="target"/>.</param>
    /// <param name="cacheKey">Content hash of source, macros and target; identifies the kernel in caches.</param>
    public CompiledKernel(string name, string entryPoint, ShaderTarget target, byte[] code, string cacheKey)
        : this(name, entryPoint, target, cacheKey)
    {
        CompleteFromCache(code);
    }

    /// <summary>Source file or kernel name, for diagnostics.</summary>
    public string Name { get; }

    /// <summary>Entry point within the module.</summary>
    public string EntryPoint { get; }

    /// <summary>The target the code was generated for.</summary>
    public ShaderTarget Target { get; }

    /// <summary>Content hash of source, macros and target; identifies the kernel in caches.</summary>
    public string CacheKey { get; }

    /// <summary>
    /// True when the binary was not compiled by this process: it came from a model's compilation artifacts or the per-user kernel
    /// cache, or was supplied by the caller.
    /// </summary>
    public bool FromCache { get; private set; }

    /// <summary>True once the binary is available (or compilation failed).</summary>
    public bool IsReady => _code.Task.IsCompleted;

    /// <summary>Completes with <see cref="Code"/>, or faults with the <see cref="KernelCompilationException"/> of a failed compilation.</summary>
    public Task<byte[]> CodeTask => _code.Task;

    /// <summary>SPIR-V words, PTX or source text bytes, depending on <see cref="Target"/>; waits for a pending compilation.</summary>
    /// <exception cref="KernelCompilationException">Slang rejected the kernel.</exception>
    public byte[] Code => _code.Task.GetAwaiter().GetResult();

    /// <summary>Waits for a pending compilation like <see cref="Code"/>, or until <paramref name="cancellationToken"/> is cancelled.</summary>
    /// <param name="cancellationToken">Ends the wait; the compilation goes on.</param>
    /// <exception cref="KernelCompilationException">Slang rejected the kernel.</exception>
    /// <exception cref="OperationCanceledException">The token was cancelled.</exception>
    public void Wait(CancellationToken cancellationToken) => _code.Task.WaitAsync(cancellationToken).GetAwaiter().GetResult();

    /// <summary>
    /// Runs <paramref name="action"/> with the binary before <see cref="CodeTask"/> completes (immediately when it is ready), so
    /// that anything stored by it is visible to every waiter. Never runs for a failed compilation.
    /// </summary>
    internal void WhenReady(Action<byte[]> action)
    {
        lock (_gate)
        {
            if (_whenReady is not null)
            {
                _whenReady.Add(action);
                return;
            }
        }

        if (_ready is { } code)
        {
            action(code);
        }
    }

    /// <summary>
    /// Records a request for this kernel whose load is cancelled by <paramref name="cancellationToken"/>: a queued compilation is skipped
    /// only when every request's token is cancelled (see <see cref="TryStart"/>). A token that cannot be cancelled keeps it.
    /// </summary>
    /// <returns>False when the compilation was already skipped: the caller must request a new kernel.</returns>
    internal bool AddInterest(CancellationToken cancellationToken)
    {
        lock (_gate)
        {
            if (_skipped)
            {
                return false;
            }

            if (_interest is null)
            {
                return true;
            }

            if (!cancellationToken.CanBeCanceled)
            {
                _uncancellable = true;
            }
            else if (!_interest.Contains(cancellationToken))
            {
                _interest.Add(cancellationToken);
            }

            return true;
        }
    }

    /// <summary>
    /// Called by the compile job before it compiles: false (and the kernel skipped for good) when every request recorded by
    /// <see cref="AddInterest"/> was cancelled, so a cancelled load does not keep the compile workers busy.
    /// </summary>
    internal bool TryStart()
    {
        lock (_gate)
        {
            if (_interest is null)
            {
                return !_skipped;
            }

            bool skip = !_uncancellable && _interest.Count > 0 && _interest.TrueForAll(t => t.IsCancellationRequested);
            _interest = null;
            _skipped = skip;
            return !skip;
        }
    }

    /// <summary>Completes with a binary found in a cache (<see cref="FromCache"/>).</summary>
    internal void CompleteFromCache(byte[] code)
    {
        FromCache = true;
        Complete(code);
    }

    internal void Complete(byte[] code)
    {
        List<Action<byte[]>>? actions;
        lock (_gate)
        {
            _ready = code;
            actions = _whenReady;
            _whenReady = null;
            _interest = null;
        }

        try
        {
            foreach (var action in actions ?? [])
            {
                action(code);
            }
        }
        catch (Exception e)
        {
            _code.TrySetException(e);
            return;
        }

        _code.TrySetResult(code);
    }

    internal void Fail(Exception error)
    {
        lock (_gate)
        {
            _whenReady = null;
            _interest = null;
        }

        _code.TrySetException(error);
    }
}
