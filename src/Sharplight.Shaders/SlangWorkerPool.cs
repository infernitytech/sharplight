using System.Collections.Concurrent;

namespace Sharplight.Shaders;

/// <summary>
/// Process-wide pool of background threads that run Slang compilations. A Slang global session is not thread-safe, so every
/// worker owns a private one (created by the first job that asks for <see cref="Session"/>); the bounded thread count is the degree of
/// compile parallelism. A worker that has had nothing to do for <see cref="DiagnosticSwitches.CompileIdleMilliseconds"/> releases its
/// global session (~190 MB of native memory each) and ends; the next jobs start new workers (#640).
/// <para>
/// The workers are background threads, so the runtime does not wait for them at exit: a compile still running when the native
/// library's static destructors run crashes the process (SIGSEGV in Slang after every test passed, #853). <see cref="Shutdown"/>
/// (on <see cref="AppDomain.ProcessExit"/> for <see cref="Shared"/>) stops the pool from starting any more Slang work, fails the queued
/// jobs and waits for the running ones.
/// </para>
/// </summary>
internal sealed class SlangWorkerPool
{
    /// <summary>The pool shared by every <see cref="SlangCompiler"/>.</summary>
    public static SlangWorkerPool Shared { get; } = CreateShared();

    /// <summary>The longest <see cref="Shutdown"/> waits at process exit for running compiles by default.</summary>
    internal static readonly TimeSpan DefaultShutdownWait = TimeSpan.FromSeconds(30);

    [ThreadStatic]
    private static SlangGlobalSession? t_session;

    [ThreadStatic]
    private static bool t_worker;

    private readonly BlockingCollection<(Action Run, Action<Exception> Failed)> _jobs = [];
    private readonly int _threads;
    private readonly int _idleMilliseconds;
    private CancellationTokenSource _trim = new();
    private int _started;
    private int _live;

    // Jobs running and sessions being released: Slang work that Shutdown waits for. A worker counts itself in before it checks
    // _closed and Shutdown sets _closed before it reads the count (both through full fences), so no Slang call starts after
    // Shutdown saw zero.
    private int _busy;
    private volatile bool _closed;

    /// <summary>Creates a pool.</summary>
    /// <param name="threads">Most workers at once.</param>
    /// <param name="idleMilliseconds">Idle time after which a worker releases its global session and ends; negative = never.</param>
    internal SlangWorkerPool(int threads, int idleMilliseconds)
    {
        _threads = Math.Max(1, threads);
        _idleMilliseconds = idleMilliseconds < 0 ? Timeout.Infinite : idleMilliseconds;
    }

    private static SlangWorkerPool CreateShared()
    {
        var pool = new SlangWorkerPool(DiagnosticSwitches.CompileThreads, DiagnosticSwitches.CompileIdleMilliseconds);
        AppDomain.CurrentDomain.ProcessExit += (_, _) => pool.Shutdown(DefaultShutdownWait);
        return pool;
    }

    /// <summary>True once <see cref="Shutdown"/> ran: jobs fail with <see cref="OperationCanceledException"/> instead of running.</summary>
    public bool IsShutDown => _closed;

    /// <summary>The calling worker's global session, created on first use.</summary>
    /// <exception cref="InvalidOperationException">The caller is not a job of a pool, or Slang does not create the session.</exception>
    public static SlangGlobalSession Session
        => t_worker ? t_session ??= SlangGlobalSession.Create() : throw new InvalidOperationException("Slang global sessions belong to the compile workers.");

    /// <summary>Workers whose global session is alive (diagnostics and tests).</summary>
    public int LiveSessions => Volatile.Read(ref _live);

    /// <summary>Workers running (diagnostics and tests).</summary>
    public int Workers => Volatile.Read(ref _started);

    /// <summary>Jobs waiting for a worker (diagnostics and tests).</summary>
    public int Queued => _jobs.Count;

    /// <summary>Jobs running now (diagnostics and tests).</summary>
    public int Running => Volatile.Read(ref _running);

    /// <summary>Queues a job; it runs on a worker thread (where <see cref="Session"/> is that worker's), and any exception it throws goes to <paramref name="failed"/>.</summary>
    public void Enqueue(Action job, Action<Exception> failed)
    {
        if (_closed)
        {
            failed(ShutDownException());
            return;
        }

        _jobs.Add((job, failed));
        // Start a thread per queued job until the bound is reached, so small workloads do not create idle sessions.
        if (TryReserveWorker())
        {
            var thread = new Thread(Work) { IsBackground = true, Name = "slang-compile" };
            thread.Start();
        }
    }

    private bool TryReserveWorker()
    {
        int started = Volatile.Read(ref _started);
        while (started < _threads)
        {
            if (Interlocked.CompareExchange(ref _started, started + 1, started) == started)
            {
                return true;
            }

            started = Volatile.Read(ref _started);
        }

        return false;
    }

    private void Work()
    {
        t_worker = true;
        try
        {
            while (true)
            {
                while (Take(out var job))
                {
                    Run(job);
                }

                if (_closed)
                {
                    // Process exit: the session is left to the OS, its release would be Slang work after Shutdown returned.
                    t_session = null;
                    Interlocked.Decrement(ref _started);
                    return;
                }

                ReleaseSession();
                Interlocked.Decrement(ref _started);
                // A job queued between the timeout and the decrement saw the old count and started no thread: take it on if there
                // is room. Jobs queued after the decrement start a thread themselves.
                if (_jobs.Count == 0 || !TryReserveWorker())
                {
                    return;
                }
            }
        }
        finally
        {
            ReleaseSession();
        }
    }

    /// <summary>
    /// Stops all Slang work for good (process exit, #853): later and queued jobs fail with <see cref="OperationCanceledException"/>
    /// (a compile's waiters see a failed kernel instead of hanging), workers release no more sessions (the OS takes them), and the
    /// jobs already running are waited for, up to <paramref name="wait"/>. A Slang compile cannot be interrupted.
    /// </summary>
    /// <param name="wait">The longest wait for running jobs.</param>
    /// <returns>True when no Slang work is running any more; false when <paramref name="wait"/> ran out first.</returns>
    public bool Shutdown(TimeSpan wait)
    {
        _closed = true;
        Interlocked.MemoryBarrier();
        while (_jobs.TryTake(out var queued))
        {
            FailQuietly(queued);
        }

        // Wake the idle workers so they end now instead of after their idle time.
        Volatile.Read(ref _trim).Cancel();
        long deadline = Environment.TickCount64 + (long)wait.TotalMilliseconds;
        while (Volatile.Read(ref _busy) > 0)
        {
            if (Environment.TickCount64 >= deadline)
            {
                return false;
            }

            Thread.Sleep(1);
        }

        return true;
    }

    private static OperationCanceledException ShutDownException() => new("Slang compilation skipped: the process is exiting.");

    private static void FailQuietly((Action Run, Action<Exception> Failed) job)
    {
        try
        {
            job.Failed(ShutDownException());
        }
        catch (Exception)
        {
            // Best effort at exit.
        }
    }

    /// <summary>Counts the caller in as running Slang work; false (not counted) once the pool is shut down.</summary>
    private bool EnterBusy()
    {
        Interlocked.Increment(ref _busy);
        if (_closed)
        {
            Interlocked.Decrement(ref _busy);
            return false;
        }

        return true;
    }

    /// <summary>
    /// Lets the idle workers release their global sessions now, and waits for that (not for workers that are compiling: they release
    /// theirs when they become idle, as always).
    /// </summary>
    public void Trim()
    {
        if (_closed)
        {
            // Sessions are no longer released after a shutdown.
            return;
        }

        // The old source is not disposed: a worker may still be about to wait on its token.
        Interlocked.Exchange(ref _trim, new CancellationTokenSource()).Cancel();
        long deadline = Environment.TickCount64 + MaxTrimMilliseconds;
        while (LiveSessions > Volatile.Read(ref _running) && Environment.TickCount64 < deadline)
        {
            Thread.Sleep(1);
        }

        // What the sessions and the drivers freed goes back to the system.
        NativeHeap.Trim();
    }

    /// <summary>The longest <see cref="Trim"/> waits: releasing a session takes milliseconds.</summary>
    private const int MaxTrimMilliseconds = 5000;

    private int _running;

    /// <summary>Takes the next job; false when the worker should end.</summary>
    private bool Take(out (Action Run, Action<Exception> Failed) job)
    {
        try
        {
            return _jobs.TryTake(out job, _idleMilliseconds, Volatile.Read(ref _trim).Token);
        }
        catch (OperationCanceledException)
        {
            return _jobs.TryTake(out job);
        }
    }

    private void Run((Action Run, Action<Exception> Failed) job)
    {
        if (!EnterBusy())
        {
            FailQuietly(job);
            return;
        }

        bool had = t_session is not null;
        Interlocked.Increment(ref _running);
        try
        {
            job.Run();
        }
        catch (Exception e)
        {
            job.Failed(e);
        }
        finally
        {
            if (!had && t_session is not null)
            {
                Interlocked.Increment(ref _live);
            }

            Interlocked.Decrement(ref _running);
            Interlocked.Decrement(ref _busy);
        }
    }

    private void ReleaseSession()
    {
        if (t_session is not { } session)
        {
            return;
        }

        t_session = null;
        if (!EnterBusy())
        {
            // Process exit: left to the OS.
            return;
        }

        try
        {
            session.Dispose();
            Interlocked.Decrement(ref _live);
            NativeHeap.Trim();
        }
        finally
        {
            Interlocked.Decrement(ref _busy);
        }
    }
}
