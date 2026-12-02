using System.Collections.Concurrent;

namespace Sharplight.Shaders;

/// <summary>
/// Process-wide pool of background threads that run Slang compilations. A Slang global session is not thread-safe, so every
/// worker owns a private one (created by the first job that asks for <see cref="Session"/>); the bounded thread count is the degree of
/// compile parallelism. A worker that has had nothing to do for <see cref="DiagnosticSwitches.CompileIdleMilliseconds"/> releases its
/// global session (~190 MB of native memory each) and ends; the next jobs start new workers (#640).
/// </summary>
internal sealed class SlangWorkerPool
{
    /// <summary>The pool shared by every <see cref="SlangCompiler"/>.</summary>
    public static SlangWorkerPool Shared { get; } = new(DiagnosticSwitches.CompileThreads, DiagnosticSwitches.CompileIdleMilliseconds);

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

    /// <summary>Creates a pool.</summary>
    /// <param name="threads">Most workers at once.</param>
    /// <param name="idleMilliseconds">Idle time after which a worker releases its global session and ends; negative = never.</param>
    internal SlangWorkerPool(int threads, int idleMilliseconds)
    {
        _threads = Math.Max(1, threads);
        _idleMilliseconds = idleMilliseconds < 0 ? Timeout.Infinite : idleMilliseconds;
    }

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
    /// Lets the idle workers release their global sessions now, and waits for that (not for workers that are compiling: they release
    /// theirs when they become idle, as always).
    /// </summary>
    public void Trim()
    {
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
        }
    }

    private void ReleaseSession()
    {
        if (t_session is { } session)
        {
            t_session = null;
            session.Dispose();
            Interlocked.Decrement(ref _live);
            NativeHeap.Trim();
        }
    }
}
