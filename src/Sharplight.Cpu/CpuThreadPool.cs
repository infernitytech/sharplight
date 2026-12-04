using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace Sharplight.Cpu;

/// <summary>
/// Dedicated worker threads for <see cref="CpuParallel.For(int, Action{int})"/>. A decode step runs hundreds of short parallel ops, for which
/// waking thread-pool tasks costs more than the work; these workers spin for a short time after each job (like llama.cpp's
/// threadpool) so the next op starts within microseconds, and block on a monitor once idle. One job runs at a time: the
/// caller claims work items through the job's counter together with the workers and returns when all items are done.
/// Jobs are reused (#1525): a loop takes a <see cref="CpuThreadJob"/> that is not the published one and that no worker has entered
/// (<see cref="CpuThreadJob.TryEnter"/>), so a worker still leaving a finished job cannot claim items of the next or see a job half reset.
/// </summary>
internal sealed class CpuThreadPool
{
    private const int SpinChecksPerClockRead = 256;

    private readonly object _gate = new();
    private readonly long _spinTicks;
    private readonly int _workers;
    private CpuThreadJob? _job;
    private long _generation;
    private readonly CpuThreadJob[] _jobs = [new(), new(), new(), new()]; // reused by Run (the only caller at a time)

    /// <summary>Starts <paramref name="workers"/> background threads that spin <paramref name="spinMicroseconds"/> after each job.</summary>
    public CpuThreadPool(int workers, int spinMicroseconds)
    {
        _workers = workers;
        _spinTicks = Stopwatch.Frequency * spinMicroseconds / 1_000_000;
        for (int i = 0; i < workers; i++)
        {
            int id = i;
            var thread = new Thread(() => WorkerLoop(id))
            {
                IsBackground = true,
                Name = $"sharplight-cpu-{i}",
            };
            thread.Start();
        }
    }

    /// <summary>Number of worker threads (the caller is an additional participant).</summary>
    public int Workers => _workers;

    /// <summary>
    /// Runs <paramref name="body"/>(0..<paramref name="count"/>-1) on the caller and up to <paramref name="helpers"/> workers,
    /// split into one item range per participant or, with <paramref name="caches"/> &gt; 1, per last-level cache (see
    /// <see cref="CpuThreadJob"/>). Not reentrant: callers serialize through <see cref="CpuParallel"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Run(int count, int helpers, Action<int> body, int caches = 1)
    {
        var job = IdleJob();
        job.Reset(body, count, Math.Min(helpers, _workers), caches);
        lock (_gate)
        {
            Volatile.Write(ref _job, job);
            _generation++;
            Monitor.PulseAll(_gate);
        }

        job.Work(0);
        var spinner = new SpinWait();
        while (!job.IsComplete)
        {
            spinner.SpinOnce(sleep1Threshold: -1);
        }

        var error = job.Error;
        job.Clear();
        error?.Throw();
    }

    /// <summary>A job of <see cref="_jobs"/> that is not published and that no worker is inside; a new one when all are busy (a descheduled late worker).</summary>
    private CpuThreadJob IdleJob()
    {
        var current = Volatile.Read(ref _job);
        foreach (var job in _jobs)
        {
            if (!ReferenceEquals(job, current) && job.Users == 0)
            {
                return job;
            }
        }

        return new CpuThreadJob();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void WorkerLoop(int id)
    {
        CpuAffinity.PinWorker(id);
        long seen = 0;
        while (true)
        {
            seen = WaitForJob(seen);
            var job = Volatile.Read(ref _job);
            if (job is not null && job.TryEnter(ref _job))
            {
                try
                {
                    if (id < job.Participants)
                    {
                        job.Work(id + 1);
                    }
                }
                finally
                {
                    job.Leave();
                }
            }
        }
    }

    /// <summary>Spins for the configured time after the last job, then blocks until the generation changes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private long WaitForJob(long seen)
    {
        long start = Stopwatch.GetTimestamp();
        int checks = 0;
        while (true)
        {
            long generation = Volatile.Read(ref _generation);
            if (generation != seen)
            {
                return generation;
            }

            Thread.SpinWait(16);
            if (++checks % SpinChecksPerClockRead == 0 && Stopwatch.GetTimestamp() - start > _spinTicks)
            {
                break;
            }
        }

        lock (_gate)
        {
            while (_generation == seen)
            {
                Monitor.Wait(_gate);
            }

            return _generation;
        }
    }
}
