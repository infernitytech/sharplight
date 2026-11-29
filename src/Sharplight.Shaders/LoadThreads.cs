using System.Collections.Concurrent;
using System.Runtime.ExceptionServices;

namespace Sharplight.Shaders;

/// <summary>
/// Threads of their own for the work of a model load (kernel loading, weight materialization and host-side weight copies), so a load
/// does not use up the .NET thread pool of the process that hosts the engine (#386). Kernel loads block for seconds on Slang/NVRTC
/// compiles; on pool threads that made the pool inject 150+ threads and delayed every awaited continuation in a server by seconds.
/// </summary>
internal static class LoadThreads
{
    /// <summary>
    /// Bounded scheduler of the short parallel loops of a load (<see cref="Parallel.For(int, int, ParallelOptions, Action{int})"/> with
    /// <see cref="Options"/>): one thread per processor, started on demand and ended after a while without work. A loop's caller runs
    /// pieces itself, and a task may run inline on a waiting thread, so nested loops cannot deadlock on the bound.
    /// </summary>
    public static TaskScheduler Scheduler { get; } = new BoundedScheduler(Environment.ProcessorCount, "sharplight-load");

    /// <summary>Parallel options that run a loop's pieces on <see cref="Scheduler"/>.</summary>
    public static ParallelOptions Options { get; } = new() { TaskScheduler = Scheduler, MaxDegreeOfParallelism = Environment.ProcessorCount };

    /// <summary>
    /// The threads of <see cref="ForEachAsync"/>: one per processor, shared by every load of the process (concurrent loads queue on them
    /// rather than each starting threads of its own, which multiplied the native allocator's per-thread arenas).
    /// </summary>
    private static readonly TaskScheduler s_blocking = new BoundedScheduler(Environment.ProcessorCount, "sharplight-load-wait");

    /// <summary>
    /// Runs <paramref name="body"/> for every item on up to <paramref name="parallelism"/> dedicated load threads (for bodies that block,
    /// such as waiting for a kernel that is still compiling). Items are taken in order; after the first exception no new item starts.
    /// </summary>
    /// <returns>A task that completes when every started body has returned: faulted with the first exception, or cancelled.</returns>
    public static Task ForEachAsync<T>(IReadOnlyList<T> items, int parallelism, Action<T> body, CancellationToken ct)
    {
        var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int count = Math.Min(Math.Max(1, parallelism), items.Count);
        if (count == 0)
        {
            done.SetResult();
            return done.Task;
        }

        int next = -1;
        int running = count;
        ExceptionDispatchInfo? failure = null;
        void Work()
        {
            try
            {
                while (Volatile.Read(ref failure) is null && !ct.IsCancellationRequested)
                {
                    int i = Interlocked.Increment(ref next);
                    if (i >= items.Count)
                    {
                        break;
                    }

                    body(items[i]);
                }
            }
            catch (Exception e)
            {
                Interlocked.CompareExchange(ref failure, ExceptionDispatchInfo.Capture(e), null);
            }

            if (Interlocked.Decrement(ref running) == 0)
            {
                if (failure is not null)
                {
                    done.SetException(failure.SourceException);
                }
                else if (ct.IsCancellationRequested && Volatile.Read(ref next) < items.Count - 1)
                {
                    done.SetCanceled(ct);
                }
                else
                {
                    done.SetResult();
                }
            }
        }

        for (int t = 0; t < count; t++)
        {
            Task.Factory.StartNew(Work, CancellationToken.None, TaskCreationOptions.DenyChildAttach, s_blocking);
        }

        return done.Task;
    }

    /// <summary>A task scheduler with a bounded number of dedicated threads; idle threads end after <see cref="IdleTimeout"/>.</summary>
    private sealed class BoundedScheduler(int threads, string name) : TaskScheduler
    {
        private static readonly TimeSpan IdleTimeout = TimeSpan.FromSeconds(30);
        private readonly BlockingCollection<Task> _queue = [];
        private int _threads;
        private int _idle;

        public override int MaximumConcurrencyLevel => threads;

        protected override void QueueTask(Task task)
        {
            _queue.Add(task);
            // Enough idle threads for every queued task: no new thread. (Only checking for an idle thread left a burst of tasks queued
            // behind one idle thread, which ran a ForEachAsync of 8 one item at a time.)
            if (Volatile.Read(ref _idle) >= _queue.Count)
            {
                return;
            }

            int started = Volatile.Read(ref _threads);
            while (started < threads)
            {
                if (Interlocked.CompareExchange(ref _threads, started + 1, started) == started)
                {
                    new Thread(Work) { IsBackground = true, Name = $"{name} {started}" }.Start();
                    return;
                }

                started = Volatile.Read(ref _threads);
            }
        }

        // Inlining is always allowed: TryExecuteTask runs a task once, so a queued copy that a worker takes later is skipped.
        protected override bool TryExecuteTaskInline(Task task, bool taskWasPreviouslyQueued) => TryExecuteTask(task);

        protected override IEnumerable<Task> GetScheduledTasks() => _queue.ToArray();

        private void Work()
        {
            while (true)
            {
                Interlocked.Increment(ref _idle);
                bool took = _queue.TryTake(out var task, IdleTimeout);
                Interlocked.Decrement(ref _idle);
                if (took)
                {
                    TryExecuteTask(task!);
                    continue;
                }

                Interlocked.Decrement(ref _threads);
                // A task queued while this thread gave up found it idle and started no thread: take it after all.
                if (_queue.Count > 0)
                {
                    if (Interlocked.Increment(ref _threads) <= threads)
                    {
                        continue;
                    }

                    Interlocked.Decrement(ref _threads);
                }

                return;
            }
        }
    }
}
