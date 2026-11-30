using System.Runtime.ExceptionServices;

namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>
/// Runs independent work items (code-blocks, wavelet rows / column groups) on the thread pool with per-worker scratch state, or inline
/// when there is too little work to pay for the hand-off. Exceptions surface unwrapped, as from the sequential loop.
/// </summary>
internal static class ParallelWork
{
    /// <summary>Runs <paramref name="body"/> over <c>[0, count)</c> in chunks of at least <paramref name="minChunk"/> items.</summary>
    /// <typeparam name="TScratch">Per-worker scratch state.</typeparam>
    /// <param name="count">Number of items.</param>
    /// <param name="minChunk">Fewest items per chunk; with fewer than two chunks the loop runs inline.</param>
    /// <param name="scratch">Creates a worker's scratch state.</param>
    /// <param name="body">Processes items <c>[start, end)</c> with the worker's scratch state.</param>
    public static void For<TScratch>(int count, int minChunk, Func<TScratch> scratch, Action<int, int, TScratch> body)
    {
        int chunks = Math.Min(count / Math.Max(minChunk, 1), Environment.ProcessorCount * 4);
        if (chunks < 2)
        {
            if (count > 0)
            {
                body(0, count, scratch());
            }

            return;
        }

        try
        {
            Parallel.For(
                0,
                chunks,
                scratch,
                (chunk, _, state) =>
                {
                    body((int)((long)count * chunk / chunks), (int)((long)count * (chunk + 1) / chunks), state);
                    return state;
                },
                _ => { });
        }
        catch (AggregateException error) when (error.InnerExceptions.Count > 0)
        {
            ExceptionDispatchInfo.Capture(error.InnerExceptions[0]).Throw();
            throw;
        }
    }
}
