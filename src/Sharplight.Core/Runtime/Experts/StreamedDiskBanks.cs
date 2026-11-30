namespace Sharplight.Runtime.Experts;

/// <summary>
/// Fills the expert banks of a streamed compilation from the expert cache's slots, for the devices that stream from it
/// (<see cref="IComputeDevice.StreamsFromExpertCache"/>).
/// </summary>
internal static unsafe class StreamedDiskBanks
{
    /// <summary>
    /// Copies the experts a pass selects (<paramref name="expertIds"/> with <paramref name="selected"/>, else all) of every bank from the expert
    /// cache's slots: bank by bank, a chunk of the cache at a time (<see cref="ExpertStore.ChunkExperts"/>), each chunk held (read where the
    /// cache lacks it) while the next one is read ahead, copied and released once its copies completed. So a cache smaller than a layer still
    /// fills the whole bank, and the pass then runs on the device in one go. The next layer's prediction (<see cref="ExpertPrediction"/>)
    /// waits until the layer's own reads are done (<c>chunked</c> acquires): then all its predicted experts are read ahead
    /// (<see cref="ExpertStore.ReadAheadPredictions"/>), overlapping this layer's compute and the next layer's attention, and stay predicted
    /// through the next layer's chunks.
    /// </summary>
    /// <typeparam name="TBuffer">What identifies a bank's buffer to the device.</typeparam>
    /// <param name="store">The expert cache.</param>
    /// <param name="banks">The banks to fill.</param>
    /// <param name="expertIds">The expert ids of the pass.</param>
    /// <param name="selected">Whether only the experts in <paramref name="expertIds"/> are copied.</param>
    /// <param name="copy">
    /// Copies the given experts of a bank from <see cref="StreamedDiskBank{TBuffer}.Slots"/> to their places in the bank and returns once
    /// the copies completed.
    /// </param>
    /// <returns>The experts copied of every bank together, and of the bank with the most.</returns>
    internal static (long Copied, int MostExperts) Fill<TBuffer>(ExpertStore store, IReadOnlyCollection<StreamedDiskBank<TBuffer>> banks, ReadOnlySpan<int> expertIds,
        bool selected, Action<StreamedDiskBank<TBuffer>, int[]> copy)
    {
        var work = new List<(StreamedDiskBank<TBuffer> Bank, int[] Experts)>();
        int mostExperts = 0;
        long copied = 0;
        foreach (var bank in banks)
        {
            int[] chosen = selected ? Selected(expertIds, bank.Tensor.Experts) : [.. Enumerable.Range(0, bank.Tensor.Experts)];
            mostExperts = Math.Max(mostExperts, chosen.Length);
            copied += chosen.Length;
            int chunk = store.ChunkExperts(bank.Tensor);
            for (int c = 0; c < chosen.Length; c += chunk)
            {
                work.Add((bank, chosen[c..Math.Min(chosen.Length, c + chunk)]));
            }
        }

        for (int w = 0; w < work.Count; w++)
        {
            var (bank, experts) = work[w];
            fixed (nint* pointers = bank.Slots)
            {
                store.Acquire(bank.Tensor, null, experts, (byte**)pointers, null, prefetchLayer: false, chunked: true);
            }

            try
            {
                if (w + 1 < work.Count)
                {
                    store.Prefetch(work[w + 1].Bank.Tensor, null, work[w + 1].Experts);
                    if (RemainingRead(store, work, w + 1))
                    {
                        // Every read the layer still needs is submitted: the next layer's queue behind them.
                        store.ReadAheadPredictions();
                    }
                }
                else
                {
                    // The layer's reads are done: the next layer's predicted experts are read while this layer computes.
                    foreach (var b in banks)
                    {
                        store.EndChunkedPass(b.Tensor);
                    }

                    store.ReadAheadPredictions();
                }

                copy(bank, experts);
            }
            finally
            {
                store.Release(bank.Tensor, null, experts);
            }
        }

        // With the last chunk released, as far as its slots allow.
        store.ReadAheadPredictions();
        return (copied, mostExperts);
    }

    /// <summary>The distinct experts of a bank of <paramref name="experts"/> that <paramref name="expertIds"/> names, in order.</summary>
    private static int[] Selected(ReadOnlySpan<int> expertIds, int experts)
    {
        var used = new bool[experts];
        foreach (int id in expertIds)
        {
            if ((uint)id < (uint)experts)
            {
                used[id] = true;
            }
        }

        return [.. Enumerable.Range(0, experts).Where(e => used[e])];
    }

    /// <summary>Whether the expert cache holds, or reads, every expert of the chunks <paramref name="work"/>[<paramref name="from"/>..].</summary>
    private static bool RemainingRead<TBuffer>(ExpertStore store, List<(StreamedDiskBank<TBuffer> Bank, int[] Experts)> work, int from)
    {
        for (int w = from; w < work.Count; w++)
        {
            if (!store.HoldsOrReads(work[w].Bank.Tensor, work[w].Experts))
            {
                return false;
            }
        }

        return true;
    }
}
