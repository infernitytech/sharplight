using System.Collections.Concurrent;

namespace Sharplight.Runtime;

/// <summary>
/// Collects llama-imatrix's statistics of the activations entering matrix products: per product weight (<c>MatMul</c> input 1,
/// <c>MatMulId</c> input 1) and input column the sum of the squared activations, their sum, and the number of activation rows, per
/// expert for expert banks (<c>MatMulId</c>, an item per (token, slot) routed to the expert). Set it on <see cref="DeviceOptions.MatMulInputStatistics"/>
/// of a CPU, Vulkan or CUDA device before compiling a model on it: every compiled product whose weight <see cref="Filter"/> accepts then adds
/// the f32 rows it multiplies before the product runs. Metal devices ignore it; compilations without it run no extra work.
/// </summary>
/// <remarks>
/// The sums are accumulated in f32 in row order (for <c>MatMulId</c> slot by slot, each slot's tokens in order), as llama-imatrix does.
/// The CPU adds to the entries as the products run; entries are thread-safe against concurrent runs of different products. The GPU
/// providers sum the same way (one thread per input column walks the rows in order) into device buffers of each compiled segment and add
/// them to the entries on <see cref="Flush"/> (also when the segment is disposed); between flushes the device sums continue in f32, so a
/// single flush at the end gives the CPU's order. The rows are the GPU's own activations (f32 rows of its kernels, whose GEMMs may round
/// their inputs differently), so values drift from the CPU's by the providers' activation rounding; counts are equal.
/// </remarks>
public sealed class MatMulInputStatistics
{
    private readonly ConcurrentDictionary<string, Entry> _entries = new(StringComparer.Ordinal);
    private readonly List<Action> _sources = [];

    /// <summary>Which product weights (by weight name) to collect; null collects every product weight.</summary>
    public Func<string, bool>? Filter { get; init; }

    /// <summary>
    /// Plain matmul runs with fewer activation rows than this are skipped (llama-imatrix skips <c>MUL_MAT</c>s of fewer than 16 rows, never a
    /// <c>MUL_MAT_ID</c>; default 1).
    /// </summary>
    public int MinRows { get; init; } = 1;

    /// <summary>The entries collected so far, by weight name.</summary>
    public IReadOnlyDictionary<string, Entry> Entries => _entries;

    /// <summary>
    /// Adds what the devices collected since the last flush to the entries (GPU segments sum on the device). Call it when no run of a model
    /// compiled with the collector is in progress, before reading <see cref="Entries"/>; it waits for the segments' pending work.
    /// </summary>
    public void Flush()
    {
        Action[] sources;
        lock (_sources)
        {
            sources = [.. _sources];
        }

        foreach (var flush in sources)
        {
            flush();
        }
    }

    /// <summary>
    /// Registers a device-side accumulator (a compiled GPU segment): <paramref name="flush"/> adds its sums to the entries and restarts them
    /// at zero. Disposing the result unregisters it.
    /// </summary>
    /// <param name="flush">Adds the accumulated sums to the entries (<see cref="Entry.Add"/>) and zeroes them.</param>
    public IDisposable AddSource(Action flush)
    {
        ArgumentNullException.ThrowIfNull(flush);
        lock (_sources)
        {
            _sources.Add(flush);
        }

        return new SourceRegistration(this, flush);
    }

    private void RemoveSource(Action flush)
    {
        lock (_sources)
        {
            _sources.Remove(flush);
        }
    }

    /// <summary>Forgets every collected value (the entries stay, with zero sums and counts); device sums are flushed first.</summary>
    public void Clear()
    {
        Flush();
        foreach (var e in _entries.Values)
        {
            lock (e.Lock)
            {
                Array.Clear(e.SumSquares);
                Array.Clear(e.Sums);
                Array.Clear(e.Counts);
            }
        }
    }

    /// <summary>
    /// The entry of <paramref name="weight"/> (created on first use), or null when <see cref="Filter"/> rejects it.
    /// </summary>
    /// <param name="weight">The product weight's name.</param>
    /// <param name="experts">Expert slices of the weight (1 for a plain matmul).</param>
    /// <param name="columns">Input columns (K).</param>
    /// <exception cref="InvalidOperationException">The weight was tracked before with another shape.</exception>
    public Entry? Track(string weight, int experts, int columns)
    {
        if (Filter is { } filter && !filter(weight))
        {
            return null;
        }

        var e = _entries.GetOrAdd(weight, w => new Entry(w, experts, columns));
        if (e.Experts != experts || e.Columns != columns)
        {
            throw new InvalidOperationException($"{weight} is used as {experts} x {columns} and as {e.Experts} x {e.Columns}.");
        }

        return e;
    }

    private sealed class SourceRegistration(MatMulInputStatistics owner, Action flush) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
            {
                owner.RemoveSource(flush);
            }
        }
    }

    /// <summary>The statistics of one product weight.</summary>
    public sealed class Entry
    {
        internal Entry(string weight, int experts, int columns)
        {
            Weight = weight;
            Experts = experts;
            Columns = columns;
            SumSquares = new float[(long)experts * columns];
            Sums = new float[(long)experts * columns];
            Counts = new long[experts];
        }

        /// <summary>The weight's name.</summary>
        public string Weight { get; }

        /// <summary>Expert slices (1 for a plain matmul weight).</summary>
        public int Experts { get; }

        /// <summary>Input columns (K) per slice.</summary>
        public int Columns { get; }

        /// <summary>Sum of the squared activations, [experts, columns] (llama-imatrix's <c>in_sum2</c>).</summary>
        public float[] SumSquares { get; }

        /// <summary>Sum of the activations, [experts, columns] (llama-imatrix's <c>in_sum</c>).</summary>
        public float[] Sums { get; }

        /// <summary>Activation rows added per expert slice (llama-imatrix's <c>counts</c>).</summary>
        public long[] Counts { get; }

        internal object Lock { get; } = new();

        /// <summary>
        /// Adds sums collected elsewhere (a GPU segment's device buffers) to the entry: [experts, columns] squares and sums, row counts per
        /// expert slice.
        /// </summary>
        /// <exception cref="ArgumentException">A span's length does not match the entry's shape.</exception>
        public void Add(ReadOnlySpan<float> sumSquares, ReadOnlySpan<float> sums, ReadOnlySpan<uint> counts)
        {
            if (sumSquares.Length != SumSquares.Length || sums.Length != Sums.Length || counts.Length != Counts.Length)
            {
                throw new ArgumentException($"{Weight}: the sums do not match the entry's {Experts} x {Columns} shape.");
            }

            lock (Lock)
            {
                for (int i = 0; i < SumSquares.Length; i++)
                {
                    SumSquares[i] += sumSquares[i];
                    Sums[i] += sums[i];
                }

                for (int e = 0; e < Counts.Length; e++)
                {
                    Counts[e] += counts[e];
                }
            }
        }

        /// <summary>
        /// The importance values llama-quantize derives from the entry: <see cref="SumSquares"/> divided by the slice's count (whole
        /// slices without rows get 1), [experts, columns].
        /// </summary>
        public float[] Importance()
        {
            var v = new float[SumSquares.Length];
            for (int e = 0; e < Experts; e++)
            {
                long n = Counts[e];
                for (int j = 0; j < Columns; j++)
                {
                    long i = (long)e * Columns + j;
                    v[i] = n > 0 ? SumSquares[i] / n : 1f;
                }
            }

            return v;
        }
    }
}
