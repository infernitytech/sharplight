using System.Collections.Concurrent;
using Sharplight.Models;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The host side of one segment's weight upload (#1895): produces the weights that are computed on first read (layout conversions,
/// gathered rows, folded constants: <see cref="IWeightSource.Materialize"/>) on several threads while the copy loop uploads the ones
/// before them, and drops each such weight's host copy (<see cref="IWeightSource.Release"/>) once the copy loop uploaded the last buffer
/// of the list that reads it. Without the release a derived weight stayed in the managed heap for the model's lifetime beside its
/// device copy (#1886: Evo 2's reordered projections). Mapped weights need neither (both calls are no-ops for them).
/// </summary>
/// <remarks>
/// A source the copy loop already released is never materialized again by the background threads: a background thread checks the mark and
/// produces the source under the source's gate, and the copy loop marks and releases it under the same gate, so neither can come between
/// the other's check and act (#2157: a thread that checked the mark, then lost the CPU while the copy loop read, uploaded and released the
/// weight, produced it a second time). No derived copy survives the upload. A later read of a released source (another segment or
/// compiled model filling its own buffer) produces the data again.
/// <para>
/// A weight the lowering computes from a model weight (<see cref="TransientWeightSource.Reads"/>: the split-f16 parts and scales of an
/// f32 projection, tap-major convolution weights) counts as a reader of that weight: the model weight's data is released after the last
/// buffer that reads it directly or through such a weight. Released after its own buffer alone, a derived model weight was produced
/// again for the split parts whenever the copy loop got there before the background threads (a load whose kernels compile at the same
/// time), and that second copy stayed in the managed heap, since nothing released it (#2550).
/// </para>
/// </remarks>
internal sealed class WeightMaterialization
{
    private const int Parallelism = 4;

    private readonly Dictionary<IWeightSource, int> _remaining = new(ReferenceEqualityComparer.Instance);
    /// <summary>One gate per source (filled by the constructor, read-only after it): orders a background production against the release.</summary>
    private readonly Dictionary<IWeightSource, Lock> _gates = new(ReferenceEqualityComparer.Instance);
    private readonly ConcurrentDictionary<IWeightSource, byte> _uploaded = new(ReferenceEqualityComparer.Instance);
    private readonly List<IWeightSource> _lazy;
    private readonly CancellationToken _ct;
    private Task? _task;

    /// <summary>
    /// Test seam (#2545): set on the loading thread, the background threads start only once the copy loop is done (in <see cref="Wait"/>), so
    /// the copy loop reads every weight first — the order a load gets when other loads of the process keep the shared load threads busy
    /// (<see cref="LoadThreads.ForEachAsync"/>), as in a full GPU test suite. Flows with the execution context, so it affects only that load.
    /// </summary>
    internal static readonly AsyncLocal<bool> ProduceAfterUpload = new();

    private WeightMaterialization(List<BufferDecl> weights, CancellationToken ct)
    {
        foreach (var source in weights.Select(b => b.Weight?.Source).OfType<IWeightSource>().SelectMany(Read))
        {
            _remaining[source] = _remaining.GetValueOrDefault(source) + 1;
            _gates.TryAdd(source, new Lock());
        }

        _lazy = _remaining.Keys.Where(source => source.TryGetPointer() == 0).ToList();
        _ct = ct;
        if (!ProduceAfterUpload.Value)
        {
            _task = LoadThreads.ForEachAsync(_lazy, Parallelism, Produce, ct);
        }
    }

    /// <summary>Starts producing the lazily computed weights of <paramref name="weights"/> (the buffers the segment uploads, in upload order).</summary>
    internal static WeightMaterialization Start(List<BufferDecl> weights, CancellationToken ct) => new(weights, ct);

    /// <summary>
    /// Notes that the copy loop finished reading <paramref name="buffer"/>'s weight; releases the source's lazily computed data when no
    /// later buffer of the list reads it. Called by the copy loop's thread only.
    /// </summary>
    internal void Uploaded(BufferDecl buffer)
    {
        if (buffer.Weight?.Source is not { } uploaded)
        {
            return;
        }

        foreach (var source in Read(uploaded))
        {
            Done(source);
        }
    }

    /// <summary>The sources an upload of <paramref name="source"/> reads: itself and the model weight it is computed from, if any.</summary>
    private static IEnumerable<IWeightSource> Read(IWeightSource source)
        => source is TransientWeightSource { Reads: { } original } ? [source, original] : [source];

    /// <summary>One reader of <paramref name="source"/> was uploaded: releases its data after the last one.</summary>
    private void Done(IWeightSource source)
    {
        if (!_remaining.TryGetValue(source, out int left))
        {
            return;
        }

        if (left > 1)
        {
            _remaining[source] = left - 1;
            return;
        }

        _remaining.Remove(source);
        lock (_gates[source])
        {
            _uploaded[source] = 0;
            source.Release();
        }
    }

    /// <summary>Waits for the background threads; a cancelled load's stopped reads are not an error.</summary>
    internal void Wait(CancellationToken ct)
    {
        try
        {
            _task ??= LoadThreads.ForEachAsync(_lazy, Parallelism, Produce, _ct);
            _task.Wait(CancellationToken.None);
        }
        catch (AggregateException) when (ct.IsCancellationRequested)
        {
            // The background reads stopped because of the cancellation.
        }
    }

    private void Produce(IWeightSource source)
    {
        lock (_gates[source])
        {
            if (_uploaded.ContainsKey(source))
            {
                return;
            }

            try
            {
                source.Materialize();
            }
            catch (Exception)
            {
                // The producer's exception is cached and rethrown by the copy loop's read of this weight.
            }
        }
    }
}
