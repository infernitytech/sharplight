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
/// A source the copy loop already released is never materialized again by the background threads: they skip sources marked uploaded and
/// release once more a source that was marked while they produced it, so no derived copy survives the upload. A later read of a released
/// source (another segment or compiled model filling its own buffer) produces the data again.
/// </remarks>
internal sealed class WeightMaterialization
{
    private const int Parallelism = 4;

    private readonly Dictionary<IWeightSource, int> _remaining = new(ReferenceEqualityComparer.Instance);
    private readonly ConcurrentDictionary<IWeightSource, byte> _uploaded = new(ReferenceEqualityComparer.Instance);
    private readonly Task _task;

    private WeightMaterialization(List<BufferDecl> weights, CancellationToken ct)
    {
        foreach (var source in weights.Select(b => b.Weight?.Source).OfType<IWeightSource>())
        {
            _remaining[source] = _remaining.GetValueOrDefault(source) + 1;
        }

        var lazy = _remaining.Keys.Where(source => source.TryGetPointer() == 0).ToList();
        _task = LoadThreads.ForEachAsync(lazy, Parallelism, Produce, ct);
    }

    /// <summary>Starts producing the lazily computed weights of <paramref name="weights"/> (the buffers the segment uploads, in upload order).</summary>
    internal static WeightMaterialization Start(List<BufferDecl> weights, CancellationToken ct) => new(weights, ct);

    /// <summary>
    /// Notes that the copy loop finished reading <paramref name="buffer"/>'s weight; releases the source's lazily computed data when no
    /// later buffer of the list reads it. Called by the copy loop's thread only.
    /// </summary>
    internal void Uploaded(BufferDecl buffer)
    {
        if (buffer.Weight?.Source is not { } source || !_remaining.TryGetValue(source, out int left))
        {
            return;
        }

        if (left > 1)
        {
            _remaining[source] = left - 1;
            return;
        }

        _remaining.Remove(source);
        _uploaded[source] = 0;
        source.Release();
    }

    /// <summary>Waits for the background threads; a cancelled load's stopped reads are not an error.</summary>
    internal void Wait(CancellationToken ct)
    {
        try
        {
            _task.Wait(CancellationToken.None);
        }
        catch (AggregateException) when (ct.IsCancellationRequested)
        {
            // The background reads stopped because of the cancellation.
        }
    }

    private void Produce(IWeightSource source)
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
            return;
        }

        if (_uploaded.ContainsKey(source))
        {
            // The copy loop read and released the weight while this thread produced it.
            source.Release();
        }
    }
}
