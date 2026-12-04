namespace Sharplight.Runtime.Experts;

/// <summary>
/// The streamed-weight memory of the layers whose experts are on disk, used between prompt passes as a decode tier (docs/benchmarks.md
/// section 331): during decode those layers run on the CPU, so the memory their prompt passes fill from the expert cache sits idle. The tier
/// keeps the experts decode selects most in it, each at its own place in its layer's banks (where the layer's streamed compilation reads
/// it), as many as fit without two of them sharing bytes. A decode pass of such a layer then computes the selected experts the tier holds
/// with the streamed compilation and the others on the CPU (<see cref="CompiledModel"/>); the CPU's share never reads them from disk.
/// A prompt pass overwrites the memory; the next decode pass refills it.
/// </summary>
internal sealed class DeviceExpertTier
{
    /// <summary>Decode passes between two refreshes of the tier's choice (the counts halve at each).</summary>
    internal const int RefreshPasses = 32;

    /// <summary>
    /// How much more a held expert's count weighs when the tier chooses again: a newcomer must be selected that much more often to take its
    /// bytes, so the choice does not churn with the noise of 32 passes (each swap is a copy, mostly from the host cache).
    /// </summary>
    internal const double HeldWeight = 2;

    private readonly Layer?[] _layers;
    private int _passes;
    private bool _stale = true;

    /// <summary>A layer of the tier and what it counts and holds.</summary>
    private sealed class Layer(DeviceTierLayer banks)
    {
        public DeviceTierLayer Banks { get; } = banks;
        public double[] Counts { get; } = new double[banks.Experts];
        public bool[] Held { get; } = new bool[banks.Experts];
    }

    /// <param name="layers">Per segment of the compiled model: the layer when the tier may hold its experts, else null.</param>
    public DeviceExpertTier(IReadOnlyList<DeviceTierLayer?> layers)
    {
        _layers = [.. layers.Select(l => l is null ? null : new Layer(l))];
    }

    /// <summary>Whether the tier may hold experts of segment <paramref name="segment"/>.</summary>
    public bool Covers(int segment) => _layers[segment] is not null;

    /// <summary>Per expert of segment <paramref name="segment"/>'s banks, whether the tier holds it now.</summary>
    public ReadOnlySpan<bool> Held(int segment) => _layers[segment]!.Held;

    /// <summary>Experts the tier holds now, of all layers.</summary>
    public int HeldCount => _layers.Sum(l => l?.Held.Count(h => h) ?? 0);

    /// <summary>
    /// Counts the experts a pass of segment <paramref name="segment"/> selects (ids outside the banks count nothing), each
    /// <paramref name="weight"/> times: 1 for decode passes; a prompt pass of R rows weighs <see cref="RefreshPasses"/> / R, as much as the
    /// decode passes between two refreshes, so the tier the first decode pass after it fills follows the prompt's routing.
    /// </summary>
    public void Record(int segment, ReadOnlySpan<int> expertIds, double weight = 1)
    {
        var counts = _layers[segment]!.Counts;
        foreach (int e in expertIds)
        {
            if ((uint)e < (uint)counts.Length)
            {
                counts[e] += weight;
            }
        }
    }

    /// <summary>
    /// The streamed-weight memory <paramref name="buffer"/> is being overwritten (a prompt pass, or a resident layer's weights): the layers
    /// in it hold no experts any more, and the next decode pass refills the tier.
    /// </summary>
    public void Invalidate(int buffer)
    {
        foreach (var layer in _layers)
        {
            if (layer is not null && layer.Banks.Buffer == buffer)
            {
                SetHeld(layer, [.. Enumerable.Range(0, layer.Held.Length).Where(e => layer.Held[e])], false);
                _stale = true;
            }
        }
    }

    /// <summary>
    /// Before a decode pass: after an invalidation, or every <see cref="RefreshPasses"/> decode passes, chooses the experts to hold again from
    /// the decode counts (halved at each refresh) and copies the newly chosen ones in. <paramref name="usable"/> tells per streamed-weight
    /// memory whether it is free (no layer keeps its weights resident there). Returns the experts copied.
    /// </summary>
    public int Refresh(Func<int, bool> usable)
    {
        if (!_stale && ++_passes < RefreshPasses)
        {
            return 0;
        }

        _passes = 0;
        _stale = false;
        var wanted = Choose(usable);
        int copied = 0;
        // Dropped first: a newly chosen expert may take the bytes of one that left.
        for (int i = 0; i < _layers.Length; i++)
        {
            if (_layers[i] is { } layer)
            {
                SetHeld(layer, [.. Enumerable.Range(0, layer.Held.Length).Where(e => layer.Held[e] && !wanted[i]![e])], false);
            }
        }

        for (int i = 0; i < _layers.Length; i++)
        {
            if (_layers[i] is not { } layer)
            {
                continue;
            }

            int[] added = [.. Enumerable.Range(0, layer.Held.Length).Where(e => wanted[i]![e] && !layer.Held[e])];
            if (added.Length > 0)
            {
                layer.Banks.Fill(added);
                SetHeld(layer, added, true);
                copied += added.Length;
            }

            for (int e = 0; e < layer.Counts.Length; e++)
            {
                layer.Counts[e] *= 0.5;
            }
        }

        return copied;
    }

    /// <summary>
    /// The experts to hold: greedily by count (a held one's times <see cref="HeldWeight"/>), every (layer, expert) that decode selected and whose bytes in the memory overlap no expert taken
    /// before it (on the same device), for the layers whose memory is <paramref name="usable"/>.
    /// </summary>
    private bool[]?[] Choose(Func<int, bool> usable)
    {
        var candidates = new List<(double Count, int Layer, int Expert)>();
        var wanted = new bool[]?[_layers.Length];
        for (int i = 0; i < _layers.Length; i++)
        {
            if (_layers[i] is not { } layer)
            {
                continue;
            }

            wanted[i] = new bool[layer.Held.Length];
            if (!usable(layer.Banks.Buffer))
            {
                continue;
            }

            for (int e = 0; e < layer.Counts.Length; e++)
            {
                if (layer.Counts[e] > 0)
                {
                    candidates.Add((layer.Held[e] ? HeldWeight * layer.Counts[e] : layer.Counts[e], i, e));
                }
            }
        }

        // Ties to the lower layer and expert, so the choice does not depend on the sort's order.
        candidates.Sort((a, b) => b.Count != a.Count ? b.Count.CompareTo(a.Count) : a.Layer != b.Layer ? a.Layer.CompareTo(b.Layer) : a.Expert.CompareTo(b.Expert));
        // Per device, the bytes taken: disjoint ranges sorted by start.
        var taken = new Dictionary<int, List<(ulong Start, ulong End)>>();
        foreach (var (_, i, e) in candidates)
        {
            var layer = _layers[i]!;
            if (!taken.TryGetValue(layer.Banks.Device, out var ranges))
            {
                taken[layer.Banks.Device] = ranges = [];
            }

            if (layer.Banks.Ranges.Any(r => Overlaps(ranges, r.Start + (ulong)(e * r.ExpertBytes), (ulong)r.ExpertBytes)))
            {
                continue;
            }

            foreach (var (start, bytes) in layer.Banks.Ranges)
            {
                ulong from = start + (ulong)(e * bytes);
                int at = ranges.BinarySearch((from, 0), RangeOrder);
                ranges.Insert(at < 0 ? ~at : at, (from, from + (ulong)bytes));
            }

            wanted[i]![e] = true;
        }

        return wanted;
    }

    private static readonly Comparer<(ulong Start, ulong End)> RangeOrder = Comparer<(ulong Start, ulong End)>.Create((a, b) => a.Start.CompareTo(b.Start));

    /// <summary>Whether [<paramref name="from"/>, <paramref name="from"/> + <paramref name="bytes"/>) overlaps one of the sorted disjoint <paramref name="ranges"/>.</summary>
    private static bool Overlaps(List<(ulong Start, ulong End)> ranges, ulong from, ulong bytes)
    {
        int at = ranges.BinarySearch((from, 0), RangeOrder);
        if (at >= 0)
        {
            return true;
        }

        at = ~at;
        return (at > 0 && ranges[at - 1].End > from) || (at < ranges.Count && ranges[at].Start < from + bytes);
    }

    /// <summary>Marks <paramref name="experts"/> of <paramref name="layer"/> held or not, also in its weights' <see cref="DiskExpertTensor.OnDevice"/>.</summary>
    private static void SetHeld(Layer layer, int[] experts, bool held)
    {
        foreach (int e in experts)
        {
            layer.Held[e] = held;
            foreach (var tensor in layer.Banks.Tensors)
            {
                tensor.OnDevice[e] = held;
            }
        }
    }
}
