namespace Sharplight.Cuda;

/// <summary>
/// Picks one of a recording's arena placements (the program's launches and its <c>KernelProgram.PlacementAlternatives</c>, #608) by
/// measurement: the first executions take the placements in turn, and once each has run <see cref="Samples"/> times as a replayed graph,
/// the one with the shortest GPU time stays, unless it beats the first placement by less than <see cref="Margin"/>. Placement never
/// changes outputs, so the trial runs are ordinary executions. Under graph edges a placement matters only through the write-after-read
/// edges it adds on the critical path, which depends on launch durations no static estimate predicts well enough (NMS and scatter
/// launches, benchmarks §281).
/// </summary>
internal sealed class PlacementTrial
{
    /// <summary>Measured replays per placement before the choice.</summary>
    public const int Samples = 3;

    /// <summary>An alternative must be at least this much faster (fraction of the first placement's time) to be kept.</summary>
    public const double Margin = 0.005;

    private readonly double[] _best;
    private readonly int[] _measured;
    private int _turn;

    /// <summary>Creates the trial of <paramref name="placements"/> placements (the first is the program's own).</summary>
    public PlacementTrial(int placements)
    {
        _best = new double[placements];
        Array.Fill(_best, double.MaxValue);
        _measured = new int[placements];
    }

    /// <summary>The chosen placement, or -1 while the trial runs.</summary>
    public int Chosen { get; private set; } = -1;

    /// <summary>The other placements' recordings were released after the choice.</summary>
    public bool Released { get; set; }

    /// <summary>The fastest GPU time measured per placement (ms; <see cref="double.MaxValue"/> when none).</summary>
    public IReadOnlyList<double> Best => _best;

    /// <summary>The placement of the next execution.</summary>
    public int Next()
    {
        if (Chosen >= 0)
        {
            return Chosen;
        }

        if (_turn >= _best.Length * (Samples + 1) * 4)
        {
            Chosen = 0;   // the recordings are not replayed as graphs (no capture): nothing to compare
            return 0;
        }

        return _turn++ % _best.Length;
    }

    /// <summary>Records the GPU time of a replay of <paramref name="placement"/>; decides once every placement has its samples.</summary>
    public void Record(int placement, double ms)
    {
        if (Chosen >= 0 || ms <= 0)
        {
            return;
        }

        _best[placement] = Math.Min(_best[placement], ms);
        _measured[placement]++;
        if (_measured.Any(m => m < Samples))
        {
            return;
        }

        int best = 0;
        for (int p = 1; p < _best.Length; p++)
        {
            if (_best[p] < _best[best])
            {
                best = p;
            }
        }

        Chosen = _best[best] < _best[0] * (1 - Margin) ? best : 0;
    }
}
