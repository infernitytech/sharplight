namespace Sharplight.Runtime.Experts;

/// <summary>
/// The per-pass decision of <see cref="ExpertStore.PredictsPass"/>. Passes above <see cref="PredictionGate.MaxRows"/> rows (prompts) always
/// predict and restart the decision. Decode-sized passes keep a decayed mean of the experts each pass read (misses plus experts read ahead and
/// then used: the same count whether or not the pass predicted) and:
/// <list type="bullet">
/// <item>skip while the mean is at most <see cref="PredictionGate.Reads"/> (the cache holds what decode selects; a skipping pass sees every read
/// as a miss, so the next passes notice when decode reads again);</item>
/// <item>else run a trial: passes alternate between predicting and not in ABBA order (next-layer predictions serve the same pass, so
/// neighbouring passes compare fairly, and the order cancels a trend) until each mode has <see cref="PredictionGate.TrialPasses"/> passes, and the
/// mode with the shorter median time to the next pass (predicting by at least <see cref="PredictionGate.Margin"/>) runs for
/// <see cref="PredictionGate.RunPasses"/> passes that read (quiet passes skip in
/// between without ending it). On a fast drive the copied routers can cost more than the waits they save
/// even while decode reads (docs/benchmarks.md section 315), on a slow one they pay.</item>
/// </list>
/// Not thread-safe (the store calls it under its lock).
/// </summary>
internal sealed class PredictionGateState
{
    /// <summary>Reasons of <see cref="Decide"/>: a prompt-sized pass.</summary>
    public const char Prompt = 'p';

    /// <summary>The first decode-sized pass after a prompt (its reads are the prompt's).</summary>
    public const char First = 'f';

    /// <summary>The cache holds what decode reads.</summary>
    public const char Quiet = 'q';

    /// <summary>A pass of a trial.</summary>
    public const char Trial = 't';

    /// <summary>A pass of the trial's winner.</summary>
    public const char Run = 'r';

    /// <summary>Every pass that reads predicts (no trials).</summary>
    public const char Reads = 'x';

    private double _reads = -1;
    private long _lastStart;
    private bool _lastTrial;
    private bool _lastPredicted;
    private bool _inTrial;
    private int _trialIndex;
    private int _runLeft;
    private bool _winner = true;
    private readonly List<double> _on = [];
    private readonly List<double> _off = [];

    /// <summary>The time from the previous decode-sized pass to this one in ms (0 after a prompt).</summary>
    public double LastIntervalMs { get; private set; }

    /// <summary>The medians of the last finished trial in ms (predicting, not), or null before the first.</summary>
    public (double On, double Off)? LastTrial { get; private set; }

    /// <summary>Whether the pass about to start predicts.</summary>
    /// <param name="gate">The gate's settings.</param>
    /// <param name="rows">Rows of the pass.</param>
    /// <param name="reads">Experts read since the previous call (by the previous pass).</param>
    /// <param name="timestamp">Now (<see cref="System.Diagnostics.Stopwatch.GetTimestamp"/> units).</param>
    /// <param name="reason">Why (<see cref="Prompt"/>, <see cref="First"/>, ...).</param>
    public bool Decide(PredictionGate gate, long rows, long reads, long timestamp, out char reason)
    {
        LastIntervalMs = _lastStart == 0 ? 0 : (timestamp - _lastStart) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        if (_lastTrial && _inTrial)
        {
            (_lastPredicted ? _on : _off).Add(LastIntervalMs);
        }

        if (!gate.Enabled || rows > gate.MaxRows)
        {
            // A prompt's reads and time say nothing about decode: start again from the next decode pass.
            _reads = -1;
            _lastStart = 0;
            _lastTrial = false;
            _inTrial = false;
            _runLeft = 0;
            LastIntervalMs = 0;
            reason = Prompt;
            return true;
        }

        bool predict;
        if (_reads < 0)
        {
            _reads = double.PositiveInfinity;
            (predict, reason) = (true, First);
        }
        else
        {
            _reads = double.IsPositiveInfinity(_reads) ? reads : gate.Decay * _reads + (1 - gate.Decay) * reads;
            if (_reads <= gate.Reads)
            {
                // Nothing to read ahead: skip. A trial or run in progress goes on with the next pass that reads.
                (predict, reason) = (false, Quiet);
            }
            else if (gate.TrialPasses <= 0)
            {
                (predict, reason) = (true, Reads);
            }
            else
            {
                if (!_inTrial && _runLeft <= 0)
                {
                    _inTrial = true;
                    _trialIndex = 0;
                    _on.Clear();
                    _off.Clear();
                }

                if (_inTrial && _on.Count >= gate.TrialPasses && _off.Count >= gate.TrialPasses)
                {
                    double on = Median(_on), off = Median(_off);
                    LastTrial = (on, off);
                    _winner = on < off * (1 - gate.Margin);
                    _inTrial = false;
                    _runLeft = gate.RunPasses;
                }

                if (_inTrial)
                {
                    // ABBA order (predict, skip, skip, predict, ...): a trend in the pass times (the cache warming up after a prompt) weighs on both alike.
                    predict = (_trialIndex++ & 3) is 0 or 3;
                    reason = Trial;
                }
                else
                {
                    _runLeft--;
                    (predict, reason) = (_winner, Run);
                }
            }
        }

        _lastStart = timestamp;
        _lastTrial = reason == Trial;
        _lastPredicted = predict;
        return predict;
    }

    private static double Median(List<double> values)
    {
        var sorted = values.Order().ToList();
        int n = sorted.Count;
        return n % 2 == 1 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
    }
}
