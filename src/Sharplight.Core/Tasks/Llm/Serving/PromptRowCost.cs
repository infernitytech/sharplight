namespace Sharplight.Llm.Serving;

/// <summary>
/// Online price of a step by its decode and prompt rows, for <see cref="EngineOptions.MaxInterTokenLatency"/> (#1555): the decode-only step
/// of its decode rows plus what its prompt rows add, <c>extra ≈ Fixed + PerRow · promptRows</c>, fitted by exponentially weighted least
/// squares over every prompt-bearing step (prompt steps of a few dozen rows beside decoding sequences included). The token-tile fit
/// (<see cref="TileStepCost"/>) sees only steps of at least one tile; under a tight bound those stop, so its price stayed where the first
/// large steps left it and over-predicted the small steps the bound ran 2.3x (#1555: 58 rows predicted 19.9 ms, measured 8.4 ms), and the
/// bound never ran a larger step that could have corrected it. Here the steps the bound runs are the ones that price the next. Steps that
/// recorded a new step shape are left out (the first runs of a shape cost far more than its later replays), as are steps far slower than
/// predicted once the fit is established (a host stall). Nothing here knows a model. Not thread-safe (the scheduler thread owns it).
/// </summary>
internal sealed class PromptRowCost
{
    /// <summary>Weight of the previous statistics per new prompt-bearing step.</summary>
    private const double Decay = 0.95;
    /// <summary>Weight of the previous value of a decode-only price.</summary>
    private const double Smoothing = 0.8;
    /// <summary>Most a slower decode-only step counts in its price, as a multiple of the price (a step that waited for the host's CPU share).</summary>
    private const double DecodeStallCap = 1.25;
    /// <summary>Prompt-bearing steps before the fit is used.</summary>
    private const int MinPromptSteps = 4;
    /// <summary>A prompt-bearing step whose added time exceeds this many times the prediction (plus 1 ms) once fitted counts as an outlier.</summary>
    private const double OutlierFactor = 3;

    private readonly Dictionary<int, double> _decode = [];
    private double _w, _x, _y, _xx, _xy;
    private int _promptSteps;
    private double _fixed, _perRow;

    /// <summary>Whether enough prompt-bearing steps were seen for <see cref="StepMs"/>.</summary>
    public bool Fitted => _promptSteps >= MinPromptSteps;

    /// <summary>Fitted milliseconds that a step's prompt rows add regardless of their count.</summary>
    public double FixedMs => _fixed;

    /// <summary>Fitted milliseconds per prompt row.</summary>
    public double PerRowMs => _perRow;

    /// <summary>
    /// Adds a step: its decode (one-row) rows, its prompt rows (pad rows of a shape bucket included: they cost what prompt rows cost) and
    /// its time in milliseconds. <paramref name="recorded"/>: the step recorded a new step shape (left out of the prompt-row fit).
    /// </summary>
    public void Observe(int decodeRows, int promptRows, double ms, bool recorded = false)
    {
        if (ms <= 0 || decodeRows + promptRows <= 0 || recorded)
        {
            return;
        }

        if (promptRows <= 0)
        {
            // Faster steps pull the price down quickly, slower ones count at most DecodeStallCap times the price.
            _decode[decodeRows] = !_decode.TryGetValue(decodeRows, out double d) ? ms
                : ms < d ? 0.5 * (d + ms) : Smoothing * d + (1 - Smoothing) * Math.Min(ms, DecodeStallCap * d);
            return;
        }

        // A step without decode rows (a wave of prompts) still pays what a one-row step pays for the step itself.
        if (DecodeOnlyMs(Math.Max(1, decodeRows)) is not { } baseMs)
        {
            return;
        }

        double extra = Math.Max(0, ms - baseMs);
        if (Fitted && extra > OutlierFactor * ExtraMs(promptRows) + 1)
        {
            return;
        }

        _w = Decay * _w + 1;
        _x = Decay * _x + promptRows;
        _y = Decay * _y + extra;
        _xx = Decay * _xx + (double)promptRows * promptRows;
        _xy = Decay * _xy + promptRows * extra;
        _promptSteps++;

        double meanX = _x / _w, meanY = _y / _w;
        double varX = _xx / _w - meanX * meanX;
        double slope = _promptSteps == 1 ? meanY / Math.Max(1, meanX) : _perRow;
        if (varX > 1e-6 * Math.Max(1, meanX * meanX))
        {
            slope = (_xy / _w - meanX * meanY) / varX;
        }

        // Prompt rows never make a step cheaper: both terms stay non-negative (the fit can tilt either way while the steps seen span a
        // narrow range of rows).
        _perRow = Math.Max(slope, 0);
        _fixed = Math.Max(meanY - _perRow * meanX, 0);
    }

    /// <summary>
    /// Predicted milliseconds of a step of <paramref name="decodeRows"/> decode rows and <paramref name="promptRows"/> prompt rows (null
    /// before <see cref="Fitted"/> or before a decode-only step was seen).
    /// </summary>
    public double? StepMs(int decodeRows, int promptRows)
    {
        if (!Fitted || DecodeOnlyMs(Math.Max(1, decodeRows)) is not { } baseMs)
        {
            return null;
        }

        return baseMs + (promptRows > 0 ? ExtraMs(promptRows) : 0);
    }

    private double ExtraMs(int promptRows) => _fixed + _perRow * promptRows;

    /// <summary>
    /// The decode-only step price of <paramref name="decodeRows"/> rows: the lowest price measured for at least as many decode rows (a step
    /// with fewer rows costs no more), else the price of the nearest count below (null before any decode-only step).
    /// </summary>
    private double? DecodeOnlyMs(int decodeRows)
    {
        double? atLeast = null;
        int below = 0;
        foreach (var (rows, ms) in _decode)
        {
            if (rows >= decodeRows)
            {
                atLeast = atLeast is { } m ? Math.Min(m, ms) : ms;
            }
            else if (rows > below)
            {
                below = rows;
            }
        }

        return atLeast ?? (below > 0 ? _decode[below] : null);
    }
}
