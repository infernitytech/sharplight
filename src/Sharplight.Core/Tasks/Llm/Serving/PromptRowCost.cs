namespace Sharplight.Llm.Serving;

/// <summary>
/// Online price of a step by its decode and prompt rows, for <see cref="EngineOptions.MaxInterTokenLatency"/> (#1555): the decode-only step
/// of its decode rows plus what its prompt rows add, <c>extra ≈ Fixed + PerRow · promptRows</c>, fitted by exponentially weighted least
/// squares over every prompt-bearing step (prompt steps of a few dozen rows beside decoding sequences included). The token-tile fit
/// (<see cref="TileStepCost"/>) sees only steps of at least one tile; under a tight bound those stop, so its price stayed where the first
/// large steps left it and over-predicted the small steps the bound ran 2.3x (#1555: 58 rows predicted 19.9 ms, measured 8.4 ms), and the
/// bound never ran a larger step that could have corrected it. Here the steps the bound runs are the ones that price the next. Steps that
/// recorded a new step shape are left out (the first runs of a shape cost far more than its later replays), as are steps far slower than
/// predicted once the fit is established (a host stall). With token tiles (#1777) the fit has a third term, <c>Tile · tiles</c>: the token
/// tiles the prompt rows start beyond the decode rows' (<see cref="Tiles"/>: none up to half a tile, the rows of a decode-sized GEMM, then
/// one per whole tile), so a step that spills a few rows past a tile edge is priced with the tile it starts (#1761: Qwen3.8-27B Q4_K_M on
/// Vulkan, 4 + 124 rows 78 ms, 4 + 128 rows 118 ms). Where steps cost the same per row on both sides of an edge the term fits to ~0.
/// Nothing here knows a model. Not thread-safe (the scheduler thread owns it).
/// </summary>
/// <remarks>Batching engine (<see cref="InferenceEngine"/>): moves to Sharplight Server with it (open-core split, #1946); the open sequential engine does not use it.</remarks>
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
    /// <summary>Ridge weight on the tile term per weighted step (pulls a tile price the steps seen cannot tell apart from the fixed price towards 0).</summary>
    private const double TileRidge = 1e-3;

    private readonly Dictionary<int, double> _decode = [];
    private double _w, _x, _y, _xx, _xy, _t, _tt, _xt, _ty;
    private int _promptSteps;
    private double _fixed, _perRow, _tile;

    /// <param name="tileRows">Rows of a prompt-sized GEMM's token tile (<see cref="EngineOptions.BatchTokensGranule"/>); below 2 the price has
    /// no tile term.</param>
    public PromptRowCost(int tileRows = 0)
    {
        TileRows = tileRows >= 2 ? tileRows : 0;
    }

    /// <summary>Rows of one token tile (0: no tile term).</summary>
    public int TileRows { get; }

    /// <summary>Fitted milliseconds per token tile the prompt rows start (0 without tiles).</summary>
    public double TileMs => _tile;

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
        if (Fitted && extra > OutlierFactor * ExtraMs(decodeRows, promptRows) + 1)
        {
            return;
        }

        double t = StartedTiles(decodeRows, promptRows);
        _w = Decay * _w + 1;
        _x = Decay * _x + promptRows;
        _y = Decay * _y + extra;
        _xx = Decay * _xx + (double)promptRows * promptRows;
        _xy = Decay * _xy + promptRows * extra;
        _t = Decay * _t + t;
        _tt = Decay * _tt + t * t;
        _xt = Decay * _xt + promptRows * t;
        _ty = Decay * _ty + t * extra;
        _promptSteps++;
        if (TileRows > 0 && FitWithTiles())
        {
            return;
        }

        _tile = 0;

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

        return baseMs + (promptRows > 0 ? ExtraMs(decodeRows, promptRows) : 0);
    }

    /// <summary>
    /// Token tiles a step of <paramref name="rows"/> rows runs its prompt-sized GEMMs on: none up to half a tile (those rows take the
    /// decode-sized GEMMs, e.g. Vulkan's K-quant <c>gemm_kq</c> up to 64 rows), else one per whole tile started (0 without tiles).
    /// </summary>
    public int Tiles(int rows) => TileRows == 0 || rows <= TileRows / 2 ? 0 : (int)(((long)rows + TileRows - 1) / TileRows);

    /// <summary>
    /// The most rows up to <paramref name="rows"/> that end on a tile edge (half a tile, or a whole number of tiles), or
    /// <paramref name="rows"/> itself when it is at most half a tile or there are no tiles.
    /// </summary>
    public int EdgeAtOrBelow(int rows)
    {
        if (TileRows == 0 || rows <= TileRows / 2)
        {
            return rows;
        }

        return rows < TileRows ? TileRows / 2 : rows / TileRows * TileRows;
    }

    /// <summary>The fewest rows from <paramref name="rows"/> on that end on a tile edge (<see cref="EdgeAtOrBelow"/>).</summary>
    public int EdgeAtOrAbove(int rows)
    {
        if (TileRows == 0 || rows <= TileRows / 2)
        {
            return rows;
        }

        return (int)Math.Min(int.MaxValue, ((long)rows + TileRows - 1) / TileRows * TileRows);
    }

    /// <summary>Token tiles the prompt rows start beyond the decode rows' own (<see cref="Tiles"/>).</summary>
    private int StartedTiles(int decodeRows, int promptRows) => promptRows <= 0 ? 0 : Tiles(decodeRows + promptRows) - Tiles(decodeRows);

    private double ExtraMs(int decodeRows, int promptRows) => _fixed + _perRow * promptRows + _tile * StartedTiles(decodeRows, promptRows);

    /// <summary>
    /// The three-term fit (<c>Fixed + PerRow · rows + Tile · tiles</c>, ridge on the tile term). False (the caller fits without tiles)
    /// when it is singular or its tile or row price comes out negative.
    /// </summary>
    private bool FitWithTiles()
    {
        double w = _w, x = _x, t = _t, y = _y, xx = _xx, xt = _xt, tt = _tt + TileRidge * _w, xy = _xy, ty = _ty;
        // [w x t; x xx xt; t xt tt] [f p c]' = [y xy ty]'
        double det = w * (xx * tt - xt * xt) - x * (x * tt - xt * t) + t * (x * xt - xx * t);
        if (_promptSteps < 2 || Math.Abs(det) < 1e-9 * Math.Max(1, w * xx * tt))
        {
            return false;
        }

        double f = (y * (xx * tt - xt * xt) - x * (xy * tt - xt * ty) + t * (xy * xt - xx * ty)) / det;
        double p = (w * (xy * tt - ty * xt) - y * (x * tt - xt * t) + t * (x * ty - xy * t)) / det;
        double c = (w * (xx * ty - xt * xy) - x * (x * ty - xy * t) + y * (x * xt - xx * t)) / det;
        if (c <= 0 || p < 0)
        {
            return false;
        }

        _fixed = Math.Max(f, 0);
        _perRow = p;
        _tile = c;
        return true;
    }

    /// <summary>
    /// The decode-only step price of <paramref name="decodeRows"/> rows: the lowest price measured for at least as many decode rows (a step
    /// with fewer rows costs no more), else the price of the nearest count below (null before any decode-only step).
    /// </summary>
    public double? DecodeOnlyMs(int decodeRows)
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
