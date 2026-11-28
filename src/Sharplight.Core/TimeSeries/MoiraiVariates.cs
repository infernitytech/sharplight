namespace Sharplight.TimeSeries;

/// <summary>
/// The host side of uni2ts' multivariate Moirai inputs (<c>MoiraiForecast._convert</c> / <c>Moirai2Forecast._convert</c> with <c>target_dim</c> &gt; 1,
/// <c>feat_dynamic_real</c> and <c>past_feat_dynamic_real</c>): every series of a <see cref="TimeSeriesForecastRequest"/> is one variate, in the order targets,
/// covariates with a known future (uni2ts' <c>feat_dynamic_real</c>), past-only covariates (<c>past_feat_dynamic_real</c>), each in request order. All variates
/// take the request's last <see cref="ContextPatches"/> · p steps (left-padded to whole patches as <see cref="MoiraiPatches.Pad"/>) and share the time ids,
/// which follow the patches where any target has an observation (uni2ts reduces the observation mask over the targets). Every variate has its own scaler
/// (uni2ts' <c>PackedStdScaler</c> groups by sample and variate) over its observed values outside the prediction rows: the targets' and past-only
/// covariates' context, the known-future covariates' context and future (their horizon rows are not prediction rows).
/// </summary>
internal sealed class MoiraiVariates
{
    /// <summary>The most variates (targets and covariates) of one request.</summary>
    public const int MaxVariates = 128;

    private MoiraiVariates(int patchSize, int targets, int known, int past, int contextPatches, int futurePatches)
    {
        PatchSize = patchSize;
        Targets = targets;
        Known = known;
        Past = past;
        ContextPatches = contextPatches;
        FuturePatches = futurePatches;
    }

    /// <summary>The patch size.</summary>
    public int PatchSize { get; }

    /// <summary>The target variates (0 ... <see cref="Targets"/> − 1).</summary>
    public int Targets { get; }

    /// <summary>The covariates with a known future (variates <see cref="Targets"/> ... <see cref="Targets"/> + <see cref="Known"/> − 1).</summary>
    public int Known { get; }

    /// <summary>The past-only covariates (the last variates).</summary>
    public int Past { get; }

    /// <summary>All variates.</summary>
    public int Count => Targets + Known + Past;

    /// <summary>The columns of <see cref="TimeSeriesGraphs.VariatesInput"/> for <see cref="Count"/> variates: the count rounded up to a multiple of 8.</summary>
    public int Columns => (Count + 7) / 8 * 8;

    /// <summary>The context patches of every variate.</summary>
    public int ContextPatches { get; }

    /// <summary>The horizon patches (⌈horizon / p⌉).</summary>
    public int FuturePatches { get; }

    /// <summary>Per variate the context values (0 where missing or padded), <see cref="ContextPatches"/> · p of them.</summary>
    public float[][] Values { get; private init; } = [];

    /// <summary>Per variate the observation flags of <see cref="Values"/>.</summary>
    public bool[][] Observed { get; private init; } = [];

    /// <summary>Per known-future covariate (index 0 ... <see cref="Known"/> − 1) its horizon values, <see cref="FuturePatches"/> · p (right-padded with 0).</summary>
    public float[][] Future { get; private init; } = [];

    /// <summary>The observation flags of <see cref="Future"/> (false where missing or padded).</summary>
    public bool[][] FutureObserved { get; private init; } = [];

    /// <summary>The time ids of the context patches (<see cref="MoiraiPatches.TimeIds"/> over the targets' joint observations).</summary>
    public int[] Times { get; private init; } = [];

    /// <summary>The time id of the first horizon patch.</summary>
    public int FirstFutureTime => Times[^1] + 1;

    /// <summary>
    /// Per variate the scaler's loc and scale over the observed context values (and, for known-future covariates, the observed horizon values); the
    /// targets' scale of a quantile-decoder pass also takes the fed-back forecasts (computed there).
    /// </summary>
    public (float Loc, float Scale)[] Scales { get; private init; } = [];

    /// <summary>Whether variate <paramref name="variate"/> has horizon rows (targets and known-future covariates).</summary>
    public bool HasFuture(int variate) => variate < Targets + Known;

    /// <summary>Packs a validated request (see <see cref="TimeSeriesHistory.Validate(TimeSeriesForecastRequest, int)"/>).</summary>
    /// <param name="request">The request.</param>
    /// <param name="contextLength">The most recent steps the model looks at.</param>
    /// <param name="horizon">The forecast steps.</param>
    /// <param name="patchSize">The patch size.</param>
    /// <exception cref="ArgumentException">The request has more than <see cref="MaxVariates"/> series.</exception>
    public static MoiraiVariates Create(TimeSeriesForecastRequest request, int contextLength, int horizon, int patchSize)
    {
        var known = request.Covariates.Where(c => !c.Future.IsEmpty).ToArray();
        var past = request.Covariates.Where(c => c.Future.IsEmpty).ToArray();
        int count = request.Targets.Count + known.Length + past.Length;
        if (count > MaxVariates)
        {
            throw new ArgumentException($"The request has {count} series (targets and covariates); Moirai packs at most {MaxVariates}.", nameof(request));
        }

        var histories = request.Targets.Concat(known.Select(c => c.History)).Concat(past.Select(c => c.History)).ToArray();
        int length = histories[0].Length;
        int start = Math.Max(0, length - contextLength);
        var values = new float[count][];
        var observed = new bool[count][];
        for (int v = 0; v < count; v++)
        {
            (values[v], observed[v]) = MoiraiPatches.Pad(histories[v].Span[start..], patchSize);
        }

        int futurePatches = (horizon + patchSize - 1) / patchSize;
        var future = new float[known.Length][];
        var futureObserved = new bool[known.Length][];
        for (int k = 0; k < known.Length; k++)
        {
            future[k] = new float[futurePatches * patchSize];
            futureObserved[k] = new bool[future[k].Length];
            var span = known[k].Future.Span;
            for (int t = 0; t < span.Length; t++)
            {
                if (!float.IsNaN(span[t]))
                {
                    future[k][t] = span[t];
                    futureObserved[k][t] = true;
                }
            }
        }

        var any = new bool[values[0].Length];
        for (int d = 0; d < request.Targets.Count; d++)
        {
            for (int i = 0; i < any.Length; i++)
            {
                any[i] |= observed[d][i];
            }
        }

        var scales = new (float, float)[count];
        for (int v = 0; v < count; v++)
        {
            int k = v - request.Targets.Count;
            scales[v] = k >= 0 && k < known.Length
                ? MoiraiPatches.Scale([.. values[v], .. future[k]], [.. observed[v], .. futureObserved[k]])
                : MoiraiPatches.Scale(values[v], observed[v]);
        }

        return new MoiraiVariates(patchSize, request.Targets.Count, known.Length, past.Length, values[0].Length / patchSize, futurePatches)
        {
            Values = values,
            Observed = observed,
            Future = future,
            FutureObserved = futureObserved,
            Times = MoiraiPatches.TimeIds(any, patchSize),
            Scales = scales,
        };
    }

    /// <summary>Sets row <paramref name="row"/> of a <see cref="TimeSeriesGraphs.VariatesInput"/> buffer to the one-hot id of <paramref name="variate"/>.</summary>
    public void OneHot(float[] buffer, int row, int variate) => buffer[(row * Columns) + variate] = 1f;
}
