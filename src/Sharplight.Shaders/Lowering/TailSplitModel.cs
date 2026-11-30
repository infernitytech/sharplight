using System.Collections.Concurrent;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Host-side replay of the tail split of <c>attn_prefill_native.cu</c> (<c>FN_TAIL</c>): the plan a block picks on the device (the
/// fluid estimate of <c>fn_tail_makespan</c> over its candidates) and what that plan is worth when the blocks of the grid are scheduled
/// exactly (in grid order, each on the SM that frees first). The lowering takes the split only where this gain covers what the model
/// leaves out: the tail kernel's code, the pieces' partials and merge, and the throughput of SMs that share the L2. Costs are in key
/// tiles. Keep it in step with the kernel (<c>fn_tail_candidate</c>, <c>fn_tail_pieces</c>); <c>bench/s141_tail_sim.py</c> is the same model.
/// </summary>
internal static class TailSplitModel
{
    /// <summary>Query rows of a grid row (<c>FN_BR</c> of the 8-warp form).</summary>
    private const int TileRows = 128;

    /// <summary>Fixed cost of a block (<c>FN_TAIL_C0</c>).</summary>
    private const float BlockCost = 1f;

    /// <summary>Extra cost of a piece of a split tile (<c>FN_TAIL_EX</c>).</summary>
    private const float PieceCost = 1f;

    /// <summary>The candidate plans (most pieces, fewest key tiles of a piece); the first splits nothing.</summary>
    private static readonly (int Pieces, int MinTiles)[] Candidates = [(1, 1), (2, 4), (2, 8), (3, 4), (3, 8), (4, 4), (4, 8), (4, 16)];

    /// <summary>Keys before the pass at which <see cref="Gain"/> evaluates the split.</summary>
    private static readonly int[] Depths = [2048, 6144, 14336];

    private static readonly ConcurrentDictionary<(int Slots, int Heads, int Tiles, int TileKeys), double> Gains = new();

    /// <summary>
    /// Share of the plain grid's makespan (0 = none, negative = slower) the split saves for passes of <paramref name="tiles"/> query tiles
    /// and <paramref name="heads"/> query heads on <paramref name="slots"/> SMs with key tiles of <paramref name="tileKeys"/> keys: the
    /// mean over the depths 2,048, 6,144 and 14,336 (the launch is chosen before n_past is known).
    /// </summary>
    public static double Gain(int slots, int heads, int tiles, int tileKeys) =>
        Gains.GetOrAdd((slots, heads, tiles, tileKeys), static s => Depths.Average(past => GainAt(s.Slots, s.Heads, s.Tiles, s.TileKeys, past)));

    /// <summary><see cref="Gain"/> for a pass after <paramref name="past"/> keys.</summary>
    public static double GainAt(int slots, int heads, int tiles, int tileKeys, int past)
    {
        var keyTiles = new int[tiles];
        for (int i = 0; i < tiles; i++)
        {
            keyTiles[i] = (past + (tiles - i) * TileRows + tileKeys - 1) / tileKeys;   // longest query tiles first
        }

        var plain = new int[tiles];
        Array.Fill(plain, 1);
        var best = plain;
        float span = FluidSpan(keyTiles, plain, heads, slots);
        foreach (var (pieces, minTiles) in Candidates.AsSpan(1))
        {
            var plan = Plan(keyTiles, heads, slots, pieces, minTiles);
            if (plan.Sum() - tiles > (tiles + 1) / 2)
            {
                continue;
            }

            float s = FluidSpan(keyTiles, plan, heads, slots);
            if (s < span)
            {
                span = s;
                best = plan;
            }
        }

        return best == plain ? 0 : 1 - ScheduledSpan(keyTiles, best, heads, slots) / ScheduledSpan(keyTiles, plain, heads, slots);
    }

    private static int[] Plan(int[] keyTiles, int heads, int slots, int maxPieces, int minTiles)
    {
        var plan = new int[keyTiles.Length];
        int left = keyTiles.Sum();
        for (int i = 0; i < plan.Length; i++)
        {
            float remaining = left * heads / (float)slots;
            int k = 1;
            if (keyTiles[i] > remaining)
            {
                k = Math.Min(maxPieces, (int)MathF.Ceiling(keyTiles[i] / MathF.Max(remaining, 1f)));
                k = Math.Min(k, Math.Max(1, keyTiles[i] / minTiles));
            }

            plan[i] = k;
            left -= keyTiles[i];
        }

        return plan;
    }

    private static float Cost(int keyTiles, int pieces) => keyTiles / (float)pieces + BlockCost + (pieces > 1 ? PieceCost : 0f);

    private static float FluidSpan(int[] keyTiles, int[] plan, int heads, int slots)
    {
        float work = 0f, span = 0f;
        int blocks = 0;
        for (int i = 0; i < plan.Length; i++)
        {
            float w = Cost(keyTiles[i], plan[i]);
            int m = heads * plan[i];
            float last = work + (m - 1) * w;
            float start = blocks + m - 1 < slots ? 0f : MathF.Max(0f, (last - slots * w * 0.5f) / slots);
            span = MathF.Max(span, start + w);
            work += m * w;
            blocks += m;
        }

        return span;
    }

    private static double ScheduledSpan(int[] keyTiles, int[] plan, int heads, int slots)
    {
        var free = new PriorityQueue<double, double>(Enumerable.Repeat((0.0, 0.0), slots));
        double span = 0;
        for (int i = 0; i < plan.Length; i++)
        {
            double w = Cost(keyTiles[i], plan[i]);
            for (int j = 0; j < heads * plan[i]; j++)
            {
                double end = free.Peek() + w;
                free.DequeueEnqueue(end, end);
                span = Math.Max(span, end);
            }
        }

        return span;
    }
}
