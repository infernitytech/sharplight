namespace Sharplight.Graph;

/// <summary>
/// The selection settings of an <see cref="StandardOps.IndexerTopK"/> node, read from its attributes (shared by the schema and the backends).
/// </summary>
/// <param name="Budget">Selected key positions per row (attribute <c>k</c>), a multiple of <paramref name="Group"/>.</param>
/// <param name="Group">Positions per candidate group (attribute <c>group</c>, default 1).</param>
/// <param name="Pooled">Groups are scored through their gated pooled key (attribute <c>group_score</c> = "pooled") instead of their best position.</param>
/// <param name="Local">The latest groups that are always picked (attribute <c>local</c>, default 0).</param>
/// <param name="Tail">The visible positions of the row's incomplete group follow the selection (attribute <c>tail</c>, pooled or mean groups only).</param>
/// <param name="PerHead">Every query head selects for itself without head weights (attribute <c>per_head</c>).</param>
/// <param name="Mean">Groups are scored through the mean of their keys (attribute <c>group_score</c> = "mean"), optionally RMS-normed and rotated.</param>
/// <param name="PoolNormEps">Epsilon of the RMS norm of a pooled or mean key (attribute <c>pool_norm_eps</c>; 0 = no norm, otherwise a norm weight input).</param>
/// <param name="PoolRopeDims">Channels of a pooled or mean key rotated at its group's first position (attribute <c>pool_rope_dims</c>, 0 = none).</param>
/// <param name="PoolRopeBase">Rotary base of the pooled keys (attribute <c>pool_rope_base</c>).</param>
/// <param name="CandidateGroup">Positions per candidate group of the candidates input (attribute <c>candidate_group</c>); 0 without one.</param>
/// <param name="PoolRopeGptj">The rotated channels pair up as interleaved (gptj) pairs instead of neox halves (attribute <c>pool_rope_style</c>).</param>
/// <param name="PoolRopeLast">The rotated channels are the last R of the key instead of the first (attribute <c>pool_rope_last</c>).</param>
/// <param name="OwnGroup">The row's own group is never a candidate: the tail lists all its visible positions (attribute <c>own_group</c>).</param>
/// <param name="Sink">The leading positions [0, sink) that are always picked (attribute <c>sink</c>, plain selections only, default 0).</param>
/// <param name="Nvfp4">
/// The key cache rows hold [NVFP4-rounded key | raw key] (attribute <c>nvfp4</c>): positions are scored with the rounded half, mean groups average
/// the raw half and round the mean to NVFP4 (Kolibri 1.1).
/// </param>
/// <param name="PoolRopeSections">
/// M-RoPE sections of the pooled or mean keys' rotation (attribute <c>pool_rope_sections</c>, 4 values; null = plain rope at the group's first
/// position): a key rotates at the positions [time, row, column, extra] of its group's first cache row, read from the position cache input
/// (f32 [ctx, 1, 4], written next to the key cache), each rotated pair taking its axis by the <c>Rope</c> op's section rules.
/// </param>
/// <param name="PoolRopeInterleaved">The sections cycle pair by pair (attribute <c>pool_rope_interleaved</c>, IMROPE).</param>
internal sealed record IndexerSelection(int Budget, int Group, bool Pooled, int Local, bool Tail, bool PerHead, bool Mean = false, float PoolNormEps = 0f,
    int PoolRopeDims = 0, float PoolRopeBase = 10000f, int CandidateGroup = 0, bool PoolRopeGptj = false, bool PoolRopeLast = false, bool OwnGroup = false,
    int Sink = 0, bool Nvfp4 = false, int[]? PoolRopeSections = null, bool PoolRopeInterleaved = false)
{
    /// <summary>Position axes of the position cache rows (M-RoPE: time, row, column, extra).</summary>
    public const int PositionAxes = 4;

    /// <summary>Whether the pooled or mean keys rotate at their first cache row's stored M-RoPE positions (a position cache input).</summary>
    public bool PoolRopePositions => PoolRopeSections is not null;

    /// <summary>Values per key cache row for keys of <paramref name="dims"/> channels: [key | gate] (pooled) or [rounded | raw] (NVFP4) hold two halves.</summary>
    public int RowValues(int dims) => Pooled || Nvfp4 ? 2 * dims : dims;

    /// <summary>Whether some positions are always picked by a plain selection (<see cref="Sink"/> or <see cref="Local"/> with groups of one position).</summary>
    public bool Forced => Group == 1 && (Sink > 0 || Local > 0);

    /// <summary>Output entries per selection row: the budget plus the tail's G − 1 entries (G with <see cref="OwnGroup"/>).</summary>
    public int Width => Budget + (Tail ? (OwnGroup ? Group : Group - 1) : 0);

    /// <summary>Only complete groups are candidates (pooled and mean groups).</summary>
    public bool CompleteGroups => Pooled || Mean;

    /// <summary>Inputs after the head weights: the position gate (pooled), then the pool norm weight (pooled or mean with a norm).</summary>
    public int PoolInputs => (Pooled ? 1 : 0) + (CompleteGroups && PoolNormEps > 0f ? 1 : 0);

    /// <summary>Whether an input follows the head weights: the position gate (pooled) or the pool norm weight (mean with a norm).</summary>
    public bool HasPoolInput => PoolInputs > 0;

    /// <summary>Index of the position gate input (pooled groups).</summary>
    public int PoolGateInput => 2 + (PerHead ? 0 : 1);

    /// <summary>Index of the pool norm weight input (<see cref="PoolNormEps"/> &gt; 0).</summary>
    public int PoolNormInput => PoolGateInput + (Pooled ? 1 : 0);

    /// <summary>Index of the candidates input (after q, key cache, [head weights], [position gate], [pool norm]).</summary>
    public int CandidateInput => 2 + (PerHead ? 0 : 1) + PoolInputs;

    /// <summary>Index of the position cache input (<see cref="PoolRopePositions"/>; after q, key cache, [head weights], [position gate], [pool norm]).</summary>
    public int PositionInput => CandidateInput + (CandidateGroup > 0 ? 1 : 0);

    /// <summary>
    /// Index of the first input after the fixed ones (q, key cache, [head weights], [position gate or pool norm], [candidates], [position cache]):
    /// the multi-sequence tables.
    /// </summary>
    public int TableInput => PositionInput + (PoolRopePositions ? 1 : 0);

    /// <summary>
    /// The position axis of rotated pair <paramref name="pair"/> with <see cref="PoolRopeSections"/> (llama.cpp's M-RoPE sector rules, as the
    /// <c>Rope</c> op); 0 without sections.
    /// </summary>
    public int PoolRopeAxisOf(int pair)
    {
        if (PoolRopeSections is not { Length: PositionAxes } s || (s[0] <= 0 && s[1] <= 0 && s[2] <= 0))
        {
            return 0;
        }

        int sector = pair % (s[0] + s[1] + s[2] + s[3]);
        if (PoolRopeInterleaved)
        {
            if (sector % 3 == 1 && sector < 3 * s[1])
            {
                return 1;
            }

            if (sector % 3 == 2 && sector < 3 * s[2])
            {
                return 2;
            }

            return sector % 3 == 0 && sector < 3 * s[0] ? 0 : 3;
        }

        if (sector < s[0])
        {
            return 0;
        }

        if (sector < s[0] + s[1])
        {
            return 1;
        }

        return sector < s[0] + s[1] + s[2] ? 2 : 3;
    }

    /// <summary>Reads and validates the attributes of an IndexerTopK node.</summary>
    /// <exception cref="ArgumentException">The attributes are inconsistent.</exception>
    public static IndexerSelection From(Attributes a)
    {
        long budget = a.Get("k", 0L);
        long group = a.Get("group", 1L);
        string score = a.Get("group_score", "max");
        var selection = new IndexerSelection((int)budget, (int)group, score == "pooled", (int)a.Get("local", 0L), a.Get("tail", false), a.Get("per_head", false),
            score == "mean", a.Get("pool_norm_eps", 0f), (int)a.Get("pool_rope_dims", 0L), a.Get("pool_rope_base", 10000f),
            (int)a.Get("candidate_group", 0L), a.Get("pool_rope_style", "neox") == "gptj", a.Get("pool_rope_last", false), a.Get("own_group", false),
            (int)a.Get("sink", 0L), a.Get("nvfp4", false), a.Get<int[]?>("pool_rope_sections", null), a.Get("pool_rope_interleaved", false));
        if (budget < 1 || group < 1 || budget % group != 0)
        {
            throw new ArgumentException($"IndexerTopK needs k >= 1 as a multiple of group (k {budget}, group {group}).");
        }

        if (score is not ("max" or "pooled" or "mean") || selection.Local < 0 || (selection.Tail && !selection.CompleteGroups))
        {
            throw new ArgumentException($"IndexerTopK: group_score '{score}' (max, pooled, mean), local {selection.Local}, tail only with pooled or mean groups.");
        }

        if (selection.PoolRopeDims < 0 || selection.PoolRopeDims % 2 != 0 || a.Get("pool_rope_style", "neox") is not ("neox" or "gptj"))
        {
            throw new ArgumentException($"IndexerTopK: pool_rope_dims {selection.PoolRopeDims} must be even, pool_rope_style neox or gptj.");
        }

        if (selection.OwnGroup && (!selection.Tail || selection.Local > 0))
        {
            throw new ArgumentException("IndexerTopK: own_group needs tail and no local groups.");
        }

        if (selection.CandidateGroup < 0 || (selection.CandidateGroup > 0 && (group != 1 || selection.PerHead)))
        {
            throw new ArgumentException("IndexerTopK: candidate_group needs a plain selection (group 1, head weights).");
        }

        if (selection.Sink < 0 || (selection.Sink > 0 && group != 1))
        {
            throw new ArgumentException($"IndexerTopK: sink {selection.Sink} needs a plain selection (group 1).");
        }

        if (selection.Nvfp4 && selection.Pooled)
        {
            throw new ArgumentException("IndexerTopK: nvfp4 key rows cannot be pooled groups.");
        }

        if (selection.PoolRopeSections is { } sections && (sections.Length != PositionAxes || sections.Any(x => x < 0) || sections.Sum() <= 0
            || !selection.CompleteGroups || selection.PoolRopeDims == 0))
        {
            throw new ArgumentException("IndexerTopK: pool_rope_sections needs 4 sections (not negative, not all 0), pooled or mean groups and pool_rope_dims.");
        }

        return selection;
    }
}
