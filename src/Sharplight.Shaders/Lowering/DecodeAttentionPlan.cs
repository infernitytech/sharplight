namespace Sharplight.Shaders.Lowering;

/// <summary>Configuration of split-K flash decoding for one attention node (see <c>decode</c> in attention.slang).</summary>
internal sealed class DecodeAttentionPlan
{
    /// <summary>Kernel macros of <c>decode</c> and <c>decode_combine</c>.</summary>
    public required Dictionary<string, string> Macros { get; init; }

    /// <summary>Workgroups per (query row, key range): KV heads x query-head groups per KV head.</summary>
    public required long Groups { get; init; }

    /// <summary>Query rows up to which the kernel is used.</summary>
    public required long MaxRows { get; init; }

    /// <summary>Workgroups the split count aims for (<c>DEC_TARGET_WG</c>).</summary>
    public required long TargetWorkgroups { get; init; }

    /// <summary>
    /// One wave of resident workgroups the split count aims for instead of <see cref="TargetWorkgroups"/> while a launch's rows x
    /// <see cref="Groups"/> fit in it (<c>DEC_WAVE_WG</c>, Metal's single decode form), or 0 for none.
    /// </summary>
    public long WaveWorkgroups { get; init; }

    /// <summary>
    /// True when the launches aim at <see cref="WaveWorkgroups"/> at every row count (<c>DEC_WAVE_ALL</c>): one key range per row once
    /// rows x <see cref="Groups"/> exceed the wave. Set where several workgroups share a KV head (see <c>GraphLowerer.SharedKvWaveGroups</c>).
    /// </summary>
    public bool WaveAtEveryRow { get; init; }

    /// <summary>
    /// Workgroups the split count of a single-row launch (one row after the <see cref="InvariantRows"/> mapping) aims for instead of
    /// <see cref="WaveWorkgroups"/> (<c>DEC_ROW_WG</c>, Metal's single decode form at head size 64, #2541), or 0 for none. The kernel
    /// takes fewer ranges than this for long contexts (<c>DEC_ROW_LONG_WG</c>), as it does for short ones: the grid stays this count's.
    /// </summary>
    public long RowWorkgroups { get; init; }

    /// <summary>Upper bound of the split count (<c>DEC_MAX_SPLITS</c>).</summary>
    public required long MaxSplitCount { get; init; }

    /// <summary>
    /// Entry point of attention.slang that runs the decode rows: <c>decode</c> (or its hand-written CUDA form), or <c>fa_mqa</c> with
    /// separate key and value tiles (<c>FM_SEPV</c>, the tensor-core form for head sizes 256 and 512 where the CUDA kernel does not serve).
    /// </summary>
    public string Kernel { get; init; } = "decode";

    /// <summary>Bindings for which the decode kernel (and its combine) run.</summary>
    public required Func<Bindings, bool> When { get; init; }

    /// <summary>
    /// Launches of up to this many query rows split each row's keys as a single-row launch does (<c>DEC_INVARIANT_ROWS</c>),
    /// so every row's result is the same as in a launch of its own.
    /// </summary>
    public long InvariantRows { get; init; }

    /// <summary>
    /// True when no row ever has more keys than one range takes (a sliding window of at most <c>DEC_MIN_KEYS</c> keys): every row
    /// then runs one key range whatever the split count, so the launch needs no further ranges and no combine.
    /// </summary>
    public bool SingleRange { get; init; }

    /// <summary>
    /// Workgroups per key range (rows x <see cref="Groups"/>, rows after the <see cref="InvariantRows"/> mapping) from which a launch
    /// runs one key range per row (<c>DEC_ONE_RANGE_WG</c>), or 0 for none.
    /// </summary>
    public long OneRangeWorkgroups { get; init; }

    /// <summary>
    /// The form for launches of few rows, or null: the same kernel with fewer query heads per workgroup (<c>HPW</c>), where a GQA group's
    /// heads share one workgroup only in the larger launches (see <c>GraphLowerer.FewRowDecodeHeads</c>). Its <see cref="When"/> includes
    /// this plan's, and its variant goes before this plan's in the launch.
    /// </summary>
    public DecodeAttentionPlan? FewRows { get; init; }

    /// <summary>
    /// True for batch-invariant serving (<see cref="Runtime.CompileOptions.BatchInvariant"/>, #1453): the kernel takes the rows of every
    /// step's runs shorter than <c>MIX_RUN</c> rows next to flash attention for the longer ones (the mixed form at every step), and splits
    /// every row's keys as a single-row launch does (<see cref="InvariantRows"/> = <see cref="MaxRows"/>, the step's rows), so a row's result
    /// depends on its own keys only.
    /// </summary>
    public bool PerRun { get; init; }

    /// <summary>
    /// Key ranges per row for a launch of <paramref name="rows"/> query rows; mirrors <c>decode_max_splits</c> (the target of
    /// <see cref="RowWorkgroups"/> for a single row, of <see cref="WaveWorkgroups"/> while the rows fit in it, or always with <see cref="WaveAtEveryRow"/>; one range
    /// beyond <see cref="MaxRows"/>, <c>DEC_SPLIT_ROWS</c>; the single-row count up to <see cref="InvariantRows"/>), and one for a
    /// <see cref="SingleRange"/> plan and from <see cref="OneRangeWorkgroups"/>.
    /// </summary>
    public long MaxSplits(long rows)
    {
        long splitRows = rows <= InvariantRows ? 1 : rows;
        return rows > MaxRows || SingleRange || (OneRangeWorkgroups > 0 && splitRows * Groups >= OneRangeWorkgroups) ? 1
            : Math.Clamp(Target(splitRows) / Math.Max(1, splitRows * Groups), 1, MaxSplitCount);
    }

    /// <summary>
    /// Key ranges per row of the decode half of a mixed step of <paramref name="rows"/> query rows in <paramref name="runs"/> runs whose
    /// partials may fill <paramref name="parts"/> rows (split count x rows; <c>DEC_MIX_PARTS</c>, #1762): the count of a launch of
    /// <paramref name="runs"/> rows, at most <paramref name="parts"/> / <paramref name="rows"/>, and one where that is under two or
    /// where <paramref name="runs"/> x <see cref="Groups"/> reach <paramref name="oneRangeWorkgroups"/> (if above 0,
    /// <c>DEC_MIX_ONE_RANGE_WG</c>, #1909); mirrors <c>decode_mix_splits</c>.
    /// </summary>
    public long MixedSplits(long rows, long runs, long parts, long oneRangeWorkgroups)
    {
        long cap = parts / Math.Max(rows, 1);
        return cap < 2 || (oneRangeWorkgroups > 0 && runs * Groups >= oneRangeWorkgroups) ? 1 : Math.Min(MaxSplits(runs), cap);
    }

    /// <summary>Workgroups the split count of a launch of <paramref name="splitRows"/> rows aims for; mirrors <c>decode_target_wg</c>.</summary>
    private long Target(long splitRows)
        => splitRows == 1 && RowWorkgroups > 0 ? RowWorkgroups
            : WaveWorkgroups > 0 && (WaveAtEveryRow || splitRows * Groups <= WaveWorkgroups) ? WaveWorkgroups : TargetWorkgroups;

    /// <summary>
    /// True when a launch of <paramref name="rows"/> query rows may split a row's keys and so needs the combine (one range per row
    /// writes the output directly).
    /// </summary>
    public bool Combines(long rows) => MaxSplits(rows) > 1;
}
