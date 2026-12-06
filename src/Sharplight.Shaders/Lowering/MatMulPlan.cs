using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Shapes, macros and kernel-choice rules of one weight matmul (<c>y = x · Wᵀ</c>), shared by the launches
/// <see cref="GraphLowerer"/> emits for it (matvec, GEMM, f16 activation conversion, split-K).
/// </summary>
internal sealed class MatMulPlan
{
    /// <summary>The MatMul node being lowered.</summary>
    public required Node Node { get; init; }

    /// <summary>Activations, already in a layout the kernels can read (see <c>TryRows</c>).</summary>
    public required TensorRef X { get; init; }

    /// <summary>The weight matrix [N, K].</summary>
    public required TensorRef W { get; init; }

    /// <summary>The result tensor.</summary>
    public required TensorRef Y { get; init; }

    /// <summary>Output features (rows of W).</summary>
    public required long N { get; init; }

    /// <summary>Reduction length (columns of W).</summary>
    public required long K { get; init; }

    /// <summary>Row stride of <see cref="X"/> in elements.</summary>
    public required long XStride { get; init; }

    /// <summary>Rows of the activation matrix per leading index of <see cref="X"/> (middle dimensions collapsed).</summary>
    public required long RowsPerLead { get; init; }

    /// <summary>Kernel macros shared by every variant.</summary>
    public required Dictionary<string, string> Macros { get; init; }

    /// <summary>True when tensor-core GEMMs are usable for this matmul.</summary>
    public required bool Coop { get; init; }

    /// <summary>
    /// True when the tensor-core GEMM serves f32 weights and activations in the split-f16 form (GEMM_SPLIT: row-scaled hi and lo
    /// f16 parts, three products, f32 accuracy); such matmuls read x in the split form of <c>split_rows</c> (no shared f16
    /// copy, no skinny GEMM) and the weight row scales <see cref="WeightScales"/>. With f16 / bf16 weights
    /// (<see cref="SplitActivationsOnly"/>) the weights stay whole.
    /// </summary>
    public bool SplitHalf => WeightScales is not null || SplitActivationsOnly;

    /// <summary>True when the split-f16 GEMM runs on 8x8 fragments (<c>GEMM_FRAG8</c>: Apple GPUs, at most 64-token tiles; #263).</summary>
    public bool Frag8 => SplitHalf && Macros.ContainsKey("GEMM_FRAG8");

    /// <summary>
    /// True when the split-f16 GEMM keeps 128-token tiles above <c>GraphLowerer.SplitHalfTile64MaxRows</c> rows (#1747): its three-product
    /// form reads x as the block-split rows its producer wrote (<c>X_BLOCKS</c>), which ran slower on 64-token tiles (ViT-B/16 [3072 → 768]
    /// at 1,576 rows 223 → 247 µs, RTX 4090 Vulkan). See <c>GraphLowerer.Gemm2TileRowsFor</c>.
    /// </summary>
    public bool WideSplitTiles { get; init; }

    /// <summary>
    /// True when the split-f16 GEMM runs on Metal 4 tensor operations (<c>gemm_sg</c> with <c>GEMM_TM</c> 2 and <c>GEMM_SPLIT</c>: f32
    /// weights under strict precision on Apple GPU family 10, #1318; f16 / bf16 weights with <see cref="SplitActivationsOnly"/>, #999)
    /// instead of <c>gemm_cm2</c>.
    /// </summary>
    public bool TensorOpsSplit => SplitHalf && Macros.ContainsKey("GEMM_TM");

    /// <summary>
    /// True when the split-f16 GEMM reads <see cref="W"/> itself, plain f16 / bf16 rows (SPLIT_W16: two products per multiply-add,
    /// <see cref="Runtime.MatrixPrecision.Full"/>), instead of <see cref="WeightParts"/>.
    /// </summary>
    public bool SplitActivationsOnly { get; init; }

    /// <summary>The split-f16 hi / lo parts of the row-scaled <see cref="W"/> (f16 [N, 2K]: per row K hi, then K lo), else null.</summary>
    public TensorRef? WeightParts { get; init; }

    /// <summary>The per-row power-of-two scales of <see cref="W"/> for the split-f16 GEMM (f32 [N]), else null.</summary>
    public TensorRef? WeightScales { get; init; }

    /// <summary>
    /// True when the 8x8 subgroup-matrix GEMM (<c>gemm_sg</c>, <see cref="Runtime.DeviceFeatures.MatrixF16Small"/>) serves the rows
    /// beyond the matvecs instead of the SIMT GEMM (no K split).
    /// </summary>
    public bool SmallMatrix { get; init; }

    /// <summary>True when the workgroup-matrix GEMM replaces gemm_cm2 for prefill.</summary>
    public required bool WorkgroupMatrix { get; init; }

    /// <summary>True when the launches only serve rows beyond the matvecs': no matvec kernels are built (a decoded codebook panel, #519).</summary>
    public bool GemmOnly { get; init; }

    /// <summary>
    /// True when gemm_cm2 serves every row count from one row with one K split for all row counts (batch-invariant serving, #1471,
    /// <c>GraphLowerer.BatchInvariantMatMul</c>); implies <see cref="GemmOnly"/>.
    /// </summary>
    public bool BatchInvariant { get; init; }

    /// <summary>
    /// With <see cref="BatchInvariant"/>: the first row count whose batches sum the fixed split's K slices inside one gemm_cm2 workgroup
    /// (<c>GEMM_SLICES</c>, #1484; same arithmetic as the split-K launch and its reduction, without the partials' scratch); 0 when every
    /// row count takes the split-K launch.
    /// </summary>
    public long SliceMinRows { get; init; }

    /// <summary>
    /// First row count whose in-workgroup K slices (<see cref="SliceMinRows"/>) run on 48-row token tiles; the batches below take 32-row
    /// tiles (more workgroups). A forced tile (<c>SHARPLIGHT_BATCH_INVARIANT_SLICE_TILE</c>) is <see cref="SliceTileRowsFor"/>'s only one.
    /// </summary>
    public long SliceWideMinRows { get; init; }

    /// <summary>Forced token tile of the in-workgroup K slices, else 0 (<see cref="SliceWideMinRows"/>).</summary>
    public int SliceForcedTileRows { get; init; }

    /// <summary>Token tile of the in-workgroup K slices of a batch of <paramref name="rows"/>.</summary>
    public int SliceTileRowsFor(long rows) => SliceForcedTileRows > 0 ? SliceForcedTileRows : rows >= SliceWideMinRows ? 48 : 32;

    /// <summary>True when a batch of <paramref name="rows"/> sums its K slices in one workgroup (<see cref="SliceMinRows"/>).</summary>
    public bool InWorkgroupSlices(long rows) => SliceMinRows > 0 && rows >= SliceMinRows;

    /// <summary>Fewest rows the GEMM launches serve: 1 with <see cref="BatchInvariant"/>, else above the matvecs' 8.</summary>
    public long GemmMinRows => BatchInvariant ? 1 : 9;

    /// <summary>Split-K factor for a given number of activation rows.</summary>
    public required Func<long, int> SplitRows { get; init; }

    /// <summary>Activation rows for these bindings.</summary>
    public long RowCount(Bindings bindings) => GraphLowerer.Rows(bindings, X) * RowsPerLead;

    /// <summary>Split-K factor for these bindings.</summary>
    public int Split(Bindings bindings) => SplitRows(RowCount(bindings));
}
