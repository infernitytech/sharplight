using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Sibling projections that share their activations (e.g. q / k / v): weight matmuls of one format and K, lowered each on its own
/// and, at the row counts where every one of them runs a fused split-K GEMM, also as one multi-output GEMM
/// (<see cref="GraphLowerer"/>, splitk.slang MULTI) that replaces their split launches.
/// </summary>
internal sealed class MultiGemmGroup
{
    /// <summary>The matmul nodes in the order of the concatenated weight rows (every width but the last a multiple of the column tile).</summary>
    public required List<Node> Members { get; init; }

    /// <summary>
    /// The split launches of the members, captured while they are lowered, per kernel family (true: the fp8 GEMM, false: gemm_cm2;
    /// an fp8 matmul splits K on gemm_cm2 below the fp8 GEMM's rows and on the fp8 GEMM above).
    /// </summary>
    public Dictionary<(Node Member, bool Fp8), MultiGemmPart> Parts { get; } = [];

    /// <summary>
    /// Arena allocations of the members' decoded codebook panels (#635): codebook products decode their weight into an f16 panel for
    /// prompt-sized batches, which the multi-output GEMM reads as the members' weights; freed once it is emitted.
    /// </summary>
    public List<object> Panels { get; } = [];

    /// <summary>Members lowered so far; the multi-output GEMM is emitted after the last.</summary>
    public int Lowered { get; set; }

    /// <summary>False once a member's split launches turned out not to fit the multi-output GEMM.</summary>
    public bool Usable { get; set; } = true;

    /// <summary>The bindings each family's multi-output GEMM serves (absent until it is emitted); the members' split launches skip them.</summary>
    public Dictionary<bool, Func<Bindings, bool>> Serves { get; } = [];

    /// <summary>
    /// Launches that read a member's product and must follow the multi-output GEMM that writes it (the bias add of a member whose
    /// epilogue runs as its own launch), emitted right after it; see <see cref="GraphLowerer"/>'s epilogue lowering.
    /// </summary>
    public List<Action> AfterEmit { get; } = [];

    /// <summary>The kernel families whose multi-output GEMM adds the members' bias rows in its store (no bias launch after it).</summary>
    public HashSet<bool> StoresBias { get; } = [];

    /// <summary>The members' launches on the hand-written f16 GEMM's prompt-sized tiles, captured while they are lowered.</summary>
    public Dictionary<Node, MultiGemmTallPart> TallParts { get; } = [];

    /// <summary>
    /// The bindings the multi-output form of the hand-written f16 GEMM's prompt-sized tiles serves (null until it is emitted, or when
    /// it is not); the members' own launches skip them.
    /// </summary>
    public Func<Bindings, bool>? TallServes { get; set; }

    /// <summary>The members' single-row split-K matvec launches, captured while they are lowered.</summary>
    public Dictionary<Node, MultiMatvecPart> MatvecParts { get; } = [];

    /// <summary>False once a member's matvec launch turned out not to fit the multi-output matvec.</summary>
    public bool MatvecUsable { get; set; } = true;

    /// <summary>
    /// The bindings the multi-output matvec serves (null until it is emitted, or when it is not); the members' matvec launches skip them.
    /// </summary>
    public Func<Bindings, bool>? MatvecServes { get; set; }

    /// <summary>
    /// The members' fused-bias single-row matvec launches (q / k / v with a bias row, <c>LowerMatMulBias</c>), captured while they are
    /// lowered; the multi-output matvec's MULTI_BIAS form replaces them.
    /// </summary>
    public Dictionary<Node, MultiMatvecPart> BiasMatvecParts { get; } = [];

    /// <summary>False once a member's fused-bias matvec launch turned out not to fit the multi-output matvec.</summary>
    public bool BiasMatvecUsable { get; set; } = true;

    /// <summary>
    /// The bindings the multi-output matvec's MULTI_BIAS form serves (null until it is emitted, or when it is not); the members'
    /// fused-bias launches skip them.
    /// </summary>
    public Func<Bindings, bool>? BiasMatvecServes { get; set; }

    /// <summary>The members' single-row int-dot matvec launches (mmvq), captured while they are lowered (#470).</summary>
    public Dictionary<Node, IntDotMultiPart> IntDotParts { get; } = [];

    /// <summary>False once a member's int-dot matvec launch turned out not to fit the multi-output int-dot matvec.</summary>
    public bool IntDotUsable { get; set; } = true;

    /// <summary>
    /// The bindings the multi-output int-dot matvec (<c>mmvq_multi</c>) serves (null until it is emitted, or when it is not); the
    /// members' int-dot launches skip them.
    /// </summary>
    public Func<Bindings, bool>? IntDotServes { get; set; }

    /// <summary>The members' launches on the hand-written int8 MMA GEMM (<c>gemm_mmq_native.cu</c>), captured while they are lowered.</summary>
    public Dictionary<Node, MultiGemmTallPart> MmqParts { get; } = [];

    /// <summary>The members' gemm_cm2 launches as the unsplit multi-output GEMM needs them, captured while they are lowered.</summary>
    public Dictionary<Node, MultiGemmPart> DenseParts { get; } = [];

    /// <summary>False once a member's launches turned out not to fit the unsplit multi-output GEMM.</summary>
    public bool DenseUsable { get; set; } = true;

    /// <summary>
    /// The bindings the unsplit multi-output gemm_cm2 serves, its store adding the bias rows (null until it is emitted, or when it is
    /// not); the members' own launches skip them.
    /// </summary>
    public Func<Bindings, bool>? DenseServes { get; set; }

    /// <summary>
    /// The bindings the int8 MMA GEMM's multi-output form serves (null until it is emitted, or when it is not); the members' int8 MMA
    /// launches skip them.
    /// </summary>
    public Func<Bindings, bool>? MmqServes { get; set; }

    /// <summary>The members' launches on the FP4 GEMM (NVFP4 weights, FP4 activation rows), captured while they are lowered.</summary>
    public Dictionary<Node, MultiGemmTallPart> Fp4Parts { get; } = [];

    /// <summary>The bindings the FP4 GEMM's multi-output form serves (null until it is emitted); the members' FP4 launches skip them.</summary>
    public Func<Bindings, bool>? Fp4Serves { get; set; }
}
