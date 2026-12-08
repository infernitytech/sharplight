using System.Runtime.InteropServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// Apple's Accelerate framework as the f32 GEMM of <see cref="MatMulOp"/> on Apple silicon Macs with SME (M4 and later, #1764).
/// Accelerate's <c>cblas_sgemm</c> runs on the SME / matrix units and reaches ~1.4-1.6 TF/s from one thread on the M6 at ViT
/// shapes, about 2.3x the NEON micro-kernel on all twelve cores. It ships with every macOS (a system framework, no package) and
/// is called through <see cref="LibraryImportAttribute"/>, so NativeAOT builds take it too.
/// <para>
/// On by default where <c>hw.optional.arm.FEAT_SME</c> is 1 (measured there). <c>SHARPLIGHT_CPU_ACCELERATE=0</c> turns it off,
/// <c>=1</c> turns it on for any macOS (M1-M3 run it on their AMX units; unmeasured). Results were bit-identical to the NEON
/// GEMM on the M6 (both sum each output as one in-order chain of fused multiply-adds over K;
/// <c>AppleBlasTests.Gemm_is_bit_identical_to_the_neon_gemm</c>), and a row's result did not depend on the row count of the
/// product (<c>AppleBlasTests.Rows_do_not_depend_on_the_row_count</c>).
/// </para>
/// </summary>
internal static unsafe partial class AppleBlas
{
    private const string Library = "/System/Library/Frameworks/Accelerate.framework/Accelerate";
    private const int RowMajor = 101;
    private const int NoTrans = 111;
    private const int Trans = 112;

    /// <summary>
    /// Whether f32 GEMMs call Accelerate: <see cref="MatMulOp"/> (f32 weights from <see cref="MatMulOp.AccelerateF32MinRows"/> rows),
    /// <see cref="BatchMatMulOp"/>, <see cref="ConvOp"/> and <see cref="Conv1dOp"/> (#1796) (see the class remarks).
    /// </summary>
    public static readonly bool Enabled = Detect(FeatureToggles.ReadBool("SHARPLIGHT_CPU_ACCELERATE"));

    /// <summary>
    /// Number of concurrent <c>cblas_sgemm</c> calls one product is split into by columns (<c>SHARPLIGHT_CPU_ACCELERATE_SPLIT=n</c>,
    /// default 2): each call runs on one thread. Two calls were the fastest or tied at every measured size on the M6 (8-1,576 rows,
    /// f32 / f16 / bf16; benchmarks/1764.md §1764.4), 4-12 slower again.
    /// </summary>
    public static readonly int Splits = FeatureToggles.ReadInt("SHARPLIGHT_CPU_ACCELERATE_SPLIT") is { } s && s > 0 ? s : 2;

    /// <summary>Tests: calls of <see cref="Gemm"/> so far (which products took Accelerate).</summary>
    internal static long Calls;

    /// <summary>
    /// Whether a <c>cblas_sgemm</c> call of this size sums each output as one in-order chain of fused multiply-adds over K, i.e. equals the
    /// NEON tiles bit for bit. Observed on the M6 (macOS 27, #1796, benchmarks/1796.md): calls with fewer than 16 rows or columns, or tiny
    /// ones (16 x 16 x 9), take another kernel whose sums differ in the last bits. Callers keep such products on the NEON path.
    /// </summary>
    public static bool InOrder(long m, long n, long k) => m >= 16 && n >= 16 && m * n * k >= 32768;

    /// <summary>
    /// Whether a conv-like product (many rows, each output a dot product of length <paramref name="k"/>, <paramref name="outputs"/> per row)
    /// runs faster on Accelerate (two SME calls) than on the NEON tiles on every core: at least <c>32</c> outputs and K · outputs ≥ 8192
    /// (<c>SHARPLIGHT_CPU_ACCELERATE_MIN_WORK</c> overrides the second). Measured per conv of YOLO26n / ResNet-50 on the M6 (#1796,
    /// benchmarks/1796.md): 16-output convs and 1x1 convs of 64 -> 64 channels lost up to 1.8x, 64 -> 64 3x3 and wider ones won 1.3-1.6x.
    /// </summary>
    public static bool Pays(long k, long outputs) => AlwaysPays || (outputs >= 32 && k * outputs >= MinWork);

    /// <summary>Tests: <see cref="Pays"/> is true for every size (bit-identity checks of small shapes).</summary>
    internal static bool AlwaysPays;

    /// <summary>The K · outputs threshold of <see cref="Pays"/>.</summary>
    internal static long MinWork = FeatureToggles.ReadInt("SHARPLIGHT_CPU_ACCELERATE_MIN_WORK") is { } w && w > 0 ? w : 8192;

    private static bool Detect(bool? toggle)
    {
        if (toggle is false || !OperatingSystem.IsMacOS())
        {
            return false;
        }

        bool wanted = toggle ?? (RuntimeInformation.ProcessArchitecture == Architecture.Arm64 && HostCpuInfo.SysctlInt("hw.optional.arm.FEAT_SME") == 1);
        if (!wanted)
        {
            return false;
        }

        try
        {
            // Resolve the entry point once, so a missing framework turns the path off instead of failing a run.
            return NativeLibrary.TryLoad(Library, out nint handle) && NativeLibrary.TryGetExport(handle, "cblas_sgemm", out _);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            return false;
        }
    }

    /// <summary>
    /// c[i, j] = Σ_k a[i, k] · b[j, k] for row-major a [<paramref name="m"/>, <paramref name="k"/>] (row stride <paramref name="lda"/>),
    /// b [<paramref name="n"/>, <paramref name="k"/>] (row stride <paramref name="ldb"/>, i.e. a transposed operand) and c (row stride
    /// <paramref name="ldc"/>): y = x · Wᵀ.
    /// </summary>
    public static void GemmTransB(int m, int n, int k, float* a, int lda, float* b, int ldb, float* c, int ldc)
    {
        Sgemm(RowMajor, NoTrans, Trans, m, n, k, 1f, a, lda, b, ldb, 0f, c, ldc);
    }

    /// <summary>
    /// c = alpha · op(a) · op(b) + beta · c for row-major operands, op(a) [<paramref name="m"/>, <paramref name="k"/>] and op(b)
    /// [<paramref name="k"/>, <paramref name="n"/>]; <paramref name="transA"/> / <paramref name="transB"/> mean the operand is stored
    /// transposed (a as [K, M], b as [N, K]). With <paramref name="beta"/> = 1 each output's chain of fused multiply-adds starts at the value in
    /// <paramref name="c"/> (observed on the M6, #1796: bit-equal to the NEON tile initialized from a bias), and alpha is applied to the finished
    /// sum (so only alpha = 1 or a power of two is bit-equal to pre-scaling a).
    /// </summary>
    public static void Gemm(bool transA, bool transB, int m, int n, int k, float alpha, float* a, int lda, float* b, int ldb, float beta, float* c, int ldc)
    {
        // Accelerate's cblas exits the process on an invalid leading dimension (cblas_xerbla), so check them here.
        if (lda < Math.Max(1, transA ? m : k) || ldb < Math.Max(1, transB ? k : n) || ldc < Math.Max(1, n))
        {
            throw new ArgumentOutOfRangeException(nameof(lda), $"Invalid leading dimensions {lda} / {ldb} / {ldc} for a {m}x{k}x{n} product.");
        }

        Interlocked.Increment(ref Calls);
        Sgemm(RowMajor, transA ? Trans : NoTrans, transB ? Trans : NoTrans, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

    [LibraryImport(Library, EntryPoint = "cblas_sgemm")]
    private static partial void Sgemm(int order, int transA, int transB, int m, int n, int k, float alpha, float* a, int lda, float* b, int ldb,
        float beta, float* c, int ldc);
}
