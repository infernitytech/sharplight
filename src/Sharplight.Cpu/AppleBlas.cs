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

    /// <summary>Whether <see cref="MatMulOp"/>'s GEMMs call Accelerate (f32 weights from <see cref="MatMulOp.AccelerateF32MinRows"/> rows) (see the class remarks).</summary>
    public static readonly bool Enabled = Detect(FeatureToggles.ReadBool("SHARPLIGHT_CPU_ACCELERATE"));

    /// <summary>
    /// Number of concurrent <c>cblas_sgemm</c> calls one product is split into by columns (<c>SHARPLIGHT_CPU_ACCELERATE_SPLIT=n</c>,
    /// default 2): each call runs on one thread. Two calls were the fastest or tied at every measured size on the M6 (8-1,576 rows,
    /// f32 / f16 / bf16; benchmarks/1764.md §1764.4), 4-12 slower again.
    /// </summary>
    public static readonly int Splits = FeatureToggles.ReadInt("SHARPLIGHT_CPU_ACCELERATE_SPLIT") is { } s && s > 0 ? s : 2;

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

    [LibraryImport(Library, EntryPoint = "cblas_sgemm")]
    private static partial void Sgemm(int order, int transA, int transB, int m, int n, int k, float alpha, float* a, int lda, float* b, int ldb,
        float beta, float* c, int ldc);
}
