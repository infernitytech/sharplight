namespace Sharplight.Cpu;

/// <summary>
/// The native int8 GEMM of this host for <see cref="DynamicInt8MatMulOp"/>'s column share: the SME kernel of Apple M4+ (<see cref="SmeInt8"/>,
/// #1803) or the AMX kernel of Intel Xeon 4th gen+ (<see cref="AmxGemm"/>, #2036), or none. Both take the same call (A and B packed per
/// 32 rows / columns, f32 sums of int32 dot products over all of K for a range of columns) and pack a row of A at a fixed stride
/// (<see cref="RowStride"/>), so a block of 32 rows starts at row · stride bytes; they differ in their layouts and in how the share is
/// split: one SME unit per cluster takes one call beside the <c>sdot</c> tiles, while every core has its own AMX unit, so AMX takes all
/// columns on all participants.
/// </summary>
internal static unsafe class NativeInt8
{
    /// <summary>Rows and columns per packed block of both kernels.</summary>
    public const int Block = 32;

    /// <summary>Largest K of both kernels (<c>SLCPU_MAX_K</c>).</summary>
    public const long MaxK = 131072;

    /// <summary>Whether a native int8 kernel can be called.</summary>
    public static bool Available => SmeInt8.Available || AmxGemm.Int8Available;

    /// <summary>Whether the kernel is AMX (else SME).</summary>
    public static bool OnAmx => !SmeInt8.Available && AmxGemm.Int8Available;

    /// <summary>The kernel's name for reports.</summary>
    public static string Name => OnAmx ? "AMX" : "SME";

    /// <summary>Default percent of the columns on the kernel: 65 on SME (one call beside the tiles, benchmarks/1803.md), 100 on AMX.</summary>
    public static int DefaultShare => OnAmx ? 100 : 65;

    /// <summary>Default rows from which a product takes the share: 32 on SME, 16 (one tile of rows) on AMX.</summary>
    public static int DefaultMinRows => OnAmx ? 16 : 32;

    /// <summary>Default concurrent calls of the share: 1 on SME, every participant on AMX.</summary>
    public static int DefaultCalls => OnAmx ? CpuParallel.Threads : 1;

    /// <summary>Bytes from one packed row of A to the next (32-row blocks are contiguous: block b starts at 32 · b · stride).</summary>
    public static long RowStride(long k) => OnAmx ? AmxGemm.PaddedKS8(k) : k;

    /// <summary>Bytes of <paramref name="rows"/> rows / columns of <paramref name="k"/> codes in the packed layouts.</summary>
    public static long PackedBytes(long rows, long k) => OnAmx ? AmxGemm.PackedBytesS8(rows, k) : SmeInt8.PackedBytes(rows, k);

    /// <summary>Writes row <paramref name="row"/>'s <paramref name="k"/> codes into the packed A at <paramref name="dst"/>.</summary>
    public static void PackRow(sbyte* codes, long row, long k, sbyte* dst)
    {
        if (OnAmx)
        {
            AmxGemm.PackRowS8(codes, row, k, dst);
        }
        else
        {
            SmeInt8.PackRow(codes, row, k, dst);
        }
    }

    /// <summary>Packs <paramref name="n"/> weight rows of <paramref name="k"/> codes as B.</summary>
    public static void PackB(sbyte* w, long ldw, int n, int k, sbyte* dst)
    {
        if (OnAmx)
        {
            AmxGemm.PackBS8(w, ldw, n, k, dst);
        }
        else
        {
            SmeInt8.PackB(w, ldw, n, k, dst);
        }
    }

    /// <summary>The kernel's GEMM (<see cref="SmeInt8.Gemm"/>, <see cref="AmxGemm.GemmS8"/>).</summary>
    public static void Gemm(sbyte* a, int m, int k, sbyte* b, int n0, int n1, float* c, long ldc)
    {
        if (OnAmx)
        {
            AmxGemm.GemmS8(a, m, k, b, n0, n1, c, ldc);
        }
        else
        {
            SmeInt8.Gemm(a, m, k, b, n0, n1, c, ldc);
        }
    }
}
