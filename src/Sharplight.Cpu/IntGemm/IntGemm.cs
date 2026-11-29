using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>
/// Integer GEMM for prompt-sized quantized matmuls (<see cref="Runtime.DeviceFeatures.IntDot"/>, #80): the activation rows are
/// quantized once to 8 bits (<see cref="IntDot.Quantize"/>) and packed per tile of <see cref="MR"/> rows, a panel of <see cref="NR"/>
/// weight rows is decoded once per <see cref="KC"/> chunk into unsigned codes plus a multiplier and an offset per group
/// (<see cref="IntDot.Decode"/>), and an MR x NR register tile sums code · activation products exactly in int32 lanes of four
/// (VNNI <c>vpdpbusd</c>, <c>vpmaddubsw</c> / <c>pmaddubsw</c> + <c>pmaddwd</c>, Arm64 <c>sdot</c> by element). The int32 sums of a group are converted once
/// and scaled: per group, <c>y += a · dx · sum(u · q) + b · dx · sum(q)</c>, the same arithmetic as <see cref="IntDot.Dot"/>
/// (exact integer part, other float order).
/// </summary>
/// <remarks>
/// Packed layouts: an activation tile holds <c>[K/4][MR]</c> int32 (4 values each), then the activation scale and group sum
/// <c>[K/G][MR]</c>; a weight chunk holds <c>[kc/4][NR]</c> int32 of codes (and as many sign bytes for <see cref="NeedsSigns"/>),
/// then multipliers and offsets <c>[kc/G][NR]</c>. G (<see cref="GroupOf"/>) is 32 where the format's multipliers and offsets
/// stay constant over 32 values (the activation scale always does), else 16.
/// Tiles (single-thread throughput on a 9950X, int8 ops vs the f32 tile's FLOPs): AVX-512 VNNI 4x32 (~890 GOP/s vs 330), AVX-512
/// 4x16 (560), AVX-VNNI 4x16 (475 vs 167), AVX2 4x8 (290; 240 with sign handling), x86 v128 with SSSE3 4x4 (145 / 125 vs 83).
/// Arm64 with dot products (<c>neondot</c>, #293): 4x8 <c>sdot</c> tile (<see cref="KernelSdot4x2{TOps}"/>) on signed codes u - 128
/// (or u where every code is below 128), one 16-byte activation load per step feeding <c>sdot</c> by element; codes are packed
/// as signed bytes, no sign bytes. <c>SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT=1</c> with <c>SHARPLIGHT_CPU_ISA=v128</c> runs that kind on x86 with an
/// SSSE3 emulation of <c>sdot</c> (packing and kernel checked by <c>IntGemmTests</c> without an Arm64 host).
/// <c>SHARPLIGHT_CPU_INT_GEMM_VECTORS=1|2</c> overrides the column vectors per tile. NEON without dot products and scalar have no
/// tile and keep the f32 GEMM.
/// </remarks>
internal static unsafe partial class IntGemm
{
    /// <summary>Activation rows per tile.</summary>
    public const int MR = 4;

    /// <summary>Values per weight chunk (a multiple of every block size).</summary>
    public const int KC = 512;

    private const int KindNone = 0;
    private const int Kind512Vnni = 1;
    private const int Kind512 = 2;
    private const int Kind256Vnni = 3;
    private const int Kind256 = 4;
    private const int Kind128 = 5;
    private const int KindNeonDot = 6;
    private const int KindSdotEmulated = 7;

    private static readonly int s_kind = SelectKind();

    private static readonly bool s_wide = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_INT_GEMM_VECTORS") is { } v ? v == "2"
        : s_kind is Kind512Vnni or Kind256Vnni or KindNeonDot or KindSdotEmulated;

    /// <summary>Weight columns per tile.</summary>
    public static readonly int NR = (s_wide ? 2 : 1) * s_kind switch
    {
        Kind512Vnni or Kind512 => 16,
        Kind256Vnni or Kind256 => 8,
        _ => 4,
    };

    /// <summary>
    /// Whether the host tier has an integer tile and <c>SHARPLIGHT_CPU_INT_GEMM</c> is not <c>0</c> (that switch keeps prompt-sized
    /// quantized matmuls on the f32 GEMM, for comparisons).
    /// </summary>
    public static bool Enabled { get; } = s_kind != KindNone && Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_INT_GEMM") != "0";

    /// <summary>
    /// Whether the tier shifts the codes of formats whose codes reach 128 by -128 (the 128 · a · sum(q) goes into the offsets):
    /// x86 without VNNI multiplies |u - 128| · sign(q, u - 128) (<see cref="SignBytes"/>), Arm64 <c>sdot</c> multiplies the signed
    /// u - 128. The packed chunks of such formats are "signed" chunks (the <c>signs</c> argument of <see cref="PackB"/>).
    /// </summary>
    public static bool NeedsSigns(bool smallCodes) => !smallCodes && s_kind is Kind512 or Kind256 or Kind128 or KindNeonDot or KindSdotEmulated;

    /// <summary>Whether the tile is the Arm64 <c>sdot</c> one (or its x86 emulation), which multiplies signed codes.</summary>
    public static bool UsesSdot => SignedCodes;

    /// <summary>Whether signed chunks carry a sign byte per code (x86 without VNNI); else their codes are stored as signed bytes u - 128.</summary>
    private static bool SignBytes => s_kind is Kind512 or Kind256 or Kind128;

    /// <summary>Whether the tile multiplies signed codes (<c>sdot</c>): codes of formats below 128 are stored as they are, the rest as u - 128.</summary>
    private static bool SignedCodes => s_kind is KindNeonDot or KindSdotEmulated;

    /// <summary>
    /// Values per scaled group for <paramref name="f"/>: 32 where the decoded multipliers and offsets are equal for both halves
    /// of every 32 values, else 16.
    /// </summary>
    public static int GroupOf(WeightFormat f) =>
        f is WeightFormat.Q6_K or WeightFormat.IQ2_XS or WeightFormat.IQ2_S ? IntDot.GroupSize : IntDot.BlockSize;

    /// <summary>Bytes of one packed activation tile of <paramref name="k"/> values.</summary>
    public static long ATileBytes(long k, int group) => k * MR + 2 * (k / group) * MR * sizeof(float);

    /// <summary>Bytes of one packed weight chunk of <paramref name="kc"/> values.</summary>
    public static long BChunkBytes(int kc, int group, bool signs) => (long)kc * NR * (signs && SignBytes ? 2 : 1) + 2L * (kc / group) * NR * sizeof(float);

    /// <summary>
    /// Quantizes <paramref name="rows"/> activation rows (at most <see cref="MR"/>, the rest zero) of <paramref name="k"/> values and
    /// packs them as one tile at <paramref name="dst"/>; <paramref name="scratch"/> holds <see cref="IntDot.RowBytes"/>(k) bytes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackA(float** x, int rows, long k, int group, byte* dst, byte* scratch)
    {
        int* q = (int*)dst;
        float* dx = (float*)(dst + k * MR);
        long groups = k / group;
        float* gs = dx + groups * MR;
        var row = IntDot.RowAt(scratch, k);
        for (int i = 0; i < MR; i++)
        {
            if (i >= rows)
            {
                for (long s = 0; s < k / 4; s++)
                {
                    q[s * MR + i] = 0;
                }

                for (long g = 0; g < groups; g++)
                {
                    dx[g * MR + i] = 0f;
                    gs[g * MR + i] = 0f;
                }

                continue;
            }

            IntDot.Quantize(x[i], k, row);
            int* src = (int*)row.Q;
            for (long s = 0; s < k / 4; s++)
            {
                q[s * MR + i] = src[s];
            }

            int lanesPerGroup = group / 4;
            for (long g = 0; g < groups; g++)
            {
                dx[g * MR + i] = row.LaneScales[g * lanesPerGroup];
                gs[g * MR + i] = group == IntDot.GroupSize ? row.GroupSums[g] : row.GroupSums[2 * g] + row.GroupSums[2 * g + 1];
            }
        }
    }

    /// <summary>
    /// Decodes values [<paramref name="kb"/>, <paramref name="kb"/> + <paramref name="kc"/>) of <paramref name="cols"/> weight rows
    /// (at most <see cref="NR"/>, the rest zero; row j at <paramref name="w"/> + j · <paramref name="rowBytes"/>) and packs them as one
    /// chunk at <paramref name="dst"/>. <paramref name="scratch"/> holds <see cref="IntDot.DecodedBytes"/>(kc) bytes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackB(WeightFormat fmt, byte* w, long rowBytes, int cols, long kb, int kc, int group, bool signs, byte* dst, byte* scratch)
    {
        int nr = NR;
        int steps = kc / 4;
        int groups = kc / group;
        int* q = (int*)dst;
        bool signBytes = signs && SignBytes;
        bool flipCodes = signs && SignedCodes;
        int* sg = signBytes ? q + (long)steps * nr : null;
        float* pa = (float*)(dst + (long)kc * nr * (signBytes ? 2 : 1));
        float* pb = pa + groups * nr;
        byte* u = scratch;
        float* a = (float*)(u + ((kc + 63) & ~63L));
        float* b = a + ((kc / IntDot.GroupSize + 15) & ~15L);
        int bs = Quant.BlockSize(fmt);
        int bb = Quant.BlockBytes(fmt);
        int stride = group / IntDot.GroupSize;
        float shift = signs ? 128f : 0f;
        int* mag = stackalloc int[KC / 4];
        int* sgn = stackalloc int[KC / 4];
        for (int j = 0; j < nr; j++)
        {
            if (j >= cols)
            {
                for (int s = 0; s < steps; s++)
                {
                    q[s * nr + j] = 0;
                    if (signBytes)
                    {
                        sg[s * nr + j] = 0;
                    }
                }

                for (int g = 0; g < groups; g++)
                {
                    pa[g * nr + j] = 0f;
                    pb[g * nr + j] = 0f;
                }

                continue;
            }

            IntDot.Decode(fmt, w + j * rowBytes + kb / bs * bb, kc, u, a, b);
            if (signBytes)
            {
                SignSplit(u, kc, mag, sgn);
                for (int s = 0; s < steps; s++)
                {
                    q[s * nr + j] = mag[s];
                    sg[s * nr + j] = sgn[s];
                }
            }
            else
            {
                if (flipCodes)
                {
                    FlipCodes(u, kc);
                }

                int* src = (int*)u;
                for (int s = 0; s < steps; s++)
                {
                    q[s * nr + j] = src[s];
                }
            }

            for (int g = 0; g < groups; g++)
            {
                float m = a[g * stride];
                pa[g * nr + j] = m;
                pb[g * nr + j] = b[g * stride] + shift * m;
            }
        }
    }

    /// <summary>One full MR x NR tile: C = (acc ? C : 0) + the packed product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Tile(in Panels p, float* c, long ldc, bool acc)
    {
        switch (s_kind)
        {
            case Kind512Vnni:
                Run<IntGemmOps512Vnni, Vector512<int>, Vector512<float>>(p, c, ldc, acc);
                break;
            case Kind512 when p.Bs != null:
                Run<IntGemmOps512Signed, Vector512<int>, Vector512<float>>(p, c, ldc, acc);
                break;
            case Kind512:
                Run<IntGemmOps512, Vector512<int>, Vector512<float>>(p, c, ldc, acc);
                break;
            case Kind256Vnni:
                Run<IntGemmOps256Vnni, Vector256<int>, Vector256<float>>(p, c, ldc, acc);
                break;
            case Kind256 when p.Bs != null:
                Run<IntGemmOps256Signed, Vector256<int>, Vector256<float>>(p, c, ldc, acc);
                break;
            case Kind256:
                Run<IntGemmOps256, Vector256<int>, Vector256<float>>(p, c, ldc, acc);
                break;
            case KindNeonDot:
                RunSdot<IntGemmSdotNeon>(p, c, ldc, acc);
                break;
            case KindSdotEmulated:
                RunSdot<IntGemmSdotSsse3>(p, c, ldc, acc);
                break;
            case Kind128 when p.Bs != null:
                Run<IntGemmOps128Signed, Vector128<int>, Vector128<float>>(p, c, ldc, acc);
                break;
            default:
                Run<IntGemmOps128, Vector128<int>, Vector128<float>>(p, c, ldc, acc);
                break;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Run<TOps, TI, TF>(in Panels p, float* c, long ldc, bool acc)
        where TOps : struct, IIntGemmOps<TI, TF>
        where TI : struct
        where TF : struct
    {
        if (s_wide)
        {
            Kernel4x2<TOps, TI, TF>(p, c, ldc, acc);
        }
        else
        {
            Kernel4x1<TOps, TI, TF>(p, c, ldc, acc);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RunSdot<TOps>(in Panels p, float* c, long ldc, bool acc)
        where TOps : struct, IIntGemmSdotOps
    {
        if (s_wide)
        {
            KernelSdot4x2<TOps>(p, c, ldc, acc);
        }
        else
        {
            KernelSdot4x1<TOps>(p, c, ldc, acc);
        }
    }

    /// <summary>Partial tile (rows &lt;= MR, cols &lt;= NR): computed into a scratch tile, the valid part copied.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TileEdge(in Panels p, float* c, long ldc, bool acc, int rows, int cols)
    {
        int nr = NR;
        float* tmp = stackalloc float[MR * 32];
        if (acc)
        {
            for (int i = 0; i < MR; i++)
            {
                for (int j = 0; j < nr; j++)
                {
                    tmp[i * nr + j] = i < rows && j < cols ? c[i * ldc + j] : 0f;
                }
            }
        }

        Tile(p, tmp, nr, acc);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                c[i * ldc + j] = tmp[i * nr + j];
            }
        }
    }

    /// <summary>
    /// Splits <paramref name="kc"/> codes u into |u - 128| (<paramref name="mag"/>) and a sign per code (<paramref name="signed"/>:
    /// -1 where u &lt; 128, else +1).
    /// </summary>
    private static void SignSplit(byte* u, int kc, int* mag, int* signed)
    {
        var flip = Vector128.Create((byte)0x80);
        for (int i = 0; i < kc; i += 16)
        {
            var w = (Vector128.Load(u + i) ^ flip).AsSByte();
            (Vector128.ShiftRightArithmetic(w, 7) | Vector128.Create((sbyte)1)).Store((sbyte*)signed + i);
            Vector128.Abs(w).Store((sbyte*)mag + i);
        }
    }

    /// <summary>Stores <paramref name="kc"/> codes u as the signed bytes u - 128 (<c>u ^ 0x80</c>), in place.</summary>
    private static void FlipCodes(byte* u, int kc)
    {
        var flip = Vector128.Create((byte)0x80);
        for (int i = 0; i < kc; i += 16)
        {
            (Vector128.Load(u + i) ^ flip).Store(u + i);
        }
    }

    private static int SelectKind()
    {
        // The emulation runs on the v128 tier only: the epilogues' vectors are then 4 lanes wide, as on NEON.
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT") == "1" && Ssse3.IsSupported
            && Vector128.IsHardwareAccelerated && CpuIsa.Level == CpuIsaLevel.Vector128)
        {
            return KindSdotEmulated;
        }

        if (CpuIsa.UseNeonDot && Dp.IsSupported)
        {
            return KindNeonDot;
        }

        if (CpuIsa.UseAvx512Vnni)
        {
            return Kind512Vnni;
        }

        if (CpuIsa.Use512)
        {
            return Kind512;
        }

        if (CpuIsa.UseAvxVnni)
        {
            return Kind256Vnni;
        }

        if (CpuIsa.Use256)
        {
            return Kind256;
        }

        if (CpuIsa.Use128 && !CpuIsa.UseNeon && Ssse3.IsSupported && Vector128.IsHardwareAccelerated)
        {
            return Kind128;
        }

        return KindNone;
    }

    /// <summary>Pointers into one packed activation tile and one packed weight chunk at a K offset.</summary>
    internal readonly struct Panels
    {
        /// <summary>Activation values, [Groups · Group / 4][MR] int32.</summary>
        public readonly int* Aq;

        /// <summary>Activation scale per group and row, [Groups][MR].</summary>
        public readonly float* Adx;

        /// <summary>Activation group sum per group and row, [Groups][MR].</summary>
        public readonly float* Ags;

        /// <summary>Weight codes, [Groups · Group / 4][NR] int32.</summary>
        public readonly byte* Bq;

        /// <summary>Weight signs (±1 bytes) for <see cref="NeedsSigns"/> on tiers with <see cref="SignBytes"/>, else null.</summary>
        public readonly byte* Bs;

        /// <summary>Weight multipliers, [Groups][NR].</summary>
        public readonly float* Ba;

        /// <summary>Weight offsets, [Groups][NR].</summary>
        public readonly float* Bb;

        /// <summary>Groups in the chunk.</summary>
        public readonly int Groups;

        /// <summary>Values per group (16 or 32).</summary>
        public readonly int Group;

        /// <param name="aTile">Packed activation tile (<see cref="PackA"/>) of <paramref name="k"/> values.</param>
        /// <param name="k">Values per activation row.</param>
        /// <param name="kb">First value of the chunk.</param>
        /// <param name="bChunk">Packed weight chunk (<see cref="PackB"/>).</param>
        /// <param name="kc">Values in the chunk.</param>
        /// <param name="group">Values per group.</param>
        /// <param name="signs">Whether the chunk carries sign bytes.</param>
        public Panels(byte* aTile, long k, long kb, byte* bChunk, int kc, int group, bool signs)
        {
            long groupsK = k / group;
            Aq = (int*)aTile + kb / 4 * MR;
            Adx = (float*)(aTile + k * MR) + kb / group * MR;
            Ags = (float*)(aTile + k * MR) + groupsK * MR + kb / group * MR;
            int nr = NR;
            Bq = bChunk;
            bool signBytes = signs && SignBytes;
            Bs = signBytes ? bChunk + (long)kc * nr : null;
            Ba = (float*)(bChunk + (long)kc * nr * (signBytes ? 2 : 1));
            Bb = Ba + kc / group * nr;
            Groups = kc / group;
            Group = group;
        }
    }
}
