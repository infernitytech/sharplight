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

    /// <summary>Bytes of the <see cref="PackB"/> scratch for chunks of up to <paramref name="kc"/> values.</summary>
    public static long PackBScratchBytes(int kc) => 4 * DecodedSlotBytes(kc);

    /// <summary>Bytes of the <see cref="PackA"/> scratch for rows of <paramref name="k"/> values.</summary>
    public static long PackAScratchBytes(long k) => MR * IntDot.RowBytes(k);

    /// <summary>
    /// Quantizes <paramref name="rows"/> activation rows (at most <see cref="MR"/>, the rest zero) of <paramref name="k"/> values and
    /// packs them as one tile at <paramref name="dst"/>; <paramref name="scratch"/> holds <see cref="PackAScratchBytes"/>(k) bytes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackA(float** x, int rows, long k, int group, byte* dst, byte* scratch)
    {
        long rowBytes = IntDot.RowBytes(k);
        byte** q = stackalloc byte*[MR];
        for (int i = 0; i < rows; i++)
        {
            q[i] = scratch + i * rowBytes;
            IntDot.Quantize(x[i], k, IntDot.RowAt(q[i], k));
        }

        PackQuantized(q, rows, k, group, dst);
    }

    /// <summary>
    /// Packs <paramref name="rows"/> activation rows already quantized by <see cref="IntDot.Quantize"/> (<see cref="IntDot.RowBytes"/>
    /// layout; at most <see cref="MR"/>, the rest zero) of <paramref name="k"/> values as one tile at <paramref name="dst"/>: the same
    /// bytes as <see cref="PackA"/> of the float rows (#290: MoE experts pack from the rows quantized once per token).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackQuantized(byte** x, int rows, long k, int group, byte* dst)
    {
        int* q = (int*)dst;
        float* dx = (float*)(dst + k * MR);
        long groups = k / group;
        float* gs = dx + groups * MR;
        int steps = (int)(k / 4);
        if (rows == MR)
        {
            Interleave4((int*)x[0], (int*)x[1], (int*)x[2], (int*)x[3], steps, q, MR);
        }
        else
        {
            for (int i = 0; i < MR; i++)
            {
                int* src = (int*)x[i < rows ? i : 0];
                for (long s = 0; s < steps; s++)
                {
                    q[s * MR + i] = i < rows ? src[s] : 0;
                }
            }
        }

        int lanesPerGroup = group / 4;
        for (int i = 0; i < MR; i++)
        {
            if (i >= rows)
            {
                for (long g = 0; g < groups; g++)
                {
                    dx[g * MR + i] = 0f;
                    gs[g * MR + i] = 0f;
                }

                continue;
            }

            var row = IntDot.RowAt(x[i], k);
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
    /// chunk at <paramref name="dst"/>. <paramref name="scratch"/> holds <see cref="PackBScratchBytes"/>(kc) bytes.
    /// </summary>
    /// <remarks>
    /// Rows are decoded four at a time and interleaved with 4 x 4 int32 transposes (#290; the scalar strided interleave cost as much as
    /// half of the tiles of a MoE expert's panel). The sign split (x86 without VNNI) and the u - 128 flip (<c>sdot</c>) are per byte, so
    /// they run over the interleaved codes in place. The transposes use SSE2; elsewhere (Arm64) the interleave is scalar.
    /// Full Q8_0 / Q4_K panels skip the decode scratch and pack straight from the blocks (<see cref="TryPackDirect"/>, #321).
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackB(WeightFormat fmt, byte* w, long rowBytes, int cols, long kb, int kc, int group, bool signs, byte* dst, byte* scratch)
    {
        int nr = NR;
        int steps = kc / 4;
        int groups = kc / group;
        int* q = (int*)dst;
        // Tiers without shifted codes (VNNI) have no signed chunks: their codes stay u, so no 128 shift in the offsets either (#316).
        signs &= SignBytes || SignedCodes;
        bool signBytes = signs && SignBytes;
        bool flipCodes = signs && SignedCodes;
        float* pa = (float*)(dst + (long)kc * nr * (signBytes ? 2 : 1));
        float* pb = pa + groups * nr;
        long decoded = DecodedSlotBytes(kc);
        int bs = Quant.BlockSize(fmt);
        int bb = Quant.BlockBytes(fmt);
        int stride = group / IntDot.GroupSize;
        float shift = signs ? 128f : 0f;
        if (TryPackDirect(fmt, w, rowBytes, cols, kb, kc, group, flipCodes, shift, q, pa, pb))
        {
            // Full panels only (no missing columns to clear); the flip is already in the codes.
            if (signBytes)
            {
                SignSplit((byte*)q, (long)kc * nr, (byte*)q, (byte*)q + (long)kc * nr);
            }

            return;
        }

        for (int j0 = 0; j0 < nr; j0 += 4)
        {
            for (int r = 0; r < 4; r++)
            {
                int j = j0 + r;
                byte* u = scratch + r * decoded;
                float* a = (float*)(u + ((kc + 63) & ~63L));
                float* b = a + ((kc / IntDot.GroupSize + 15) & ~15L);
                if (j >= cols)
                {
                    new Span<byte>(u, kc).Clear();
                    for (int g = 0; g < groups; g++)
                    {
                        pa[g * nr + j] = 0f;
                        pb[g * nr + j] = 0f;
                    }

                    continue;
                }

                IntDot.Decode(fmt, w + j * rowBytes + kb / bs * bb, kc, u, a, b);
                for (int g = 0; g < groups; g++)
                {
                    float m = a[g * stride];
                    pa[g * nr + j] = m;
                    pb[g * nr + j] = b[g * stride] + shift * m;
                }
            }

            Interleave4((int*)scratch, (int*)(scratch + decoded), (int*)(scratch + 2 * decoded), (int*)(scratch + 3 * decoded), steps, q + j0, nr);
        }

        if (!signBytes && !flipCodes)
        {
            return;
        }

        long codes = (long)kc * nr;
        if (signBytes)
        {
            // Unsigned codes stay where they are as |u - 128|; the signs go to the second half.
            SignSplit((byte*)q, codes, (byte*)q, (byte*)q + codes);
        }
        else
        {
            FlipCodes((byte*)q, codes);
        }

        if (cols < nr)
        {
            // Missing columns are zero codes (and zero signs), as before the split / flip (an edge panel only).
            int* sg = signBytes ? q + (long)steps * nr : null;
            for (int st = 0; st < steps; st++)
            {
                for (int j = cols; j < nr; j++)
                {
                    q[st * nr + j] = 0;
                    if (sg != null)
                    {
                        sg[st * nr + j] = 0;
                    }
                }
            }
        }
    }

    /// <summary>Bytes of one decoded row in the <see cref="PackB"/> scratch.</summary>
    private static long DecodedSlotBytes(int kc) => (IntDot.DecodedBytes(kc) + 63) & ~63L;

    /// <summary>
    /// Writes int32 <c>s</c> of rows r0..r3 to <c>dst[s · ld + 0..3]</c>, i.e. the four rows as columns of a [steps][ld] panel.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Interleave4(int* r0, int* r1, int* r2, int* r3, int steps, int* dst, int ld)
    {
        int s = 0;
        if (Sse2.IsSupported)
        {
            for (; s + 4 <= steps; s += 4)
            {
                var a = Sse2.LoadVector128(r0 + s);
                var b = Sse2.LoadVector128(r1 + s);
                var c = Sse2.LoadVector128(r2 + s);
                var d = Sse2.LoadVector128(r3 + s);
                var ab0 = Sse2.UnpackLow(a, b).AsInt64();    // a0 b0 a1 b1
                var ab1 = Sse2.UnpackHigh(a, b).AsInt64();   // a2 b2 a3 b3
                var cd0 = Sse2.UnpackLow(c, d).AsInt64();
                var cd1 = Sse2.UnpackHigh(c, d).AsInt64();
                int* o = dst + (long)s * ld;
                Sse2.Store(o, Sse2.UnpackLow(ab0, cd0).AsInt32());
                Sse2.Store(o + ld, Sse2.UnpackHigh(ab0, cd0).AsInt32());
                Sse2.Store(o + 2 * ld, Sse2.UnpackLow(ab1, cd1).AsInt32());
                Sse2.Store(o + 3 * ld, Sse2.UnpackHigh(ab1, cd1).AsInt32());
            }
        }

        for (; s < steps; s++)
        {
            int* o = dst + (long)s * ld;
            o[0] = r0[s];
            o[1] = r1[s];
            o[2] = r2[s];
            o[3] = r3[s];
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
    /// Splits <paramref name="count"/> codes u (a multiple of 16) into |u - 128| (<paramref name="mag"/>, which may be <paramref name="u"/>)
    /// and a sign per code (<paramref name="signed"/>: -1 where u &lt; 128, else +1).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SignSplit(byte* u, long count, byte* mag, byte* signed)
    {
        if (CpuIsa.Use256)
        {
            var flip = Vector256.Create((byte)0x80);
            long i = 0;
            for (; i + 32 <= count; i += 32)
            {
                var w = (Vector256.Load(u + i) ^ flip).AsSByte();
                (Vector256.ShiftRightArithmetic(w, 7) | Vector256.Create((sbyte)1)).Store((sbyte*)signed + i);
                Vector256.Abs(w).Store((sbyte*)mag + i);
            }

            for (; i < count; i += 16)
            {
                SignSplit16(u + i, mag + i, signed + i);
            }

            return;
        }

        for (long i = 0; i < count; i += 16)
        {
            SignSplit16(u + i, mag + i, signed + i);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SignSplit16(byte* u, byte* mag, byte* signed)
    {
        var w = (Vector128.Load(u) ^ Vector128.Create((byte)0x80)).AsSByte();
        (Vector128.ShiftRightArithmetic(w, 7) | Vector128.Create((sbyte)1)).Store((sbyte*)signed);
        Vector128.Abs(w).Store((sbyte*)mag);
    }

    /// <summary>Stores <paramref name="count"/> codes u (a multiple of 16) as the signed bytes u - 128 (<c>u ^ 0x80</c>), in place.</summary>
    private static void FlipCodes(byte* u, long count)
    {
        var flip = Vector128.Create((byte)0x80);
        for (long i = 0; i < count; i += 16)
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
