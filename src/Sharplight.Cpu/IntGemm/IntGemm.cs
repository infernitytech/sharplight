using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using Sharplight.Runtime;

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
/// as signed bytes, no sign bytes. Symmetric formats store their codes centered there (u - 128, Q4_0 u - 8, Q5_0 / MXFP4 u - 16, Q6_K
/// u - 32, IQ grids u - 64; #343), so their chunks have no offsets (<see cref="IntGemmChunkLayout.NoOffsets"/>) and Q6_K sums its
/// int8 sub-block scales in int32 per 32 values (<see cref="IntGemmChunkLayout.SubScales"/>). <c>SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT=1</c> with <c>SHARPLIGHT_CPU_ISA=v128</c> runs that kind on x86 with an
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

    /// <summary><c>SHARPLIGHT_CPU_INT_GEMM_SUB_SCALES=0</c> keeps Q6_K's float epilogue per 16 values on <c>sdot</c> (A/B, #343).</summary>
    private static readonly bool s_subScales = FeatureToggles.ReadBool("SHARPLIGHT_CPU_INT_GEMM_SUB_SCALES") is not false;

    private static readonly bool s_wide = FeatureToggles.Read("SHARPLIGHT_CPU_INT_GEMM_VECTORS") is { } v ? v == "2"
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
    public static bool Enabled { get; } = s_kind != KindNone && FeatureToggles.ReadBool("SHARPLIGHT_CPU_INT_GEMM") is not false;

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

    /// <summary>
    /// The zero point c of a symmetric format (value = m · (u - c) exactly: the decoder's offset is -c · m) whose codes are all
    /// below 128; 0 for formats with a min (Q4_1, Q5_1, Q4_K, Q5_K) and for those whose codes reach 128 (they are centered by the
    /// u - 128 flip of signed chunks).
    /// </summary>
    private static int SmallCodeCenter(WeightFormat f) => f switch
    {
        WeightFormat.Q4_0 => 8,
        WeightFormat.Q5_0 or WeightFormat.MXFP4 => 16,
        WeightFormat.Q6_K => 32,
        WeightFormat.IQ2_XXS or WeightFormat.IQ2_XS or WeightFormat.IQ2_S or WeightFormat.IQ3_XXS or WeightFormat.IQ3_S => 64,
        _ => 0,
    };

    /// <summary>
    /// The value subtracted from every code of a chunk (<c>sdot</c>: 128 for signed chunks, the zero point of symmetric small-code
    /// formats, #343; x86: none, its signed chunks split |u - 128| and signs); the offsets carry <c>center · m</c> back.
    /// </summary>
    private static int CodeCenter(WeightFormat f, bool signs) =>
        !SignedCodes ? 0 : signs ? 128 : IntDot.HasSmallCodes(f) ? SmallCodeCenter(f) : 0;

    /// <summary>
    /// The chunk layout <see cref="PackB"/> writes for <paramref name="f"/> (<see cref="IntGemmChunkLayout"/>); pass it to
    /// <see cref="Panels"/>. Only the <c>sdot</c> tile has layouts other than <see cref="IntGemmChunkLayout.Offsets"/>: where the
    /// center is the format's zero point the offsets are all zero (#343).
    /// </summary>
    public static IntGemmChunkLayout LayoutOf(WeightFormat f, int group, bool signs)
    {
        int center = CodeCenter(f, signs);
        // Codes that reach 128 are centered by 128, which is the zero point of the symmetric ones (Q8_0, IQ4_NL / IQ4_XS) only: the MLX
        // 8-bit forms (Q8_1_G64 / Q8_1B_G64) have a free offset per block and keep it (#2409).
        bool symmetric = center != 0 && (IntDot.HasSmallCodes(f) ? center == SmallCodeCenter(f) : center == 128 && !IntDot.HasFreeOffset(f));
        if (!symmetric)
        {
            return IntGemmChunkLayout.Offsets;
        }

        return f == WeightFormat.Q6_K && group == IntDot.GroupSize && s_subScales ? IntGemmChunkLayout.SubScales : IntGemmChunkLayout.NoOffsets;
    }

    /// <summary>Bytes of one packed activation tile of <paramref name="k"/> values.</summary>
    /// <remarks><paramref name="group"/> may be <see cref="KC"/> for the per-chunk scales of <see cref="PackDynamic"/> (the last chunk shorter).</remarks>
    public static long ATileBytes(long k, int group) => k * MR + 2 * ((k + group - 1) / group) * MR * sizeof(float);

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
    /// they run over the interleaved codes in place (on <c>sdot</c> also the zero-point centering of symmetric formats, #343). The transposes use SSE2; elsewhere (Arm64) the interleave is scalar.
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
        // sdot: codes are stored as u - center (signed chunks: u - 128; symmetric small-code formats: u - their zero point, #343).
        int center = CodeCenter(fmt, signs);
        bool flipCodes = center != 0;
        bool subScales = LayoutOf(fmt, group, signs) == IntGemmChunkLayout.SubScales;
        float* pa = (float*)(dst + (long)kc * nr * (signBytes ? 2 : 1));
        float* pb = pa + groups * nr;
        long decoded = DecodedSlotBytes(kc);
        int bs = Quant.BlockSize(fmt);
        int bb = Quant.BlockBytes(fmt);
        int stride = group / IntDot.GroupSize;
        float shift = signs ? 128f : center;
        if (center is 0 or 128 && TryPackDirect(fmt, w, rowBytes, cols, kb, kc, group, center == 128, shift, q, pa, pb))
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
                if (subScales)
                {
                    SubScalesQ6_K(w + j * rowBytes + kb / bs * bb, kc, pa + j, (int*)pb + j, nr);
                    continue;
                }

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
            CenterCodes((byte*)q, codes, (byte)center);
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
        if (Sse2.IsSupported || AdvSimd.Arm64.IsSupported)
        {
            // 4x4 int32 transposes (SSE2 unpacks / Arm64 zip1-zip2, see Transpose in IntGemm.PackDirect.cs).
            for (; s + 4 <= steps; s += 4)
            {
                Transpose4x4(
                    Vector128.Load(r0 + s), Vector128.Load(r1 + s), Vector128.Load(r2 + s), Vector128.Load(r3 + s),
                    dst + (long)s * ld, ld);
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
        if (p.Layout == IntGemmChunkLayout.SubScales)
        {
            if (s_wide)
            {
                KernelSdotSubScales4x2<TOps>(p, c, ldc, acc);
            }
            else
            {
                KernelSdotSubScales4x1<TOps>(p, c, ldc, acc);
            }
        }
        else if (s_wide)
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

    /// <summary>
    /// Stores <paramref name="count"/> codes u (a multiple of 16) as the signed bytes u - <paramref name="center"/>, in place
    /// (128: <c>u ^ 0x80</c>).
    /// </summary>
    private static void CenterCodes(byte* u, long count, byte center)
    {
        var c = Vector128.Create(center);
        for (long i = 0; i < count; i += 16)
        {
            (Vector128.Load(u + i) - c).Store(u + i);
        }
    }

    /// <summary>
    /// The <see cref="IntGemmChunkLayout.SubScales"/> scales of one Q6_K row's <paramref name="kc"/> values from its blocks at
    /// <paramref name="p"/>: <c>d[g32]</c> at <c>pa[g32 · nr]</c> (the rest of the kc / 16 multiplier slots zero) and the int8
    /// sub-block scales as int32 at <c>sc[g16 · nr]</c>.
    /// </summary>
    private static void SubScalesQ6_K(byte* p, int kc, float* pa, int* sc, int nr)
    {
        int halves = kc / IntDot.GroupSize;
        for (int g = 0; g < halves; g++)
        {
            byte* blk = p + g / 16 * 210;
            sc[g * nr] = ((sbyte*)(blk + 192))[g % 16];
            pa[g * nr] = g < halves / 2 ? Quant.H(p + g / 8 * 210 + 208) : 0f;
        }
    }

    private static int SelectKind()
    {
        // The emulation runs on the v128 tier only: the epilogues' vectors are then 4 lanes wide, as on NEON.
        if (FeatureToggles.ReadBool("SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT") is true && Ssse3.IsSupported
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

        /// <summary>What the chunk holds after its codes (<see cref="LayoutOf"/>).</summary>
        public readonly IntGemmChunkLayout Layout;

        /// <param name="aTile">Packed activation tile (<see cref="PackA"/>) of <paramref name="k"/> values.</param>
        /// <param name="k">Values per activation row.</param>
        /// <param name="kb">First value of the chunk.</param>
        /// <param name="bChunk">Packed weight chunk (<see cref="PackB"/>).</param>
        /// <param name="kc">Values in the chunk.</param>
        /// <param name="group">Values per group.</param>
        /// <param name="signs">Whether the chunk carries sign bytes.</param>
        /// <param name="layout">The chunk's layout (<see cref="LayoutOf"/> of its format; tiers other than <c>sdot</c> read offsets always).</param>
        public Panels(byte* aTile, long k, long kb, byte* bChunk, int kc, int group, bool signs, IntGemmChunkLayout layout = IntGemmChunkLayout.Offsets)
        {
            Layout = layout;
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

        private Panels(int* aq, float* adx, float* ags, byte* bq, byte* bs, float* ba, float* bb, int groups, int group, IntGemmChunkLayout layout)
        {
            Aq = aq;
            Adx = adx;
            Ags = ags;
            Bq = bq;
            Bs = bs;
            Ba = ba;
            Bb = bb;
            Groups = groups;
            Group = group;
            Layout = layout;
        }

        /// <summary>
        /// The panels of a whole chunk summed as one group (#1802): the tile adds code · activation products in int32 over all
        /// <paramref name="kc"/> values and converts and scales once, instead of once per 32 values. Valid where the weight's multiplier
        /// and offset are the same for every group of the chunk in each column (Q8_0 of block scale 1, <see cref="DynamicInt8MatMulOp"/>)
        /// and the activation tile was packed by <see cref="PackDynamic"/> with group <see cref="KC"/> (one scale and sum per chunk).
        /// Int32 is exact there: |code · activation| ≤ 255 · 128 over at most <see cref="KC"/> values.
        /// </summary>
        /// <param name="aTile">Activation tile of <paramref name="k"/> values packed with group <see cref="KC"/>.</param>
        /// <param name="k">Values per activation row.</param>
        /// <param name="kb">First value of the chunk (a multiple of <see cref="KC"/>).</param>
        /// <param name="bChunk">Weight chunk packed by <see cref="PackB"/> with group <paramref name="group"/>; its first group's
        /// multipliers and offsets stand for all of them.</param>
        /// <param name="kc">Values in the chunk.</param>
        /// <param name="group">The group the weight chunk was packed with.</param>
        /// <param name="signs">Whether the chunk carries sign bytes.</param>
        /// <param name="layout">The chunk's layout (<see cref="LayoutOf"/>).</param>
        public static Panels WholeChunk(byte* aTile, long k, long kb, byte* bChunk, int kc, int group, bool signs, IntGemmChunkLayout layout)
        {
            long chunks = (k + KC - 1) / KC;
            float* scales = (float*)(aTile + k * MR);
            int nr = NR;
            bool signBytes = signs && SignBytes;
            float* ba = (float*)(bChunk + (long)kc * nr * (signBytes ? 2 : 1));
            return new Panels(
                (int*)aTile + kb / 4 * MR,
                scales + kb / KC * MR,
                scales + chunks * MR + kb / KC * MR,
                bChunk,
                signBytes ? bChunk + (long)kc * nr : null,
                ba,
                ba + kc / group * nr,
                1,
                kc,
                layout);
        }
    }
}
