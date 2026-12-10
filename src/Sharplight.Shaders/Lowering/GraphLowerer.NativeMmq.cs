using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Threads per block of <c>gemm_mmq_native.cu</c> (8 warps).</summary>
    private const int NativeMmqThreads = 256;

    /// <summary>Weight rows per block of <c>gemm_mmq_native.cu</c> (the dual form: 64 rows of each matrix).</summary>
    private const int NativeMmqColumns = 128;

    /// <summary>
    /// True when the hand-written int8 MMA GEMM (<c>gemm_mmq_native.cu</c>) can serve this target: CUDA C++ with
    /// <see cref="DeviceFeatures.NativeGemmInt8"/> (or <c>SHARPLIGHT_NATIVE_MMQ=1</c> on a device with <c>mma.sync</c> on int8),
    /// unless <c>SHARPLIGHT_NATIVE_MMQ=0</c>, with room for its two stages of 128-token tiles.
    /// </summary>
    private bool NativeMmqAvailable => DiagnosticSwitches.NativeMmq != "0" && _compiler.CompilesCuda(_opt.Target)
                                       && (_opt.Has(DeviceFeatures.NativeGemmInt8) || (DiagnosticSwitches.NativeMmq == "1" && _opt.Has(DeviceFeatures.NativeGemmKQuant)))
                                       && 2 * NativeMmqStageBytes(128) <= _opt.MaxSharedMemory;

    /// <summary>
    /// The <c>MQN_FMT</c> id of a weight format of <c>gemm_mmq_native.cu</c>, or 0 when it does not take it. IQ4_NL / IQ4_XS (#1291) take
    /// their <c>common.slang</c> ids (20, 23) and the staged form, the codebook applied once per weight value as the tile is staged;
    /// Q4Z_G32 / Q4Z_G128 (#1330, GPTQ / AWQ / compressed-tensors int4) theirs (61, 62), the zero point as the minimum term.
    /// </summary>
    private static int NativeMmqFormat(DataType type)
        => type == DataType.Q4_K ? 4 : type == DataType.Q5_K ? 5 : type == DataType.Q6_K ? 6 : type == ShaderTypes.Q8_0R ? 8
           : type == DataType.IQ4_NL ? 20 : type == DataType.IQ4_XS ? 23 : type == DataType.Q4Z_G32 ? 61 : type == DataType.Q4Z_G128 ? 62
           : type == ShaderTypes.Q4Z_G32C ? 161 : 0;

    /// <summary>
    /// True when prompt batches of [<paramref name="k"/>] weights of <paramref name="type"/> run on the hand-written int8 MMA GEMM: one of
    /// its formats, whole 256-value superblocks per row (K % 256 == 0, which also keeps Q8_0R rows 16-byte aligned; Q8_0R from K % 64 == 0,
    /// its rows 8 / 4-byte aligned and a 64-value last K step, #1449), and room for its 128-token tiles (Q8_0R's scale slots take 2 KiB
    /// beyond the two stages).
    /// </summary>
    private bool UseNativeMmq(DataType type, long k)
        => NativeMmqAvailable && NativeMmqServes(type) && k % (type == ShaderTypes.Q8_0R ? 64 : 256) == 0
           && NativeMmqSharedBytes(128, NativeMmqRaw(type), type) <= _opt.MaxSharedMemory;

    /// <summary>
    /// True when the hand-written int8 MMA GEMM serves weights of <paramref name="type"/> on this target: one of its formats (from
    /// <see cref="NativeMmqMinRowsFor"/> rows); <c>SHARPLIGHT_NATIVE_MMQ_FORMATS</c> overrides the list.
    /// </summary>
    private static bool NativeMmqServes(DataType type)
    {
        int format = NativeMmqFormat(type);
        if (format == 0)
        {
            return false;
        }

        return DiagnosticSwitches.NativeMmqFormats is not { } only || only.Contains(format switch
        {
            8 => "q8_0",
            20 => "iq4_nl",
            23 => "iq4_xs",
            61 or 161 => "q4z_g32",
            62 => "q4z_g128",
            _ => $"q{format}_k",
        });
    }

    /// <summary>
    /// True when the hand-written int8 MMA GEMM is preferred over the f16 GEMMs for all its formats from 65 rows
    /// (<see cref="DeviceFeatures.NativeGemmInt8Preferred"/>, GeForce Ada; or forced with <c>SHARPLIGHT_NATIVE_MMQ=1</c>). Elsewhere
    /// (Blackwell) it serves Q4_K / Q5_K from 65 rows, Q8_0 from 128 for the matmuls Q8_0 takes the int8 GEMMs for anyway
    /// (<see cref="MmqLargeOnlyFormats"/>) and Q6_K from 1024 (see <see cref="NativeMmqMinRowsFor"/>) for weights of at least 4096 rows
    /// (<see cref="NativeMmqMinColumnsFor"/>).
    /// </summary>
    private bool NativeMmqPreferred => _opt.Has(DeviceFeatures.NativeGemmInt8Preferred) || DiagnosticSwitches.NativeMmq == "1";

    /// <summary>
    /// Dynamic shared memory of one stage of <c>gemm_mmq_native.cu</c>'s staged form for <paramref name="tileRows"/> tokens: the int8
    /// activation rows (144-byte stride) and their block scales, the 128 int8 weight rows and their block scale words.
    /// </summary>
    private static int NativeMmqStageBytes(int tileRows) => tileRows * 144 + tileRows * 32 + NativeMmqColumns * 144 + NativeMmqColumns * 64;

    /// <summary>
    /// Dynamic shared memory of <c>gemm_mmq_native.cu</c> for <paramref name="tileRows"/> tokens of <paramref name="type"/> weights
    /// (<c>MQN_SMEM_BYTES</c>): two stages of the staged form (Q8_0R: plus two slots of its raw block scales, 8 bytes per row), or with
    /// <paramref name="raw"/> (<c>MQN_RAW</c>) the raw ring. Q4_K / Q5_K: two activation stages (<see cref="NativeMmqRawStages"/>;
    /// swizzled 128-byte rows and their block scales), three weight stages (64 code bytes and the 16-byte head per row; Q4Z_G32: the 80 raw
    /// bytes of four blocks, Q4Z_G128: the five chunks around its block), for Q5_K two
    /// superblock slots of the 32 high-bit bytes per row, and two (d_w, m_w) tables of 4 x 128 float2. Q6_K: two stages of the activations
    /// and the 80 bytes of ql chunks per weight row, two superblock slots of 112 bytes per row (qh, scales, d) and two (d_lo, d_hi) tables.
    /// </summary>
    private int NativeMmqSharedBytes(int tileRows, bool raw, DataType type)
    {
        var (activationStages, weightStages, pairs) = NativeMmqRawStages(tileRows, raw, type);
        return NativeMmqSharedBytes(tileRows, raw, type, activationStages, weightStages, pairs);
    }

    /// <summary>
    /// <see cref="NativeMmqSharedBytes(int, bool, DataType)"/> with the raw ring's stages given. Q4Z_G32C's pair ring on an even number
    /// of weight stages takes block slots (<see cref="NativeMmqBlockSlots"/>): half as many slots of 176 bytes per row instead of stages of
    /// 112.
    /// </summary>
    private static int NativeMmqSharedBytes(int tileRows, bool raw, DataType type, int activationStages, int weightStages, bool pairs)
        => raw && type == DataType.Q6_K ? 2 * (tileRows * 128 + tileRows * 32 + NativeMmqColumns * 80) + 2 * NativeMmqColumns * 112 + 2 * NativeMmqColumns * 4 * 8
           : raw ? activationStages * (tileRows * 128 + tileRows * 32) + NativeMmqWeightRingBytes(type, weightStages, pairs)
                   + (type == DataType.Q5_K ? 2 * NativeMmqColumns * 32 : 0) + 2 * NativeMmqColumns * 4 * 8
           : 2 * NativeMmqStageBytes(tileRows) + (type == ShaderTypes.Q8_0R ? 2 * NativeMmqColumns * 8 : 0);

    /// <summary>Shared memory of the raw ring's weight stages (<c>MQN_RWSL * MQN_RWST</c>).</summary>
    private static int NativeMmqWeightRingBytes(DataType type, int weightStages, bool pairs)
        => NativeMmqBlockSlots(type, weightStages, pairs) ? weightStages / 2 * NativeMmqColumns * 176
           : weightStages * NativeMmqColumns * (type == ShaderTypes.Q4Z_G32C ? 112 : 64 + 16);

    /// <summary>
    /// True when the raw ring copies Q4Z_G32C weights into block slots (<c>MQN_WBLK</c>, #2386, docs/benchmarks/2386.md): the pair ring on an
    /// even number of weight stages copies each row's 148-byte block once per step pair (its 10 16-byte chunks into a 176-byte slot row)
    /// instead of the two 84-byte steps' 6-chunk windows (12 chunks), so 2 slots take 44 KiB on 128-column tiles and 128-row token tiles take
    /// the pair ring too (92 KiB). RTX 4090, Qwen3-8B-AWQ as group 32, dual gate / up: 64 rows 90-95 → 82 µs sustained, 2,048 rows
    /// 1,501 → 1,417 µs. Bit-identical. <c>SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_WBLK=0</c> keeps the windows.
    /// </summary>
    private static bool NativeMmqBlockSlots(DataType type, int weightStages, bool pairs)
        => pairs && type == ShaderTypes.Q4Z_G32C && weightStages % 2 == 0
           && !(DiagnosticSwitches.NativeMmqExtraMacros.TryGetValue("MQN_WBLK", out var blocks) && blocks == "0");

    /// <summary>
    /// Activation and weight stages of the raw ring (<c>MQN_RXN</c>, <c>MQN_RWN</c>) and whether its weights are copied in step pairs
    /// (<c>MQN_WPAIR</c>): 2 and 3, but 3 and 4 for Q4Z_G128 on 64-row tiles (#1959, docs/benchmarks/1959.md; 78 KiB of shared memory, so
    /// not on 128-row tiles). With 3 and 4 the weights of a step are copied three steps ahead and the top of a step waits for the copies of
    /// two steps before instead of all of them: the decode-sized blocks otherwise waited on each step's DRAM weight copies, issued one step
    /// earlier. Qwen3-8B-AWQ at 64 rows (RTX 5090, harness cycles per block): gate / up 165k → 142k, down 35.2k → 30.4k.
    /// Q4Z_G32 (#2361, docs/benchmarks/2361.md): the step-pair copies (one 160-byte window per row and pair instead of two 80-byte ones that
    /// cut the 32-byte sectors) on 2 and 4 stages, wherever they fit the shared memory (64-row tiles 68 KiB, 128-row tiles 88 KiB). RTX 4090,
    /// Qwen3.8-27B-AWQ-INT4 shapes at 64 rows, sustained µs: dual gate / up 226 → 176, down 118 → 87, in_proj 97 → 70, out 44 → 39 (from the
    /// 3 / 4 ring of #1959, which Q4Z_G32 had); 128 rows gate / up 282 → 245 (isolated), 512 / 2,048 rows unchanged. Bit-identical (only the
    /// copy schedule changes). Q4Z_G32C (#2344's compact blocks) the same: 64 rows dual gate / up 232 → 178 µs; with
    /// block slots (<see cref="NativeMmqBlockSlots"/>, #2386) 64-row tiles take 72 KiB and 128-row ones 92 KiB (the windows' 104 KiB did not fit). <c>SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RXN=2,MQN_RWN=3</c> (or 3 / 4; with <c>MQN_WPAIR=0</c> for Q4Z_G32) forces
    /// the stages; with the pair form <c>MQN_RXN=3</c> and <c>MQN_RWN</c> of 4-6 (the weights lead by <c>MQN_RWN</c> - 2 steps).
    /// Q4_K / Q5_K / Q4Z_G128 the same since #2405 (docs/benchmarks/2405.md; a pair: one superblock's 144 / 176 contiguous bytes, two
    /// 68-byte Q4Z_G128 blocks), on 2 and 4 stages wherever they fit (128-row tiles: 88 KiB, Q5_K 96 KiB with its two high-bit slots, which
    /// limit it to 4 weight stages). RTX 4090, Qwen3-8B shapes (dual gate / up [4096 → 12288] x 2, down [12288 → 4096] split 4 as the
    /// lowering takes it), sustained µs: Q4_K at 80 rows 107 → 100 / 69 → 60, 128 rows 136 → 132 / 76 → 74; Q5_K at 80 rows 138 → 124 / 78 → 71,
    /// 128 rows 162 → 157 / 85 → 81; Q4Z_G128 at 64 rows (against its 3 / 4 ring) 110 → 88 / 62 → 50 (split 3), 128 rows 127 → 120 /
    /// 74 → 75. Prompt sizes: see the benchmark. Bit-identical.
    /// Blackwell (#2404, docs/benchmarks/2404.md; RTX PRO 6000, Qwen3.8-27B-AWQ-INT4 shapes as q4z_g32c, sustained µs at 64 rows): pairs on
    /// 2 / 4 also lead there, dual gate / up 133.8 vs 144.2 for #1959's 3 / 4 ring (in_proj 65.5 vs 71.4, down 79.0 vs 83.4); pairs on
    /// 3 / 4 are level (135.1), and 3 / 5 (windows, 108 KiB) does not fit sm_120's 99 KiB for q4z_g32c (stored blocks: 140.6 vs 139.9).
    /// <paramref name="allowPairs"/> false: the ring without the pair form (the expert-grouped form's single, down form: its short reductions,
    /// 6 K steps, lost 2-5 %; its dual form takes pairs, Q4Z_G128 experts at 128 / 512 / 2,048 tokens −5 / −5 / −2 %).
    /// </summary>
    private (int Activation, int Weight, bool Pairs) NativeMmqRawStages(int tileRows, bool raw, DataType type, bool allowPairs = true)
    {
        var extra = DiagnosticSwitches.NativeMmqExtraMacros;
        if (allowPairs && raw && NativeMmqPairFormat(type) && !(extra.TryGetValue("MQN_WPAIR", out var pair) && pair == "0"))
        {
            int pairActivation = extra.TryGetValue("MQN_RXN", out var prxn) && prxn == "3" ? 3 : 2;
            // Q5_K's high-bit slots: 4 weight stages only (the weights lead by 2 steps at most).
            int pairWeight = type != DataType.Q5_K && extra.TryGetValue("MQN_RWN", out var prwn) && prwn is "5" or "6" ? int.Parse(prwn, CultureInfo.InvariantCulture) : 4;
            if (NativeMmqSharedBytes(tileRows, raw, type, pairActivation, pairWeight, pairs: true) <= _opt.MaxSharedMemory)
            {
                return (pairActivation, pairWeight, true);
            }
        }

        bool deep = raw && tileRows == 64 && (IsQ4zG32(type) || type == DataType.Q4Z_G128);
        int activation = extra.TryGetValue("MQN_RXN", out var rxn) ? (rxn == "3" ? 3 : 2) : deep ? 3 : 2;
        int weight = extra.TryGetValue("MQN_RWN", out var rwn) ? (rwn == "4" && deep ? 4 : 3) : deep ? 4 : 3;
        return (activation, weight, false);
    }

    /// <summary>
    /// True for the raw-ring formats that take the step-pair weight copies (<c>MQN_WPAIR</c>, <see cref="NativeMmqRawStages"/>): Q4Z_G32
    /// (#2361), Q4_K, Q5_K and Q4Z_G128 (#2405); not Q6_K, whose ring is its own.
    /// </summary>
    private static bool NativeMmqPairFormat(DataType type)
        => IsQ4zG32(type) || type == DataType.Q4_K || type == DataType.Q5_K || type == DataType.Q4Z_G128;

    /// <summary>
    /// Adds the raw ring's stage macros (<see cref="NativeMmqRawStages"/>) of a launch variant to <paramref name="macros"/> where they
    /// differ from the kernel's defaults.
    /// </summary>
    private void AddNativeMmqRawStages(Dictionary<string, string> macros, int tileRows, bool raw, DataType type, bool allowPairs = true)
    {
        var (activationStages, weightStages, pairs) = NativeMmqRawStages(tileRows, raw, type, allowPairs);
        macros.Remove("MQN_WPAIR");
        macros.Remove("MQN_RXN");
        macros.Remove("MQN_RWN");
        if (pairs)
        {
            macros["MQN_WPAIR"] = "2";
        }

        if (activationStages != 2)
        {
            macros["MQN_RXN"] = activationStages.ToString(CultureInfo.InvariantCulture);
        }

        if (weightStages != 3)
        {
            macros["MQN_RWN"] = weightStages.ToString(CultureInfo.InvariantCulture);
        }
    }

    /// <summary>
    /// True when the int8 MMA GEMM takes <paramref name="weights"/> (one launch's matrices) as signed codes q - z (<c>MQN_ZINT</c>, #1387):
    /// Q4Z_G32 / Q4Z_G128 whose zero points are all integer codes (<see cref="Models.WeightInfo.IntegerZero"/>: GPTQ / AWQ /
    /// compressed-tensors). The zero point then needs no minimum-term FFMA (two FFMAs per accumulator and 32-value block instead of three):
    /// RTX PRO 6000 at the 300 W cap, Qwen3.8-27B AWQ-INT4 shapes at 2,048 rows, 3-6 % less time and 5-11 % less energy per launch
    /// (docs/benchmarks/1387.md). Not bit-identical to the minimum-term form (C' = sum q_x (q - z) is exact, the old - z d s_x product was
    /// rounded). <c>SHARPLIGHT_NATIVE_MMQ_ZINT=0</c> keeps the minimum term.
    /// </summary>
    private static bool NativeMmqIntegerZero(params TensorRef[] weights)
        => DiagnosticSwitches.NativeMmqZint
           && weights.All(w => (IsQ4zG32(w.Type) || w.Type == DataType.Q4Z_G128) && w.Buffer.Weight is { IntegerZero: true });

    /// <summary>
    /// True when Q4_K / Q5_K / Q6_K launches take the raw ring (<c>MQN_RAW</c>, benchmarks §189 / §191 / §196: 10-18 % fewer cycles than
    /// the staged form on the RTX 4090, bit-identical output; §197: 21-30 % fewer for Q4_K / Q5_K on Blackwell sm_120, so no
    /// compute-capability gate), Q4Z_G32 (#1330; its 80 raw bytes per row and step fill Q4_K's weight stage) and Q4Z_G128 (#1345; the five
    /// 16-byte chunks around its 4-byte aligned 68-byte block, read at the block's offset): when its 128-token tiles fit the shared
    /// memory; <c>SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RAW=0</c> keeps the staged form.
    /// </summary>
    private bool NativeMmqRaw(DataType type)
        => (type == DataType.Q4_K || type == DataType.Q5_K || type == DataType.Q6_K || IsQ4zG32(type) || type == DataType.Q4Z_G128) && NativeMmqSharedBytes(128, raw: true, type) <= _opt.MaxSharedMemory
           && (!DiagnosticSwitches.NativeMmqExtraMacros.TryGetValue("MQN_RAW", out var raw) || raw != "0");

    /// <summary>
    /// Activation rows from which the hand-written int8 MMA GEMM serves a matmul with weights of <paramref name="type"/>: from 65 (smaller
    /// batches keep the K-quant decode GEMM, or the generated int8 GEMM for its formats; RTX 4090, µs at 33 / 48 / 64 rows against the
    /// K-quant decode GEMM: Q4_K [4096 → 12288] 94 / 72 / 63 vs 62 / 52 / 66, Q6_K [12288 → 4096] 107 / 108 / 109 vs 70 / 66 / 74; at 128
    /// rows 86 vs 156 (gemm_cm2) and 140 vs 166). Where it is not preferred (Blackwell) Q4_K / Q5_K too, since the raw ring (benchmarks
    /// §198, RTX PRO 4500: MatMulPrefill 0.56-0.87x of the f16 GEMMs at 80-192 rows, Qwen3-8B Q4_K_M prefill +22-26 % at 96 / 128 / 192
    /// tokens; the staged form's 256, RTX PRO 6000 §155, is gone) on every SM count: §223's 96 rows above 128 SMs (65 lost 3-18 % of prefill
    /// at 66-80 tokens on the RTX PRO 6000) predates the tail skip (#612), after which 65 rows wins there too (#610, benchmarks/610.md, RTX PRO 6000,
    /// Qwen3-8B / Mistral-7B Q4_K_M prefill against 96 rows: +45 / +48 % at 66 tokens, +43 / +49 % at 80, +39 / +45 % at 88; equal from 96), but Q8_0 from 128 (Qwen3.8-27B Q8_0 0.93 / 1.17 / 1.23x at 96 / 128 / 256)
    /// and Q6_K from 1024 (§198: Qwen3-8B Q4_K_M prefill with Q6_K on it from 65 rows −1..−2 % up to 512 tokens, +0.4..+1.1 % from 1024;
    /// §199: from 1024 rows, with the smaller batches lowered as with Q6_K off, ±0.2 % up to 512 and +0.9..+1.2 % at 1024-8192).
    /// Where it is preferred (Ada), Q8_0R takes it from the generated int8 GEMM's first row (<see cref="MmqMinRows"/>, 33; Q8_0 has no
    /// K-quant decode GEMM, #1449): RTX 4090, Qwen3-8B Q8_0 decode steps at 33 / 48 / 64 sequences 13.76 / 15.34 / 17.35 → 13.23 / 14.53 /
    /// 15.90 GPU ms; gpt-oss-20b's q8_0 LM head [2880 → 201088] at 64 rows 1.49 (gemm_cm2) / 1.43 ms (generated) → ~1.0 ms. Since #1689
    /// from <see cref="NativeQ8DecodeMinRows"/> (17) where the int8 GEMMs start there (<see cref="NativeQ8Decode"/>); narrower Q8_0 weights
    /// still start at <see cref="MmqMinRowsFor"/>'s 33, which bounds this from below. Q4Z_G32 there from <see cref="NativeQ4zG32PreferredMinRows"/>
    /// (49, #2361).
    /// </summary>
    private long NativeMmqMinRowsFor(DataType type)
        => DiagnosticSwitches.NativeMmqMinRows ?? (NativeMmqPreferred
                ? (type == ShaderTypes.Q8_0R ? Math.Min(MmqMinRows, NativeQ8DecodeMinRows) : IsQ4zG32(type) && DiagnosticSwitches.NativeKQuantQ4z ? NativeQ4zG32PreferredMinRows : 65)
            : type == ShaderTypes.Q8_0R ? 128 : type == DataType.Q6_K ? 1024
            : (IsQ4zG32(type) || type == DataType.Q4Z_G128) && DiagnosticSwitches.NativeKQuantQ4z ? NativeQ4zMinRows
            : 65);

    /// <summary>
    /// First rows of Q4Z_G32 and Q4Z_G128 weights (AWQ / GPTQ / compressed-tensors int4, groups of 32 and 128) on the hand-written int8 MMA GEMM where it is not preferred
    /// (Blackwell; #1652, docs/benchmarks/1652.md): the K-quant decode GEMM (<c>gemm_kq_native.cu</c> <c>KQ_FMT</c> 61) takes 9-32 rows on its
    /// 16- and 32-row tiles (<see cref="NativeKQuantMaxRowsFor"/>), its 48- and 64-row tiles lose to the int8 GEMM. RTX PRO 6000,
    /// Qwen3.8-27B-AWQ-INT4 decode step wall ms, K-quant GEMM against int8 GEMM for every Q4Z_G32 product: 32 rows 26.5-27.1 vs 28.0-28.2,
    /// 36 28.6-31.0 vs 30.2-30.6, 40 31.8-32.5 vs 31.6-31.9, 48 35.1 vs 34.3, 64 43.8 vs 40.6 (split-K gemm_cm2 before: 56.1).
    /// Q4Z_G128 (AWQ / GPTQ group 128) the same since #1943: its K-quant GEMM's 64-row tiles lost alike (RTX 5090, Qwen3-8B-AWQ decode step
    /// wall ms, K-quant GEMM against int8 GEMM: 40 rows 12.93 vs 12.72, 64 rows 18.76 vs 17.55; benchmarks/1943.md).
    /// <c>SHARPLIGHT_NATIVE_KQ_Q4Z=0</c> restores the old rows (65).
    /// </summary>
    private const long NativeQ4zMinRows = 33;

    /// <summary>
    /// First rows of Q4Z_G32 weights on the hand-written int8 MMA GEMM where it is preferred (GeForce Ada; #2361, docs/benchmarks/2361.md):
    /// from the rows the K-quant decode GEMM takes on 64-row tiles, since the int8 GEMM's step-pair weight copies
    /// (<see cref="NativeMmqRawStages"/>). RTX 4090, Qwen3.8-27B-AWQ-INT4 shapes, sustained µs, K-quant GEMM against int8 GEMM (gate / up dual,
    /// down, in_proj, out): 33 rows 162.5 / 102.7 / 65.4 / 37.8 vs 169.3 / 88.4 / 70.5 / 36.8, 48 rows 170.8 / 103.5 / 69.0 / 38.1 vs
    /// 170.6 / 89.4 / 70.7 / 39.9 (even, before the int8 GEMM's activation quantization), 64 rows 207 / 134 / 87 / 49 vs 176 / 87 / 70 / 39;
    /// the compact Q4Z_G32C blocks (#2344) alike (64 rows 217 / 136 / 89 / 50 vs 178 / 89 / 73 / 39).
    /// </summary>
    private const long NativeQ4zG32PreferredMinRows = 49;

    /// <summary>
    /// Output columns (weight rows N) from which the int8 GEMMs serve a matmul with weights of <paramref name="type"/> because the
    /// hand-written int8 MMA GEMM serves them (<see cref="NativeMmqByDefault"/>): Q6_K from 4096 where that GEMM is not preferred
    /// (Blackwell; benchmarks §200: Qwen3-8B's attn_v [4096 → 1024] took 3.79 ms + 0.82 ms quantize_q8_1 on it at 2048 tokens against
    /// 3.04 ms gemm_cm2 split-K + 0.92 ms to_f16; narrower Q6_K weights lower as with Q6_K off), every width otherwise;
    /// <c>SHARPLIGHT_NATIVE_MMQ_Q6K_MIN_N=n</c> overrides the Q6_K bound (0: every width, the §199 rule).
    /// </summary>
    private long NativeMmqMinColumnsFor(DataType type)
        => type != DataType.Q6_K || NativeMmqPreferred ? 0 : DiagnosticSwitches.NativeMmqQ6KMinColumns ?? 4096;

    /// <summary>
    /// Token rows of the hand-written int8 MMA GEMM's tile for <paramref name="rows"/> rows of a grid of <paramref name="columns"/> column
    /// tiles over <paramref name="steps"/> 128-value K steps: 64 up to 64 rows, else 128, but for short reductions (at most
    /// <see cref="NativeMmqShortTileMaxSteps"/> steps) the height of the lower <see cref="NativeMmqTileCost"/> (128 on a tie, #1718), and so
    /// at any K for an integer product (<paramref name="integer"/>, <see cref="IntegerProductMmq(Node, MatMulPlan)"/>) whose 128-row grid is
    /// under one wave (fewer column x token tiles than SMs, #1728): the long-K down projections of int8 encoders at batch 1 run 12-24
    /// blocks there. RTX 4090, dynamic int8 ONNX files, µs on 128 vs 64-row tiles (each with its K split): ViT-B/16 [3072 → 768] at 197
    /// rows 37.6 vs 22.2, DINOv2-L [4096 → 1024] at 257 rows 43.7 vs 25.3; at 1,576 rows (the model's 128) 56.0 vs 58.8, at 2,056 rows
    /// (136 tiles, a full wave, where the model alone would pick 64) 92.6 vs 109 (docs/benchmarks/1728.md). The Q8_0 LLM GEMMs keep the K bound.
    /// <c>SHARPLIGHT_NATIVE_MMQ_BM=64|128</c> forces one. The last token tile of a batch skips the copies and MMAs of its rows past the
    /// batch (<c>MQN_SKIP</c>, #612), so a part-filled 128-row tile costs less than a full one: 129-192 rows no longer take three 64-row
    /// tiles (#461's rule; benchmarks §298, RTX PRO 4500, Qwen3-8B / Mistral-7B Q4_K_M prefill against that rule +4 / +4 %, +5 / +6 %,
    /// +7 / +8 %, +9 / +9 % at 144 / 160 / 176 / 192 tokens; against main before #612 +15 % at 144, +4-5 % at 224, +23-33 % at 66-80).
    /// The 188-SM RTX PRO 6000 agrees (#610, benchmarks/610.md): 64-row tiles everywhere against this rule, Qwen3-8B / Mistral-7B Q4_K_M
    /// prefill best of 3: −7 / −7 % at 66 tokens, −3 / −9 % at 88, −3 / −4 % at 144, −3 / −2 % at 192, −7 / −8 % at 224.
    /// </summary>
    private int NativeMmqTileRows(long rows, long columns, long steps, bool integer = false)
    {
        if (DiagnosticSwitches.NativeMmqTileRows is { } forced)
        {
            return forced;
        }

        if (rows <= 64)
        {
            return 64;
        }

        bool weigh = steps <= NativeMmqShortTileMaxSteps || (integer && columns * Grid.Div(rows, 128) < Math.Max(1, _opt.ComputeUnits));
        return weigh && NativeMmqTileCost(64, rows, columns, steps) < NativeMmqTileCost(128, rows, columns, steps) ? 64 : 128;
    }

    /// <summary>
    /// Most K steps (K = 1024) for which <see cref="NativeMmqTileRows(long, long, long, bool)"/> weighs 64-row tiles above 64 rows: the encoder
    /// shapes <see cref="NativeMmqTileCost"/> is fitted to. Longer reductions (LLM prompt GEMMs, which split K to fill the SMs) keep
    /// 128-row tiles, unmeasured against 64, except integer products under one wave (#1728).
    /// </summary>
    private const long NativeMmqShortTileMaxSteps = 8;

    /// <summary>
    /// Modelled time (µs, RTX 5090) of the hand-written int8 MMA GEMM on <paramref name="tileRows"/>-row tiles for <paramref name="rows"/>
    /// rows of <paramref name="columns"/> column tiles over <paramref name="steps"/> K steps: waves of one block per SM (with the grid's K
    /// split, <see cref="NativeMmqGridSplit"/>) times a block's time, a fixed part (12 / 8 µs for 128 / 64 rows: prologue, epilogue store)
    /// plus 1 / 0.5 µs per K step, plus 4 µs with a K split (the partial slices and the last block's sum). Short blocks are mostly the
    /// fixed part, so the K split hardly helps them and grids under a wave finish sooner on half-height tiles (#1718). Fitted to the
    /// static int8 QDQ encoders' GEMMs (ViT-B/16, K = 768; DINOv2-L, K = 1024; OnnxBench --profile, launch minimum), µs on 128 vs 64-row
    /// tiles, every choice the model's but the tie: ViT-B/16 [768 → 768] / [768 → 3072] / [768 → 2304] at 197 rows 18.0 / 18.0 / 15.7 vs
    /// 11.0 / 11.1 / 9.8; at 1,576 rows 18.7 vs 15.3 / 38.9 vs 47.3 / 32.7 vs 33.1 (modelled 36 vs 33); at 6,304 rows 50.8 vs 53.8 /
    /// 128 vs 162 / 91 vs 118; DINOv2-L [1024 → 1024] / [1024 → 3072] / [1024 → 4096] at 257 rows 19.0 / 20.7 (split 2; unsplit 19.7) /
    /// 21.3 vs 11.7 / 12.2 / 14.7, at 2,056 rows 19.7 vs 24.3 / - / 76.0 vs 77.1, at 8,224 rows 65.8 vs 72.0 / 177 vs 204 / 246 vs 276.
    /// </summary>
    private double NativeMmqTileCost(int tileRows, long rows, long columns, long steps)
    {
        long sms = Math.Max(1, _opt.ComputeUnits);
        long tiles = columns * Grid.Div(rows, tileRows);
        int split = NativeMmqGridSplit(tiles, steps);
        double block = tileRows == 64 ? 8 + 0.5 * Grid.Div(steps, split) : 12 + Grid.Div(steps, split);
        return Grid.Div(tiles * split, sms) * (block + (split > 1 ? 4 : 0));
    }

    /// <summary>
    /// <see cref="NativeMmqTileRows(long, long, long, bool)"/> by row count for a grid of <paramref name="columns"/> column tiles over
    /// [*, <paramref name="k"/>] weights (<paramref name="integer"/>: an integer product).
    /// </summary>
    private Func<long, int> NativeMmqTileRowsOf(long columns, long k, bool integer = false)
    {
        long steps = Grid.Div(k, 128);
        return rows => NativeMmqTileRows(rows, columns, steps, integer);
    }

    /// <summary>
    /// The column tiles of the grid <paramref name="matmul"/> of <paramref name="n"/> weight rows runs in: its q / k / v group's when it
    /// can take the multi-output form (<see cref="NativeMmqGroupWidths"/>; the members' own launches choose their tiles as that form does),
    /// else its own.
    /// </summary>
    private long NativeMmqGridColumns(Node? matmul, long n)
        => matmul is not null && NativeMmqGroupWidths(matmul) is { } widths ? widths.Sum(w => Grid.Div(w, NativeMmqColumns)) : Grid.Div(n, NativeMmqColumns);

    /// <summary>
    /// <c>MQN_SKIP</c> of a launch variant: 1 (skip the rows past the batch in its last token tile) unless every token tile of the row
    /// counts it serves is full (<paramref name="full"/>): those take the kernel without the per-warp fragment dispatch, which cost up to
    /// 1.5 % of the full tiles in the model (gate / up of Qwen3-8B at 128 rows: 194.6 → 197.5 µs). <c>SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_SKIP=0|1</c> forces one.
    /// </summary>
    private static int NativeMmqSkip(bool full) => full ? 0 : 1;

    /// <summary>
    /// K split of the hand-written int8 MMA GEMM for <paramref name="tiles"/> blocks of <paramref name="steps"/> 128-value K steps (one
    /// block per SM): grids of at most half the SMs split to fill them (up to 4 ways, at least 4 steps per split).
    /// </summary>
    private int NativeMmqSplit(long tiles, long steps)
    {
        return DiagnosticSwitches.NativeMmqSplit ?? NativeMmqGridSplit(tiles, steps);
    }

    /// <summary><see cref="NativeMmqSplit"/> without <c>SHARPLIGHT_NATIVE_MMQ_SPLIT</c>.</summary>
    private int NativeMmqGridSplit(long tiles, long steps)
    {
        long sms = Math.Max(1, _opt.ComputeUnits);
        int split = tiles * 2 <= sms ? (int)Math.Min(4, sms / tiles) : 1;
        return (int)Math.Max(1, Math.Min(split, steps / 4));
    }

    /// <summary>
    /// Emits the hand-written int8 MMA GEMM of a planned matmul for the batches of <paramref name="minRows"/> to <paramref name="rowsMax"/>
    /// rows, reading the q8_1 activations <paramref name="quantized"/> (see <see cref="EmitQuantizedGemm"/>).
    /// </summary>
    /// <remarks>
    /// With <paramref name="epilogue"/> (<see cref="NativeMmqEpilogueSource"/>, never for a q / k / v group member) the store writes the
    /// fused group's output instead of the product.
    /// </remarks>
    private void EmitNativeMmq(MatMulPlan p, TensorRef quantized, long minRows, long rowsMax, NativeMmqEpilogueCode? epilogue = null)
    {
        var tileRows = NativeMmqTileRowsOf(NativeMmqGridColumns(p.Node, p.N), p.K, IntegerProductMmq(p.Node, p));
        // MQN_YSPLIT_H (#2429): with f16 K / V copies of column members, a form beside it that skips their f32 rows once every reader took
        // the copies (MQN_YSPLIT_HO).
        var halfOnly = epilogue is { HalfCopies.Length: > 0 }
            ? (epilogue.Source + string.Create(CultureInfo.InvariantCulture, $"#define MQN_YSPLIT_HO {epilogue.HalfMask}\n"), (Func<bool>)(() => epilogue.HalfOnly))
            : ((string, Func<bool>)?)null;
        var (variants, scratch, arrivals) = NativeMmqVariants(p.W.Type, p.N, p.K, minRows, rowsMax, p.RowCount, epilogue?.Source ?? "", dual: false, q8Only: null,
            y8From: long.MaxValue, NativeMmqIntegerZero(p.W), tileRows, NativeMmqSplitOf(p.Node, p.N, p.K, tileRows), ReachableRowCounts(p, minRows, rowsMax),
            halfOnly, pieces: NativeMmqGroupWidths(p.Node) is null);
        if (epilogue is not null)
        {
            // MQN_YSPLIT (#1710): the column members' outputs (y, y_1, y_2) instead of one output, then their f16 copies (yh_0 .. yh_2, #2429).
            TensorRef[] writes = epilogue.Writes;
            Emit($"{MatMulLabel(p)}{epilogue.Label} native mmq", [p.Node, .. epilogue.Group], variants,
                [Pointer(quantized), Pointer(p.W), .. writes.Select(o => Pointer(o)), Pointer(scratch), Pointer(arrivals), .. epilogue.Args.Select(a => Pointer(a)),
                    TokenArg(p.X, p.RowsPerLead), .. epilogue.Scalars],
                [quantized, p.W, .. epilogue.Args], [.. writes, scratch, arrivals]);
            return;
        }

        // A member of a q / k / v group leaves the batches the group's multi-output form serves to it (emitted after the last member).
        if (DiagnosticSwitches.NativeMmqMulti is not ("0" or "own") && p.RowsPerLead == 1 && DenseRowsOf(p.Y, p.N)
            && _multiGemmOf.TryGetValue(p.Node, out var group) && NativeMmqGroupWidths(p.Node) is not null)
        {
            var range = TallCondition(minRows, p.RowCount);
            var rows = p.RowCount;
            if (group.MmqParts.TryAdd(p.Node, new MultiGemmTallPart(quantized, p.W, p.Y, null, null, p.RowCount, minRows, rowsMax,
                    b => range(b) && rows(b) <= rowsMax, TokenArg(p.X, p.RowsPerLead))))
            {
                variants = Unless(variants, b => !(group.MmqServes?.Invoke(b) ?? false));
            }
        }

        Emit($"{MatMulLabel(p)} native mmq", [p.Node], variants,
            [Pointer(quantized), Pointer(p.W), Pointer(p.Y), Pointer(scratch), Pointer(arrivals), TokenArg(p.X, p.RowsPerLead)],
            [quantized, p.W], [p.Y, scratch, arrivals]);
    }

    /// <summary>
    /// Token rows of the routing tiles of the expert-grouped int8 MMA GEMM (<c>gemm_mmq_native.cu</c> <c>MQN_MOE</c>, #1455), the dense
    /// form's 128-row tile. RTX 4090, Qwen3-30B-A3B expert shapes (bench/s1455_moe, uniform routing, µs against gemm_moe_native's 64-row
    /// tiles): gate / up at 2,048 tokens 611 (64-row tiles) / 547 (128) vs 860, down 409 / 362 vs 458.
    /// </summary>
    private const int NativeMmqMoeTileRows = 128;

    /// <summary>
    /// Average routed rows per expert from which the expert-grouped int8 MMA GEMM serves Q4Z_G128 expert products
    /// (<c>SHARPLIGHT_NATIVE_MOE_INT8_MIN_ROWS</c>). RTX 4090, Qwen3-30B-A3B expert shapes (bench/s1455_moe, gate / up + down µs against
    /// gemm_moe_native): 512 tokens (32 per expert) 348 + 203 vs 357 + 208, 1,024 tokens 371 + 236 vs 524 + 281.
    /// </summary>
    private const long NativeMmqMoeMinItemsPerExpert = 32;

    /// <summary>
    /// True when the expert product <paramref name="n"/> of <paramref name="type"/> weights (K = <paramref name="k"/>) can run on the expert-grouped
    /// int8 MMA GEMM at prompt sizes (#1455): Q4Z_G128 experts (inside the hand-written grouped GEMM's batches), Q4_K / Q5_K / Q4Z_G32 experts
    /// (#1580) and Q6_K experts (#1641; inside gemm_cm2's), which the int8 GEMM serves at this K (raw ring), x quantized to q8_1 rows per
    /// token or per (token, slot) item (<paramref name="rowsPerLead"/> 1 or <paramref name="slots"/>), where reduced-precision activations
    /// are allowed; by default where the int8 GEMM is preferred (GeForce Ada: f16 MMAs with f32 accumulation at half rate) and also on the
    /// other GPUs with the int8 GEMM (<see cref="NativeMmqMoePreferred"/>, Blackwell 12.x),
    /// <c>SHARPLIGHT_NATIVE_MOE_INT8</c> overrides.
    /// </summary>
    private bool UseNativeMmqMoe(Node n, DataType type, long k, long rowsPerLead, long slots)
        => (type == DataType.Q4Z_G128 || type == DataType.Q4_K || type == DataType.Q5_K || type == DataType.Q6_K || type == DataType.Q4Z_G32)
           && (DiagnosticSwitches.NativeMoeInt8 ?? (NativeMmqPreferred || NativeMmqMoePreferred)) && UseNativeMmq(type, k) && NativeMmqRaw(type)
           && QuantizedActivationsAllowed(n) && (rowsPerLead == 1 || rowsPerLead == slots);

    /// <summary>
    /// Expert products take the expert-grouped int8 MMA GEMM on every GPU with the int8 GEMM (Blackwell 12.x), not only where the int8 GEMM is preferred for
    /// every format: Q4Z_G128 experts instead of gemm_moe_native's
    /// f16 MMAs (from <see cref="NativeMmqMoeMinItemsPerExpert"/> items per expert, #1581), Q4_K / Q5_K / Q6_K / Q4Z_G32 experts instead of
    /// gemm_cm2 (#1684; RTX 5090, Qwen3.8-35B-A3B Q4_K_M prefill at 40 / 128 / 512 / 2,048 / 8,192 tokens 9.4 / 15.4 / 25.3 / 65.5 / 283 ms
    /// vs 13.3 / 20.7 / 33.8 / 88.9 / 378, +33-41 %; batched decode from 33 sequences 22-24 % less GPU time per step; benchmarks/1684.md).
    /// #1581: RTX 5090, Qwen3-30B-A3B expert shapes (bench/s1455_moe, uniform routing, gate / up + down µs, int8 on 128-row tiles vs
    /// gemm_moe_native on 64-row tiles): 256 tokens (16 per expert) 213 + 121 vs 201 + 107, 512 tokens 219 + 129 vs
    /// 232 + 125, 2,048 tokens 369 + 231 vs 588 + 313; prefill of Qwen3-30B-A3B-GPTQ-Int4 in benchmarks/1581.md. #2772: on the full-rate RTX PRO 6000 too (its f16 MMAs with f32 accumulation
    /// at full rate, int8 at twice that): Qwen4-35B-A3B 2,048-row prompt step (BatchBench, GPU min ms) W4A16 (Q4Z_G32 experts) 123.9 → 101.2,
    /// Q4_K_M 135.8 → 115.7 (docs/benchmarks/2772.md); before, only GPUs with half-rate f32 accumulation (GeForce) took it.
    /// </summary>
    private bool NativeMmqMoePreferred => _opt.Has(DeviceFeatures.NativeGemmInt8);

    /// <summary>
    /// Average routed rows per expert from which the expert-grouped int8 MMA GEMM serves expert products without a hand-written grouped
    /// GEMM (Q4_K / Q5_K / Q4Z_G32, #1580; Q6_K, #1641), where it replaces gemm_cm2 (f16 MMAs after dequantizing): 0, so every batch above the
    /// per-item matvec and the skinny GEMM. RTX 4090, Qwen3.6-35B-A3B UD-Q4_K_M (256 experts, 8 slots), prefill ms against gemm_cm2 at
    /// 40 / 48 / 64 / 128 / 256 tokens (1.25-8 items per expert): 15.1 / 17.5 / 16.3 / 21.5 / 25.9 vs 24.6 / 23.4 / 24.7 / 31.8 / 38.7.
    /// </summary>
    private const long NativeMmqMoeCm2MinItemsPerExpert = 0;

    /// <summary>
    /// Routed items from which the expert-grouped int8 MMA GEMM serves a step of <paramref name="experts"/> experts: <see cref="NativeMmqMoeMinItemsPerExpert"/>
    /// against the hand-written grouped GEMM (<paramref name="native"/>), else <see cref="NativeMmqMoeCm2MinItemsPerExpert"/>.
    /// </summary>
    private static long NativeMmqMoeMinItems(long experts, bool native)
        => (DiagnosticSwitches.NativeMoeInt8MinRows ?? (native ? NativeMmqMoeMinItemsPerExpert : NativeMmqMoeCm2MinItemsPerExpert)) * experts;

    /// <summary>
    /// The first routed item count from which the expert product <paramref name="n"/> of <paramref name="w"/> ([E, N, K] experts,
    /// <paramref name="slots"/> slots, x as <paramref name="rowsPerLead"/> rows per token) runs on the expert-grouped int8 MMA GEMM, or null
    /// when it never does (format, target, grouped GEMM forms; the launches may still leave it when the epilogue has no CUDA form). Q4Z_G128
    /// experts take it inside the hand-written grouped GEMM's batches (#1455), Q4_K / Q5_K / Q6_K / Q4Z_G32 experts inside gemm_cm2's, above the
    /// per-item matvec and the skinny GEMM (#1580). Not with the wide skinny tiles or a forced tile height (<c>SHARPLIGHT_MOE_TILE</c>).
    /// </summary>
    private long? NativeMmqMoeFirstItems(Node n, TensorRef w, long rowsPerLead, long slots)
    {
        long experts = w.Shape[0], outputs = w.Shape[1], k = w.Shape[2];
        bool gemm2 = MoeTensorCoreGemm(w, k) && DiagnosticSwitches.MoeGemm2 && !SmallFragments;
        bool native = gemm2 && UseNativeMoeGemm(w, k, outputs);
        if (!(native || (gemm2 && !Q4zMoe(w.Type))) || DiagnosticSwitches.MoeTile != 0
            || w.ByteOffset % (w.Type == DataType.Q6_K ? 2 : 16) != 0 || !UseNativeMmqMoe(n, w.Type, k, rowsPerLead, slots))
        {
            return null;
        }

        long nativeMinItems = NativeMoeMinItems(experts, Q4zMoe(w.Type));
        long skinnyItems = native ? Math.Min(MoeSkinnyItems(n, w, k, slots), nativeMinItems - 1) : MoeSkinnyItems(n, w, k, slots);
        if (skinnyItems > 0 && MoeWideTiles(w, k) is not null)
        {
            return null;
        }

        long mv = MoeMatvecMaxItems(n, w, slots);
        return Math.Max(Math.Max(NativeMmqMoeMinItems(experts, native), mv + 1), native ? nativeMinItems : skinnyItems + 1);
    }

    /// <summary>
    /// True when the expert-grouped int8 MMA GEMM takes the batches of the expert product <paramref name="n"/> of <paramref name="w"/>
    /// (K = <paramref name="k"/>, <paramref name="slots"/> slots) that the skinny GEMM's staged path would serve (#1642): formats without a
    /// hand-written grouped GEMM (Q4_K / Q5_K / Q6_K / Q4Z_G32) where <see cref="NativeMmqMoeFirstItems"/> serves gemm_cm2's batches. The int8
    /// GEMM then starts right above the per-item matvec. RTX 4090, ms per decode step (BatchBench, GPU min, skinny → int8): OLMoE Q4_K_M
    /// (64 experts) at 6 / 8 sequences (0.75 / 1 items per expert) 3.33 → 3.09 / 3.69 → 3.37; Qwen3-30B-A3B Q4_K_M (128 experts) at 6 / 8 /
    /// 12 / 16 sequences (0.375-1 per expert) 8.07 → 7.45 / 8.50 → 7.80 / 10.33 → 9.22 / 11.50 → 10.08, and the per-item matvec, which then
    /// reaches past a quarter of the expert count (<see cref="IntDotPerItemMaxItems"/>; up to 80 items since #1658, <see cref="IntDotBeforeInt8Items"/>),
    /// below both: OLMoE at 3 / 4 sequences 2.46 → 1.86 / 2.77 → 2.12, Qwen3-30B-A3B at 6 / 8 sequences 8.07 → 6.40 / 8.50 → 7.32 (benchmarks/1642.md).
    /// Only where the int8 GEMM is preferred (GeForce Ada) or forced (<c>SHARPLIGHT_NATIVE_MOE_INT8=1</c>): on Blackwell 12.x, where
    /// <see cref="NativeMmqMoePreferred"/> puts these experts on the int8 GEMM only above the staged skinny GEMM's one item per
    /// expert (#1684), the skinny GEMM wins at 0.5-0.75 items per expert. RTX 5090, Qwen3.8-35B-A3B Q4_K_M (256 experts, 8 slots), BatchBench GPU
    /// min ms, skinny (and a quarter-count matvec) → int8 from the matvec's 128 items: 16 / 17 / 20 / 24 sequences 6.82 / 6.99 / 7.70 / 8.49 →
    /// 6.88 / 7.39 / 7.99 / 8.54, 32 sequences (1 per expert) 10.08 → 9.72 (benchmarks/1684.md).
    /// </summary>
    private bool NativeMmqMoeReplacesStagedSkinny(Node n, TensorRef w, long k, long slots)
        => (NativeMmqPreferred || DiagnosticSwitches.NativeMoeInt8 == true)
           && !UseDirectSkinny(w.Type, half: true, 1, k) && !Q4zMoe(w.Type) && !UseNativeMoeGemm(w, k, w.Shape[1]) && DiagnosticSwitches.MoeTile == 0
           && w.ByteOffset % (w.Type == DataType.Q6_K ? 2 : 16) == 0 && UseNativeMmqMoe(n, w.Type, k, n.Inputs[0].Shape.Rank == 3 ? slots : 1, slots);

    /// <summary>
    /// The q8_1 rows of x (<paramref name="rowsPerLead"/> rows per token: 1, or one per (token, slot) item) that the expert-grouped int8 MMA
    /// GEMM reads for the batches of at least <paramref name="minItems"/> items of <paramref name="slots"/> slots, or null when no batch
    /// reaches it or the rows are not 16-byte aligned.
    /// </summary>
    private TensorRef? NativeMmqMoeActivations(string label, Node n, TensorRef x, long xStride, long rowsPerLead, long slots, long k, long minItems)
    {
        long rowsMax = x.Shape[0] * rowsPerLead;
        long minRows = rowsPerLead == 1 ? (minItems + slots - 1) / slots : minItems;
        if (rowsMax < minRows)
        {
            return null;
        }

        var quantized = QuantizedActivations(label, [n], n.Inputs[0], x, xStride, rowsPerLead, k, minRows, rowsMax);
        return quantized.ByteOffset % 16 == 0 ? quantized : null;
    }

    /// <summary>
    /// Emits the expert-grouped int8 MMA GEMM (<c>gemm_mmq_native.cu</c> <c>MQN_MOE</c>, #1455) over <paramref name="w"/> for the batches
    /// where <paramref name="serves"/> holds, on <see cref="NativeMmqMoeTileRows"/>-row routing tiles (<paramref name="tiles"/> of them):
    /// the tile rows read the q8_1 rows <paramref name="quantized"/> (<see cref="NativeMmqMoeActivations"/>; one per item with
    /// <paramref name="perItem"/>, else one per token: row item / S),
    /// <paramref name="outputs"/> outputs per item (<paramref name="dual"/>: of both matrices, through <c>NM_EPI2</c>) with the CUDA
    /// <paramref name="epilogue"/> of <c>gemm_moe_native.cu</c> (<c>NM_EPI2</c> / <c>NM_EPI1</c> over <c>NM_EPI_FIELDS</c>; empty for none).
    /// <paramref name="args"/> / <paramref name="reads"/> follow x as for <c>gemm_moe_native.cu</c> (weights, scratch, y, tables, T);
    /// <paramref name="moeMacros"/> holds the grouped GEMM's ROW_BYTES, EXPERT_BYTES, MAXTILES and S. With <paramref name="q8Only"/> (dual form:
    /// the args hold the q8_1 rows per item after y, <see cref="ProducerQ8Copy"/>) the store also writes the q8_1 rows (<c>MQN_Y8</c>),
    /// without the f32 rows while q8Only holds.
    /// </summary>
    private void EmitNativeMmqMoe(string label, Node[] nodes, TensorRef quantized, bool perItem, TensorRef w, long outputs, bool dual, string epilogue,
        Dictionary<string, string> moeMacros, KernelArg[] args, TensorRef[] reads, TensorRef[] outs, Func<Bindings, bool> serves, Func<Bindings, uint> tiles,
        Func<bool>? q8Only = null)
    {
        long k = w.Shape[2];
        var macros = Macros(("K", k), ("N", outputs), ("Y_STRIDE", outputs), ("MQN_FMT", NativeMmqFormat(w.Type)), ("MQN_BM", NativeMmqMoeTileRows),
            ("MQN_DUAL", dual ? 1 : 0), ("MQN_MOE", 1), ("MQN_X_DIV", perItem ? "1" : moeMacros["S"]), ("MQN_SKIP", 1));
        if (NativeMmqIntegerZero(w))
        {
            macros["MQN_ZINT"] = "1";
        }
        foreach (string name in (string[])["ROW_BYTES", "EXPERT_BYTES", "MAXTILES", "S"])
        {
            macros[name] = moeMacros[name];
        }

        foreach (var (name, value) in DiagnosticSwitches.NativeMmqExtraMacros)
        {
            macros[name] = value;
        }

        macros["MQN_RAW"] = "1";
        long columns = Grid.Div(dual ? 2 * outputs : outputs, NativeMmqColumns);
        // The step-pair copies for the dual form only (#2405, NativeMmqRawStages).
        AddNativeMmqRawStages(macros, NativeMmqMoeTileRows, raw: true, w.Type, allowPairs: dual);
        var (moeActivationStages, moeWeightStages, moePairs) = NativeMmqRawStages(NativeMmqMoeTileRows, raw: true, w.Type, allowPairs: dual);
        int moeSharedBytes = NativeMmqSharedBytes(NativeMmqMoeTileRows, raw: true, w.Type, moeActivationStages, moeWeightStages, pairs: moePairs);
        KernelVariant Variant(int y8, Func<Bindings, bool> pick)
        {
            var kernel = _compiler.CompileCuda("gemm_mmq_native.cu", epilogue, "gemm_mmq_native", NativeMmqThreads, moeSharedBytes,
                _opt.Target, new Dictionary<string, string>(macros) { ["MQN_Y8"] = y8.ToString(CultureInfo.InvariantCulture) }, _opt.Cache, null, _opt.Compile.CancellationToken);
            return new KernelVariant(pick, kernel, b => new Grid((uint)columns, tiles(b)));
        }

        Emit(label + (q8Only is null ? " native mmq" : " native mmq +q8"), nodes,
            q8Only is null ? [Variant(0, serves)] : [Variant(1, b => serves(b) && !q8Only()), Variant(2, b => serves(b) && q8Only())],
            [Pointer(quantized), .. args], [quantized, .. reads], outs);
    }

    /// <summary>
    /// The first routed item count from which an expert product of the segment reads <paramref name="value"/> (rows of <paramref name="k"/>
    /// values per item) on the expert-grouped int8 MMA GEMM (a MatMulId with experts of that K, <see cref="NativeMmqMoeFirstItems"/>),
    /// or null when none does: the dual gate / up form then writes the down projection's q8_1 rows.
    /// </summary>
    private long? NativeMmqMoeReaderMinItems(Value value, long k)
    {
        foreach (var node in _seg.Nodes)
        {
            if (node.Op.Name != "MatMulId" || RootOf(node.Inputs[0]) != value || node.Inputs[1].Shape.Rank != 3 || node.Inputs[1].Shape[2].IsSymbolic
                || node.Inputs[1].Shape[2].Fixed != k)
            {
                continue;
            }

            var w = node.Inputs[1];
            var weights = _refs.TryGetValue(w, out var stored) ? stored : w.Kind == ValueKind.Weight ? Ref(w) : (TensorRef?)null;
            long slots = node.Inputs[2].Shape[1].Fixed;
            if (weights is not null && NativeMmqMoeFirstItems(node, weights, node.Inputs[0].Shape.Rank == 3 ? slots : 1, slots) is { } first)
            {
                return first;
            }
        }

        return null;
    }

    /// <summary>True when the hand-written int8 MMA GEMM can read <paramref name="w"/> (its rows' alignment) and the q8_1 rows of <paramref name="quantized"/>.</summary>
    private static bool NativeMmqAligned(TensorRef w, TensorRef quantized)
        => quantized.ByteOffset % 16 == 0 && (w.Type == DataType.Q6_K ? w.ByteOffset % 2 == 0 : w.ByteOffset % 16 == 0);

    /// <summary>
    /// The dual gate / up form of the hand-written int8 MMA GEMM for two matmuls sharing x whose products feed one elementwise group
    /// (<paramref name="epilogue"/>, the group's CUDA form from <see cref="DualEpilogueCudaSource"/>): one launch over the interleaved
    /// rows of both matrices, the group applied in its store, for the batches from <see cref="MmqMinRows"/> rows above
    /// <paramref name="fusedBelow"/> where the separate matmuls take the int8 GEMM (instead of two GEMM launches and the elementwise
    /// launch). Where a following int8 GEMM reads the group's <paramref name="output"/> as x, the store also writes its q8_1 rows
    /// (<see cref="ProducerQ8Copy"/>), and only those when every reader takes them for the rows served. Returns the row counts it
    /// serves, or null when it does not apply.
    /// </summary>
    private Func<long, bool>? EmitNativeMmqDualGemm(string label, Node[] nodes, Value source, TensorRef x, long xStride, long rowsPerLead,
        TensorRef weightA, TensorRef weightB, TensorRef y, long n, long k, string? epilogue, long fusedBelow, Value output)
    {
        if (!DiagnosticSwitches.NativeMmqDual || epilogue is null || weightA.Type != weightB.Type || rowsPerLead != 1 || !y.IsDense
            || !UseMmq(weightA.Type, n, k) || !UseNativeMmq(weightA.Type, k) || !QuantizedActivationsAllowed(nodes[0]))
        {
            return null;
        }

        long minRows = Math.Max(Math.Max(MmqMinRowsFor(weightA.Type, n, k), NativeMmqMinRowsFor(weightA.Type)), fusedBelow + 1);
        long rowsMax = x.Shape[0];
        if (rowsMax < minRows)
        {
            return null;
        }

        var quantized = QuantizedActivations(label, nodes, source, x, xStride, rowsPerLead, k, minRows, rowsMax, ActivationCode.Q8_1);
        if (!NativeMmqAligned(weightA, quantized) || !NativeMmqAligned(weightB, quantized))
        {
            return null;
        }

        var tx = x;
        Func<Bindings, long> rowsOf = b => Rows(b, tx);
        Func<long, bool> serves = r => r >= minRows && r <= rowsMax;
        // The q8_1 rows of the product for the next int8 GEMM (the down projection after gate / up): written in the store instead of
        // that GEMM's quantize_q8_1 launch over y (Qwen3-8B at 2048 rows: 131 µs per layer); without f32 rows once every reader
        // of the product takes them (decided after lowering: ReadersUseCopy).
        // Written from the first row count an int8 GEMM reads them at (the down projection's MmqMinRowsFor, which may lie above this
        // form's: Q6_K from 1024 rows on Blackwell); below it the readers take the f32 rows, as with their format off the int8 GEMMs.
        long y8From = Math.Max(minRows, Int8GemmMinRows(output, n) ?? long.MaxValue);
        var y8 = DiagnosticSwitches.NativeMmqDualQ8 && n % 32 == 0 && y8From <= rowsMax ? ProducerQ8Copy(output, y, r => r >= y8From && r <= rowsMax) : null;
        bool q8Only = false;
        if (y8 is not null)
        {
            _deferredCopyChecks.Add(() => q8Only = ReadersUseCopy(output, y8From, rowsMax));
        }

        // The split of the single form's grid (the dual form sums every product exactly as the separate GEMM does).
        var tileRows = NativeMmqTileRowsOf(Grid.Div(2 * n, NativeMmqColumns), k);
        var (variants, scratch, arrivals) = NativeMmqVariants(weightA.Type, n, k, minRows, rowsMax, rowsOf,
            epilogue.Replace("F8N_EPI2", "MQN_EPI2", StringComparison.Ordinal), dual: true, q8Only: y8 is null ? null : () => q8Only, y8From,
            NativeMmqIntegerZero(weightA, weightB), tileRows, NativeMmqSplitOf(null, n, k, tileRows), ReachableRowCounts(x, rowsPerLead, minRows, rowsMax));
        Emit($"{label} native mmq", nodes, variants,
            y8 is null
                ? [Pointer(quantized), Pointer(weightA), Pointer(y), Pointer(weightB), Pointer(scratch), Pointer(arrivals), TokenArg(x, rowsPerLead)]
                : [Pointer(quantized), Pointer(weightA), Pointer(y), Pointer(weightB), Pointer(y8), Pointer(scratch), Pointer(arrivals), TokenArg(x, rowsPerLead)],
            [quantized, weightA, weightB], y8 is null ? [y, scratch, arrivals] : [y, y8, scratch, arrivals]);
        return serves;
    }

    /// <summary>
    /// The launch variants of <c>gemm_mmq_native.cu</c> for [<paramref name="n"/>, <paramref name="k"/>] weights of <paramref name="type"/>
    /// at batches of <paramref name="minRows"/> to <paramref name="rowsMax"/> rows: one per (token tile rows, K split), and the split-K
    /// partial slices and arrival counters they use. The <paramref name="dual"/> form's tiles cover the interleaved rows of two matrices
    /// (2 <paramref name="n"/> rows), its source starting with <paramref name="prefix"/> (the epilogue). With <paramref name="q8Only"/> the dual
    /// form also stores the q8_1 rows of its products (<c>MQN_Y8</c>) from <paramref name="y8From"/> rows: one variant with the f32 rows,
    /// one without for when q8Only holds, and below <paramref name="y8From"/> one storing the f32 rows only (<c>MQN_Y8_ARG</c>). With
    /// <paramref name="zint"/> the weights are read as signed codes q - z (<c>MQN_ZINT</c>, <see cref="NativeMmqIntegerZero"/>).
    /// <paramref name="tileRowsOf"/> gives the token tile rows of a row count (<see cref="NativeMmqTileRowsOf"/>), <paramref name="splitOf"/>
    /// its K split (<see cref="NativeMmqSplitOf"/>). <paramref name="rowCounts"/> are the row counts in that range a batch can have
    /// (<see cref="ReachableRowCounts(TensorRef, long, long, long)"/>): configurations no batch selects are not compiled. With
    /// <paramref name="halfOnly"/> each configuration also compiles with its source instead of <paramref name="prefix"/> (the sliced store that
    /// skips the f32 rows of the members with f16 copies, <c>MQN_YSPLIT_HO</c>, #2429), taken while its condition holds. Without
    /// <paramref name="pieces"/> no row count takes stream-K with summed pieces (<c>MQN_SK 2</c>; a q / k / v member whose products must equal
    /// the multi-output form's, which splits K as <see cref="NativeMmqSplitOf"/> does).
    /// </summary>
    private (KernelVariant[] Variants, TensorRef Scratch, TensorRef Arrivals) NativeMmqVariants(DataType type, long n, long k, long minRows, long rowsMax,
        Func<Bindings, long> rowsOf, string prefix, bool dual, Func<bool>? q8Only, long y8From, bool zint, Func<long, int> tileRowsOf, Func<long, int> splitOf,
        IEnumerable<long> rowCounts, (string Prefix, Func<bool> When)? halfOnly = null, bool pieces = true)
    {
        long tileRowsTotal = dual ? 2 * n : n;
        long columns = Grid.Div(tileRowsTotal, NativeMmqColumns);
        long steps = Grid.Div(k, 128);
        // MQN_SK 2 takes the place of the grid's K split (pieces of every tile instead of whole slices).
        int StreamK(long rows) => NativeMmqStreamK(type, columns, rows, tileRowsOf(rows), splitOf(rows), steps, pieces);
        int Split(long rows) => StreamK(rows) == 2 ? 1 : splitOf(rows);
        var configs = new SortedSet<(int TileRows, int Split, bool Full, int StreamK)>();
        long scratchBytes = 16;
        long sms = Math.Max(1, _opt.ComputeUnits);
        // Only the row counts a batch can have (#1742): a ViT's multiples of 197 take a few of the tile / split configurations of 33-197.
        foreach (long rows in rowCounts.DefaultIfEmpty(rowsMax))
        {
            int split = Split(rows);
            int tileRows = tileRowsOf(rows);
            int streamK = StreamK(rows);
            configs.Add((tileRows, split, rows % tileRows == 0, streamK));
            if (split > 1)
            {
                scratchBytes = Math.Max(scratchBytes, split * rows * tileRowsTotal * 4);
            }

            if (streamK > 0)
            {
                // MQN_SK (1 or 2): one slot of raw accumulators per block (256 threads x tileRows / 32 x 4 float4).
                scratchBytes = Math.Max(scratchBytes, sms * NativeMmqStreamKSlotBytes(tileRows));
            }
        }

        var scratch = SplitScratch(scratchBytes);
        // (MQN_SK: one flag per warp and block in the arrival counters.)
        var arrivals = SplitArrivals(Math.Max(columns * Grid.Div(rowsMax, configs.Min(c => c.TileRows)), configs.Any(c => c.StreamK > 0) ? sms * 8 : 0));
        // The matmul's other launches (the f16 GEMM below minRows, emitted next) take the same slot: they never run in the same step,
        // and keeping the rotation as without this GEMM keeps sibling matmuls (gate / up) on different slots, so they still run side
        // by side below minRows (Mistral-7B Q4_K_M, 96-token prefill on the RTX PRO 6000: 14.2 → 13.3 ms).
        _splitScratchNext--;
        int[] y8Modes = q8Only is null ? [0] : y8From > minRows ? [0, 1, 2] : [1, 2];
        bool raw = NativeMmqRaw(type);
        bool[] halfOnlyForms = halfOnly is null ? [false] : [false, true];
        var variants = configs.SelectMany(c => y8Modes.SelectMany(y8 => halfOnlyForms.Select(ho =>
        {
            var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", n), ("ROW_BYTES", type.ByteSize(k) + "ull"), ("MQN_FMT", NativeMmqFormat(type)),
                ("MQN_BM", c.TileRows), ("MQN_SPLIT", c.Split), ("MQN_DUAL", dual ? 1 : 0), ("MQN_Y8", y8), ("MQN_SKIP", NativeMmqSkip(c.Full)));
            if (c.StreamK > 0)
            {
                macros["MQN_SK"] = c.StreamK.ToString(CultureInfo.InvariantCulture);
            }

            if (y8 == 0 && q8Only is not null)
            {
                macros["MQN_Y8_ARG"] = "1";
            }

            if (zint)
            {
                macros["MQN_ZINT"] = "1";
            }

            foreach (var (name, value) in DiagnosticSwitches.NativeMmqExtraMacros)
            {
                macros[name] = value;
            }

            macros["MQN_RAW"] = raw ? "1" : "0";
            AddNativeMmqRawStages(macros, c.TileRows, raw, type);
            var kernel = _compiler.CompileCuda("gemm_mmq_native.cu", ho ? halfOnly!.Value.Prefix : prefix, "gemm_mmq_native", NativeMmqThreads,
                NativeMmqSharedBytes(c.TileRows, raw, type), _opt.Target, macros, _opt.Cache, null, _opt.Compile.CancellationToken);
            Func<Bindings, bool> pick = b => rowsOf(b) >= minRows && rowsOf(b) <= rowsMax && tileRowsOf(rowsOf(b)) == c.TileRows && Split(rowsOf(b)) == c.Split
                                             && rowsOf(b) % c.TileRows == 0 == c.Full && StreamK(rowsOf(b)) == c.StreamK
                                             && (q8Only is null || (y8 == 0 ? rowsOf(b) < y8From : rowsOf(b) >= y8From && q8Only() == (y8 == 2)))
                                             && (halfOnly is null || halfOnly.Value.When() == ho);
            return new KernelVariant(pick, kernel, c.StreamK > 0 ? _ => new Grid(1, (uint)sms, 1) : b => new Grid(Grid.Div(rowsOf(b), c.TileRows), (uint)columns, (uint)c.Split));
        }))).ToArray();
        return (variants, scratch, arrivals);
    }

    /// <summary>
    /// The stream-K form (<c>MQN_SK</c>) of a launch of the hand-written int8 MMA GEMM over <paramref name="columns"/> column tiles of
    /// <paramref name="steps"/> K steps of <paramref name="type"/> weights at <paramref name="rows"/> rows (token tiles of
    /// <paramref name="tileRows"/>, K split <paramref name="split"/> of the grid rule), which shares all tiles' K steps evenly between one block
    /// per SM: 0 none, 1 chained pieces, 2 pieces summed by each tile's owner. Both need Q4Z_G32 / Q4Z_G128 on the raw ring and one token tile.
    /// 1 (#1959, docs/benchmarks/1959.md): no K split, and more tiles than SMs but at most <see cref="NativeMmqStreamKMaxTiles"/> times as many. One block per SM streams
    /// its tile at a latency-bound pace, so a second round costs about a block's time however few tiles it holds: Qwen3-8B-AWQ gate / up
    /// at 64 rows (192 tiles on the RTX 5090's 170 SMs) 74.8 → 56.4 µs per launch back to back. On #1959's ring from ~1.5 rounds of tiles
    /// the even split no longer gained (260 tiles: 78.6 both ways; 300: 81.2 vs 88.2). With the step-pair ring (#2361) it gains up to 1.6
    /// rounds (#2404, docs/benchmarks/2404.md; RTX PRO 6000, 188 SMs, Q4Z_G32C, K = 5120, sustained µs, 64 / 33 rows): Qwen3.8-27B's dual
    /// gate / up (272 tiles, 1.45 rounds) 132.6 → 119.3 / 118.0 → 103.4, 282 tiles 136.4 → 122.4, 300 tiles (1.6 rounds) 140.1 → 132.1 /
    /// 123.3 → 114.0. Below one round whole tiles stay faster (in_proj, 128 tiles: 64.8 vs 70.4). The same results bit for bit.
    /// The bound holds on Ada too (#2485, docs/benchmarks/2485.md; RTX 4090, 128 SMs): stream-K wins up to 1.5 rounds, 1.6 is level on 64-row
    /// tiles (204 tiles: 33 rows +0.5..+2.7 %, 64 rows −1..−3 %) and still wins on 128-row ones (−6..−8 %), 1.8 loses (+1 %). There
    /// Q4Z_G128 reaches the int8 GEMM from 65 rows only, so Qwen3-8B-AWQ's gate / up (192 tiles) takes stream-K at 65-128 rows: 109.1 → 100.8 µs
    /// per launch at 80 rows, 125.2 → 111.2 at 128, decode steps −2.4..−3.3 %.
    /// 2 (#2477, docs/benchmarks/2477.md; with <paramref name="pieces"/>): grids under one round on 64-row tiles, in place of whole tiles or
    /// the K split, see <see cref="NativeMmqStreamKPieces"/>.
    /// <c>SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_SK=0</c> keeps whole tiles (and the K split) for both, <c>SHARPLIGHT_NATIVE_MMQ_SK_PIECES=0</c> for 2.
    /// </summary>
    private int NativeMmqStreamK(DataType type, long columns, long rows, int tileRows, int split, long steps, bool pieces)
    {
        long sms = Math.Max(1, _opt.ComputeUnits);
        if (!(IsQ4zG32(type) || type == DataType.Q4Z_G128) || !NativeMmqRaw(type) || rows > tileRows
            || (DiagnosticSwitches.NativeMmqExtraMacros.TryGetValue("MQN_SK", out var sk) && sk == "0"))
        {
            return 0;
        }

        if (split == 1 && columns > sms && columns <= sms * NativeMmqStreamKMaxTiles)
        {
            return 1;
        }

        return pieces && DiagnosticSwitches.NativeMmqStreamKPieces && DiagnosticSwitches.NativeMmqSplit is null && tileRows == 64
               && NativeMmqStreamKPieces(columns, steps, sms) ? 2 : 0;
    }

    /// <summary>
    /// True when <paramref name="columns"/> column tiles of <paramref name="steps"/> K steps on <paramref name="sms"/> SMs (one 64-row
    /// token tile) take stream-K with pieces summed by each tile's owner (<c>MQN_SK 2</c>, #2477, docs/benchmarks/2477.md): under one round,
    /// where one block per tile leaves SMs idle and each block's steps run as one chain at a latency-bound pace, while stream-K on one
    /// block per SM gives every block U / G of the U = tiles x steps steps. At least 2 steps per block (no block without a piece). Measured
    /// on the RTX PRO 6000 (188 SMs, Q4Z_G32C, 64 rows, sustained µs): the K split's grids lose to it from 3-way splits on (down
    /// [17408 → 5120], 40 tiles, split 4: 68.7 → 62.9; out [6144 → 5120] 27.3 → 24.1; [2048 → 2048] split 4 18.8 → 14.5; dual [4096 → 2048]
    /// split 4 24.0 → 20.5) and from 24 steps on (dual [5120 → 4096] split 2 34.6 → 33.4); 2-way splits of short reductions are level
    /// ([2048 → 8192] 18.5 → 17.8, at 48 rows 16.1 → 16.7; dual [2048 → 4096] 17.9 → 18.4). Whole tiles lose to it with long reductions up to
    /// ~0.8 rounds (K = 5120: 96 tiles 54.4 → 45.9, 128 tiles (in_proj) 63.9 → 58.4, 112 tiles (full-attention q / k / v) 59.0 → 51.9,
    /// 150 tiles 69.3 → 68.2, 170 tiles 73.9 → 75.7; dual [4096 → 8192] 50.9 → 48.9; K = 4096 / 3072 / 2048 / 1024 at 128 tiles 51.4 → 48.3 /
    /// 39.4 → 38.2 / 22.7 → 23.6 / 12.6 → 14.8; K = 2048 / 1024 at 96 tiles 22.1 → 19.7 / 12.3 → 13.8). So: from 24 steps up to 0.75 rounds,
    /// shorter reductions up to a third of a round (the 3- and 4-way splits), and from 16 steps between half a round and 0.55 rounds.
    /// </summary>
    private static bool NativeMmqStreamKPieces(long columns, long steps, long sms)
        => columns * steps >= 2 * sms
           && (steps >= 24 ? columns <= sms * 0.75 : columns * 3 <= sms || (steps >= 16 && columns * 2 > sms && columns <= sms * 0.55));

    /// <summary>Most column tiles per SM of a stream-K launch (<see cref="NativeMmqStreamK"/>).</summary>
    private const double NativeMmqStreamKMaxTiles = 1.6;

    /// <summary>
    /// Bytes of a block's stream-K partial (<c>MQN_SK</c>) on <paramref name="tileRows"/>-row tiles: 256 threads x the raw accumulators
    /// of their tileRows / 32 x 4 fragments.
    /// </summary>
    private static long NativeMmqStreamKSlotBytes(int tileRows) => 256L * (tileRows / 32) * 4 * 4 * 4;

    /// <summary>
    /// The widths of the q / k / v group of <paramref name="matmul"/> when its members can take the int8 MMA GEMM's multi-output form
    /// (<see cref="EmitNativeMmqMultiGemm"/>): at most three, one format the GEMM serves at this K, every width but the last a multiple of
    /// its 128-row column tiles. Null otherwise, or with <c>SHARPLIGHT_NATIVE_MMQ_MULTI=own</c>.
    /// </summary>
    private long[]? NativeMmqGroupWidths(Node matmul)
    {
        if (DiagnosticSwitches.NativeMmqMulti == "own" || !_multiGemmOf.TryGetValue(matmul, out var group) || group.Members.Count > 3)
        {
            return null;
        }

        // The lowered weight's format (Q8_0 weights are stored as Q8_0R).
        var w = Ref(group.Members[0].Inputs[1]);
        long[] widths = [.. group.Members.Select(m => m.Inputs[1].Shape[0].Fixed)];
        // Members narrower than the format's int8 column bound (Q6_K attn_v on Blackwell) stay off the int8 GEMMs and out of the form.
        return UseNativeMmq(w.Type, w.Shape[1]) && widths.SkipLast(1).All(width => width % NativeMmqColumns == 0)
               && widths.All(width => width >= NativeMmqMinColumnsFor(w.Type)) ? widths : null;
    }

    /// <summary>
    /// The K split of the int8 MMA GEMM by row count for [<paramref name="n"/>, <paramref name="k"/>] weights of <paramref name="matmul"/>
    /// (null: the dual form's pair, split as the single form of n rows). Alone, <see cref="NativeMmqSplit"/> of its grid. A member of a
    /// q / k / v group that can take the multi-output form (<see cref="NativeMmqGroupWidths"/>) splits as in that form, whether or not
    /// it runs: so its own launch and the multi-output form sum each product the same way (bit-identical; not where the multi-output
    /// form takes stream-K with summed pieces, <c>MQN_SK 2</c>, whose pieces follow the group's column tiles). There the widest member keeps
    /// its own split and the others split to fill the SMs together (up to 4 ways), as they run after it in the one grid: in their own
    /// launches k / v [4096 → 1024] of Qwen3-8B at 512 rows split 4 ways (32 tiles each), which in the multi-output form is 256
    /// short blocks behind q's 128 (RTX 4090, L2 flushed: 181 µs; split 2: 147 µs; separate launches 188 µs).
    /// <paramref name="tileRowsOf"/> gives the token tile rows of a row count.
    /// </summary>
    private Func<long, int> NativeMmqSplitOf(Node? matmul, long n, long k, Func<long, int> tileRowsOf)
    {
        long steps = Grid.Div(k, 128);
        long sms = Math.Max(1, _opt.ComputeUnits);
        long ownColumns = Grid.Div(n, NativeMmqColumns);
        if (matmul is null || NativeMmqGroupWidths(matmul) is not { } widths)
        {
            return rows => NativeMmqSplit(ownColumns * Grid.Div(rows, tileRowsOf(rows)), steps);
        }

        int index = _multiGemmOf[matmul].Members.IndexOf(matmul);
        int widest = Array.IndexOf(widths, widths.Max());
        long widestColumns = Grid.Div(widths[widest], NativeMmqColumns);
        long otherColumns = widths.Where((_, i) => i != widest).Sum(w => Grid.Div(w, NativeMmqColumns));
        int OtherSplit(long tokenTiles) => (int)Math.Max(1, Math.Min(Math.Clamp(sms / (otherColumns * tokenTiles), 1, 4), steps / 4));
        return rows =>
        {
            long tokenTiles = Grid.Div(rows, tileRowsOf(rows));
            if (DiagnosticSwitches.NativeMmqSplit is not null)
            {
                return NativeMmqSplit(ownColumns * tokenTiles, steps);
            }

            int widestSplit = NativeMmqSplit(widestColumns * tokenTiles, steps), otherSplit = OtherSplit(tokenTiles);
            if (NativeMmqGroupSplit(widestColumns * tokenTiles * widestSplit + otherColumns * tokenTiles * otherSplit, (widestColumns + otherColumns) * tokenTiles, steps)
                is int common)
            {
                return common;
            }

            return index == widest ? widestSplit : otherSplit;
        };
    }

    /// <summary>
    /// The one K split of every member of a q / k / v group (<see cref="NativeMmqSplitOf"/>) whose members' own splits would take
    /// <paramref name="blocks"/> blocks, more than the SMs, while <paramref name="tiles"/> (the group's column x token tiles) split at least 2
    /// ways fit one round: the largest split (at most 4) that does (#1959). Decode steps otherwise run a second round of short blocks:
    /// Qwen3-8B-AWQ q / k / v at 64 rows split 4 / 4 / 4 = 192 blocks on the RTX 5090's 170 SMs, 26.0 µs per launch back to back; 3 / 3 / 3
    /// = 144 blocks, 18.4 µs (4 / 2 / 2: 160 blocks but k / v's blocks twice as long, 24.6 µs). Null where the members keep their own splits.
    /// </summary>
    private int? NativeMmqGroupSplit(long blocks, long tiles, long steps)
    {
        long sms = Math.Max(1, _opt.ComputeUnits);
        if (blocks <= sms || tiles * 2 > sms)
        {
            return null;
        }

        return (int)Math.Max(1, Math.Min(Math.Min(4, sms / tiles), steps / 4));
    }

    /// <summary>
    /// The q / k / v form of the hand-written int8 MMA GEMM (<c>gemm_mmq_native.cu</c> MQN_MULTI) over the concatenated weight rows of a
    /// group whose members all run on it from the same q8_1 rows (<see cref="MultiGemmGroup.MmqParts"/>): one launch instead of one per
    /// member, each block's weight tile in one member's matrix, storing to its output. Grid y runs over every member's (column tile,
    /// K split) pairs, the widest member's first, each member with its split of <see cref="NativeMmqSplitOf"/>, so every output is the
    /// product its member's launch computes. The short k / v projections alone fill a fraction of the SMs (Qwen3-8B Q4_K_M,
    /// [4096 → 1024] at 512 rows: 32 tiles, a quarter of the RTX 4090's SMs). <c>SHARPLIGHT_NATIVE_MMQ_MULTI=0</c> keeps the members' launches.
    /// </summary>
    private void EmitNativeMmqMultiGemm(MultiGemmGroup group)
    {
        if (group.Members.Count is < 2 or > 3 || !group.Members.All(group.MmqParts.ContainsKey) || NativeMmqGroupWidths(group.Members[0]) is not { } widths)
        {
            return;
        }

        var parts = group.Members.Select(m => group.MmqParts[m]).ToList();
        var first = parts[0];
        if (parts.Any(pt => pt.Activations.Buffer != first.Activations.Buffer || pt.Activations.ByteOffset != first.Activations.ByteOffset
                            || pt.MinRows != first.MinRows || pt.MaxRows != first.MaxRows || pt.Weight.Type != first.Weight.Type
                            || pt.Weight.Shape[1] != first.Weight.Shape[1]))
        {
            return;
        }

        var type = first.Weight.Type;
        long n = widths.Sum();
        long k = first.Weight.Shape[1];
        var tileRows = NativeMmqTileRowsOf(NativeMmqGridColumns(group.Members[0], n), k);
        var splits = group.Members.Select((m, i) => NativeMmqSplitOf(m, widths[i], k, tileRows)).ToArray();
        long[] memberColumns = [.. widths.Select(w => Grid.Div(w, NativeMmqColumns))];
        var rowsOf = first.Rows;
        long steps = Grid.Div(k, 128);
        long sms = Math.Max(1, _opt.ComputeUnits);
        long columns = memberColumns.Sum();
        // Stream-K with summed pieces (MQN_SK 2) over the members' concatenated column tiles, every member unsplit, where the group's grid
        // takes it (#2477: Qwen3.8-27B's in_proj [5120 → 10240 + 6144] and full-attention q / k / v [5120 → 12288 + 1024 + 1024] at 33-64
        // rows); the chained form (more tiles than SMs) is not a q / k / v form.
        bool Pieces(long rows) => NativeMmqStreamK(type, columns, rows, tileRows(rows), splits[0](rows), steps, pieces: true) == 2;
        var configs = new SortedSet<(int TileRows, int S0, int S1, int S2, bool Full, bool Pieces)>();
        (int TileRows, int S0, int S1, int S2, bool Full, bool Pieces) Config(long rows)
            => Pieces(rows)
                ? (tileRows(rows), 1, 1, 1, rows % tileRows(rows) == 0, true)
                : (tileRows(rows), splits[0](rows), splits[1](rows), parts.Count > 2 ? splits[2](rows) : 1, rows % tileRows(rows) == 0, false);
        long scratchBytes = 16;
        for (long rows = first.MinRows; rows <= first.MaxRows; rows++)
        {
            var c = Config(rows);
            configs.Add(c);
            int most = Math.Max(c.S0, Math.Max(c.S1, c.S2));
            if (most > 1)
            {
                scratchBytes = Math.Max(scratchBytes, most * rows * n * 4);
            }

            if (c.Pieces)
            {
                scratchBytes = Math.Max(scratchBytes, sms * NativeMmqStreamKSlotBytes(c.TileRows));
            }
        }

        var scratch = SplitScratch(scratchBytes);
        var arrivals = SplitArrivals(Math.Max(Grid.Div(n, NativeMmqColumns) * Grid.Div(first.MaxRows, configs.Min(c => c.TileRows)), configs.Any(c => c.Pieces) ? sms * 8 : 0));
        Func<Bindings, bool> serves = b => parts.All(pt => pt.Serves(b));
        bool raw = NativeMmqRaw(type);
        bool zint = NativeMmqIntegerZero([.. parts.Select(pt => pt.Weight)]);
        var variants = configs.Select(c =>
        {
            int most = Math.Max(c.S0, Math.Max(c.S1, c.S2));
            var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", n), ("ROW_BYTES", type.ByteSize(k) + "ull"), ("MQN_FMT", NativeMmqFormat(type)),
                ("MQN_BM", c.TileRows), ("MQN_SPLIT", most), ("MQN_MULTI", parts.Count), ("MULTI_O1", widths[0]),
                ("MULTI_O2", parts.Count > 2 ? widths[0] + widths[1] : n), ("MQN_S0", c.S0), ("MQN_S1", c.S1), ("MQN_SKIP", NativeMmqSkip(c.Full)));
            if (parts.Count > 2)
            {
                macros["MQN_S2"] = c.S2.ToString(CultureInfo.InvariantCulture);
            }

            if (c.Pieces)
            {
                macros["MQN_SK"] = "2";
            }

            if (zint)
            {
                macros["MQN_ZINT"] = "1";
            }

            foreach (var (name, value) in DiagnosticSwitches.NativeMmqExtraMacros)
            {
                macros[name] = value;
            }

            macros["MQN_RAW"] = raw ? "1" : "0";
            AddNativeMmqRawStages(macros, c.TileRows, raw, type);
            var kernel = _compiler.CompileCuda("gemm_mmq_native.cu", "", "gemm_mmq_native", NativeMmqThreads, NativeMmqSharedBytes(c.TileRows, raw, type),
                _opt.Target, macros, _opt.Cache, null, _opt.Compile.CancellationToken);
            long units = memberColumns[0] * c.S0 + memberColumns[1] * c.S1 + (parts.Count > 2 ? memberColumns[2] * c.S2 : 0);
            return new KernelVariant(b => serves(b) && Config(rowsOf(b)) == c, kernel,
                c.Pieces ? _ => new Grid(1, (uint)sms, 1) : b => new Grid(Grid.Div(rowsOf(b), c.TileRows), (uint)units, 1));
        }).ToArray();
        KernelArg[] weights = [.. parts.Skip(1).Select(pt => Pointer(pt.Weight))];
        KernelArg[] outputs = [.. parts.Skip(1).Select(pt => Pointer(pt.Output))];
        var outer = _launchCondition;
        _launchCondition = null;
        Emit($"matmul multi [{k}→{string.Join("+", widths)}] {type} native mmq", group.Members, variants,
            [Pointer(first.Activations), Pointer(first.Weight), Pointer(first.Output), .. weights, .. outputs, Pointer(scratch), Pointer(arrivals), first.Tokens],
            [first.Activations, .. parts.Select(pt => pt.Weight)], [.. parts.Select(pt => pt.Output), scratch, arrivals]);
        _launchCondition = outer;
        group.MmqServes = serves;
    }
}
