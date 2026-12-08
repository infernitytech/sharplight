using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The 16-byte-aligned vector loads of #189 (common.slang <c>SL_A16_*</c>, <c>SHARPLIGHT_ALIGNED_LOADS</c>): per kernel family, a
/// SPIR-V compile without the macro has no vector load that declares 16-byte alignment beyond the GEMM fetch paths' own, and with it
/// more of them (same number of vector loads), without a device. The macro sets are those the lowering wrote (<c>SHARPLIGHT_DUMP_KERNELS</c>).
/// </summary>
public sealed class AlignedLoadKernelCodeTests
{
    private const string Attention = "SG=32 PAGED=0 PAGE_BS=1 PAGE_MB=1 MULTI_SEQ=0 SLOT_CTX=0 HQ=8 HKV=2 D=128 DV=128 VRS=128 QS0=1024 QS1=128 "
        + "SCALE=0.088 FULL_ATTN=0 RT_N_PAST=0 WINDOW=0 CHUNK=0 HAS_SOFTCAP=0 SOFTCAP=1.0 HAS_SINKS=0 SINK_ROWS=0 SPANS=0 CAUSAL=0 CROSS_ATTN=0 "
        + "SELECTED=0 SEL_HEADS=1 SEQ_ROWS=0 SEQ_KEYS=0 HAS_MASK=0 MASK_PER_ROW=0 HAS_ALIBI=0 HAS_POS_BIAS=0 REL_BIAS=0 DIS_BIAS=0 DIS_RANGE=0 "
        + "COMP_ATTN=0 KV_COMP=1 COMP_SLOT_CTX=0";

    /// <summary>chunked.slang's macros for 32 heads of 128 (ChunkedDeltaKernelCodeTests), without PARTS / STATE_THREADS.</summary>
    private const string Chunked = "SG=32 HK=32 HV=32 KV_REP=4 KV_SHARED=0 NO_DELTA=0 DK=128 DV=128 QS0=4096 QS1=128 KS0=1024 KS1=128 VS0=1024 VS1=128 "
        + "SCALE=0.088388346 NORM_Q=0 EPS_Q=0.0 NORM_K=0 EPS_K=0.0 GROUPED_HEADS=0 MULTI_SEQ=1 CHANNEL_DECAY=0 ADDITIVE=0 G_TS=8 G_HS=1 B_TS=8 B_HS=1 "
        + "STATE_FMT=0 BV=32 SROWS=4160 CHUNK_MIN=4096 SSD_HPW=1";

    [Theory]
    [InlineData("MV", "matmul.slang", "matvec_sk", "SG=32 WFMT=2001 K=3072 N=3072 X_STRIDE=3072 Y_STRIDE=3072 ROW_BYTES=1728ull MV_SK_SG=4 MV_COLS=4 MV_SK_ROWS=2 MV_FMA_CHAIN=1")]
    [InlineData("MV", "matmul.slang", "matvec_sk", "SG=32 WFMT=8 K=3072 N=3072 X_STRIDE=3072 Y_STRIDE=3072 ROW_BYTES=3264ull MV_SK_SG=4 MV_COLS=1 MV_SK_ROWS=1 MV_FMA_CHAIN=0")]
    [InlineData("KQ", "gemm_kq.slang", "gemm_kq", "SG=32 K=2048 N=4096 Y_STRIDE=4096 KQ_FMT=4 KQ_BM=16 KQ_SPLIT=4 H_XRS=2097152ull")]
    [InlineData("SK", "matmul.slang", "gemm_sk", "SG=32 WFMT=14 K=3072 N=8192 X_STRIDE=3072 Y_STRIDE=8192 ROW_BYTES=2520ull X_F16=1 SK_FM=1 SK_FN=1 SK_SG=4 SK_BK=64 SK_DIRECT=0 X_RS=98304ull")]
    [InlineData("MQ", "mmvq.slang", "mmvq", "SG=32 WFMT=13 K=4096 N=2048 Y_STRIDE=2048 ROW_BYTES=2816ull MQ_COLS=8 MQ_ROWS=1 MQ_SG=2 MQ_LPR=32 DUAL=0 MQ_FMA_CHAIN=1")]
    [InlineData("MQ", "mmvq.slang", "quantize_q8_1", "SG=32 K=4096 X_STRIDE=4096")]
    [InlineData("ATT", "attention.slang", "main", Attention + " KV_F16=1 KV_FMT=1")]
    [InlineData("ATT", "attention.slang", "main", Attention + " KV_F16=0 KV_FMT=0")]
    [InlineData("CV", "data.slang", "to_f16", "K=4096 X_STRIDE=4096")]
    [InlineData("CV", "data.slang", "to_f16_ranged", "K=4096 X_STRIDE=4096 Y_RS=8388608ull")]
    [InlineData("CV", "data.slang", "split_rows", "K=4096 X_STRIDE=4096")]
    [InlineData("CV", "data.slang", "split_rows_narrow", "K=384 X_STRIDE=384 SPLIT_LANES=32")]
    [InlineData("CV", "data.slang", "split_blocks", "K=4096 X_STRIDE=4096")]
    [InlineData("CV", "data.slang", "f16_range_fixup", "K=4096 Y_RS=8388608ull FIXUP_FROM_HALF=1")]
    [InlineData("CV", "moe.slang", "moe_gather_x16", "K=2048 S=8 PER_SLOT=0 X_STRIDE=2048 MAXTILES=72 TILE_M=64")]
    [InlineData("CV", "moe.slang", "moe_gather_x16", "K=2048 S=8 PER_SLOT=0 X_STRIDE=2048 MAXTILES=72 TILE_M=64 Y_RS=1048576ull")]
    [InlineData("MV", "moe.slang", "moe_matvec", "SG=32 WFMT=1 K=2048 N=768 E=128 S=8 PER_SLOT=0 X_STRIDE=2048 ROW_BYTES=4096ull EXPERT_BYTES=3145728ull")]
    public void FamilyMacroAlignsItsLoads(string family, string file, string entry, string form)
    {
        var compiler = new SlangCompiler();
        var macros = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string item in form.Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] kv = item.Split('=');
            macros[kv[0]] = kv[1];
        }

        // Explicit 0: SHARPLIGHT_ALIGNED_LOADS only adds the families a compile does not set itself.
        macros["SL_A16_" + family] = "0";
        var plain = AlignedVectorLoads(compiler.CompileLibrary(file, entry, ShaderTarget.SpirV, macros, null, TestContext.Current.CancellationToken).Code);
        macros["SL_A16_" + family] = "1";
        var aligned = AlignedVectorLoads(compiler.CompileLibrary(file, entry, ShaderTarget.SpirV, macros, null, TestContext.Current.CancellationToken).Code);
        Assert.True(aligned.Loads == plain.Loads, $"{entry}: {plain.Loads} vector loads without the macro, {aligned.Loads} with it");
        Assert.True(aligned.Aligned16 > plain.Aligned16, $"{entry}: {plain.Aligned16} 16-byte-aligned vector loads without the macro, {aligned.Aligned16} with it");
        // gemm_kq is the cooperative-matrix form (CUDA runs gemm_kq_native.cu); the others also compile for CUDA C++ with the macro set.
        if (file != "gemm_kq.slang")
        {
            Assert.True(compiler.CompileLibrary(file, entry, ShaderTarget.CudaSource, macros, null, TestContext.Current.CancellationToken).Code.Length > 0, $"{entry} CUDA C++ with the macro");
        }
    }

    /// <summary>
    /// The vector stores of #627: with the family macro more stores declare 16 (CV) or 8 (CH) bytes, without it none beyond the
    /// kernel's own, and the number of stores with an alignment operand stays the same.
    /// </summary>
    [Theory]
    [InlineData("CV", 16, "data.slang", "to_f16", "K=4096 X_STRIDE=4096")]
    [InlineData("CV", 16, "data.slang", "to_f16_ranged", "K=4096 X_STRIDE=4096 Y_RS=8388608ull")]
    [InlineData("CV", 16, "data.slang", "split_rows", "K=4096 X_STRIDE=4096")]
    [InlineData("CV", 16, "data.slang", "split_rows", "K=4096 X_STRIDE=4096 SPLIT_PARTS=1")]
    [InlineData("CV", 16, "data.slang", "split_blocks", "K=4096 X_STRIDE=4096")]
    [InlineData("CV", 16, "data.slang", "split_strided", "R=64 K=512 SR=512 SKS=1 ROWS_FAST=0 SPLIT_X=1 ALPHA=1.0")]
    [InlineData("CV", 16, "data.slang", "f16_range_fixup", "K=4096 Y_RS=8388608ull")]
    [InlineData("CV", 16, "moe.slang", "moe_gather_x16", "K=2048 S=8 PER_SLOT=0 X_STRIDE=2048 MAXTILES=72 TILE_M=64")]
    [InlineData("CH", 8, "chunked.slang", "delta_chunk_prep", Chunked + " PARTS=2 STATE_THREADS=128")]
    [InlineData("CH", 8, "chunked.slang", "delta_chunk_prep", Chunked + " PARTS=1 STATE_THREADS=256")]
    public void FamilyMacroAlignsItsStores(string family, int bytes, string file, string entry, string form)
    {
        var compiler = new SlangCompiler();
        var macros = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string item in form.Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] kv = item.Split('=');
            macros[kv[0]] = kv[1];
        }

        macros["SL_A16_" + family] = "0";
        var plain = AlignedStores(compiler.CompileLibrary(file, entry, ShaderTarget.SpirV, macros, null, TestContext.Current.CancellationToken).Code, bytes);
        macros["SL_A16_" + family] = "1";
        var aligned = AlignedStores(compiler.CompileLibrary(file, entry, ShaderTarget.SpirV, macros, null, TestContext.Current.CancellationToken).Code, bytes);
        Assert.True(aligned.Stores == plain.Stores, $"{entry}: {plain.Stores} stores without the macro, {aligned.Stores} with it");
        Assert.True(aligned.Wide > plain.Wide, $"{entry}: {plain.Wide} stores declaring {bytes} bytes without the macro, {aligned.Wide} with it");
        Assert.True(compiler.CompileLibrary(file, entry, ShaderTarget.CudaSource, macros, null, TestContext.Current.CancellationToken).Code.Length > 0, $"{entry} CUDA C++ with the macro");
    }

    /// <summary>
    /// The integer-dot matvec's q8_1 rows (K + K / 4 bytes) are 16-byte aligned only where K is a multiple of 64: at other K the activation
    /// loads, the only wide ones of these formats, keep the element alignment (#517).
    /// </summary>
    [Theory]
    [InlineData("mmvq", "WFMT=8 ROW_BYTES=102ull KERNEL_MMVQ=1", 96, false)]
    [InlineData("mmvq", "WFMT=8 ROW_BYTES=68ull KERNEL_MMVQ=1", 64, true)]
    [InlineData("mmvq", "WFMT=8 ROW_BYTES=136ull KERNEL_MMVQ=1", 128, true)]
    [InlineData("mmvq", "WFMT=61 ROW_BYTES=60ull KERNEL_MMVQ=1", 96, false)]
    [InlineData("mmvq", "WFMT=61 ROW_BYTES=40ull KERNEL_MMVQ=1", 64, true)]
    [InlineData("moe_mmvq", "WFMT=8 ROW_BYTES=102ull KERNEL_MOE_MMVQ=1 E=4 S=2 PER_SLOT=0 EXPERT_BYTES=6528ull", 96, false)]
    public void UnalignedQuantizedRowsKeepPlainLoads(string entry, string form, int k, bool aligned)
    {
        var macros = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["SG"] = "32", ["K"] = k.ToString(), ["N"] = "64", ["Y_STRIDE"] = "64", ["MQ_COLS"] = entry == "mmvq" ? "8" : "1", ["MQ_ROWS"] = "1", ["MQ_SG"] = "2", ["MQ_LPR"] = "32",
            ["DUAL"] = "0", ["SL_A16_MQ"] = "1",
        };
        foreach (string item in form.Split(' '))
        {
            string[] kv = item.Split('=');
            macros[kv[0]] = kv[1];
        }

        var loads = AlignedVectorLoads(new SlangCompiler().CompileLibrary("mmvq.slang", entry, ShaderTarget.SpirV, macros, null, TestContext.Current.CancellationToken).Code);
        Assert.True(loads.Aligned16 > 0 == aligned, $"K {k}: {loads.Aligned16} of {loads.Loads} vector loads declare 16 bytes");
    }

    /// <summary><c>OpStore</c>s with an <c>Aligned</c> memory operand, and those among them that declare <paramref name="bytes"/> or more.</summary>
    private static (int Stores, int Wide) AlignedStores(byte[] spirv, int bytes)
    {
        const uint OpStore = 62, Aligned = 2;
        var words = new uint[spirv.Length / 4];
        Buffer.BlockCopy(spirv, 0, words, 0, words.Length * 4);
        int stores = 0, wide = 0;
        for (int i = 5; i < words.Length;)
        {
            uint op = words[i] & 0xFFFF, count = words[i] >> 16;
            if (count == 0)
            {
                break;
            }

            if (op == OpStore && count >= 5 && (words[i + 3] & Aligned) != 0)
            {
                stores++;
                if (words[i + 4] >= bytes)
                {
                    wide++;
                }
            }

            i += (int)count;
        }

        return (stores, wide);
    }

    /// <summary>Vector-typed <c>OpLoad</c>s with an <c>Aligned</c> memory operand, and those among them that declare 16 bytes or more.</summary>
    private static (int Loads, int Aligned16) AlignedVectorLoads(byte[] spirv)
    {
        const uint OpTypeVector = 23, OpLoad = 61, Aligned = 2;
        var words = new uint[spirv.Length / 4];
        Buffer.BlockCopy(spirv, 0, words, 0, words.Length * 4);
        var vectorTypes = new HashSet<uint>();
        int loads = 0, aligned16 = 0;
        for (int i = 5; i < words.Length;)
        {
            uint op = words[i] & 0xFFFF, count = words[i] >> 16;
            if (count == 0)
            {
                break;
            }

            if (op == OpTypeVector)
            {
                vectorTypes.Add(words[i + 1]);
            }
            else if (op == OpLoad && count >= 6 && vectorTypes.Contains(words[i + 1]) && (words[i + 4] & Aligned) != 0)
            {
                loads++;
                if (words[i + 5] >= 16)
                {
                    aligned16++;
                }
            }

            i += (int)count;
        }

        return (loads, aligned16);
    }
}
