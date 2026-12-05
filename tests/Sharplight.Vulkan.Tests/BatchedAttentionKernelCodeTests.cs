using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The batched form of attention.slang with distance biases (#1569): <c>main</c>, <c>fa</c> and <c>fe</c> compile with SEQ_ROWS next to
/// HAS_POS_BIAS, DIS_BIAS and the per-sequence mask (MASK_SEQ) for SPIR-V and CUDA C++, without a device. The numbers come from
/// <see cref="FullAttentionTests.BatchedPositionBias"/> / <see cref="PackedSequenceTests.BatchedAttentionDisentangled"/> on a GPU.
/// </summary>
public sealed class BatchedAttentionKernelCodeTests
{
    private const string Full = "SG=32 PAGED=0 PAGE_BS=1 PAGE_MB=1 MULTI_SEQ=0 SLOT_CTX=0 HQ=4 HKV=4 D=64 DV=64 VRS=64 QS0=256 QS1=64 "
        + "SCALE=0.125 KV_F16=0 KV_FMT=0 FULL_ATTN=1 RT_N_PAST=0 WINDOW=0 CHUNK=0 HAS_SOFTCAP=0 SOFTCAP=1.0 HAS_SINKS=0 SINK_ROWS=0 SPANS=0 "
        + "CAUSAL=0 CROSS_ATTN=0 SELECTED=0 SEL_HEADS=1 SEQ_ROWS=70 HAS_ALIBI=0 REL_BIAS=0 COMP_ATTN=0 KV_COMP=1 COMP_SLOT_CTX=0";

    private const string PositionBias = " SEQ_KEYS=70 HAS_POS_BIAS=1 POS_BIAS_RANGE=16 DIS_BIAS=0 DIS_RANGE=0 HAS_MASK=1 MASK_PER_ROW=1 MASK_SEQ=1";

    private const string Disentangled = " SEQ_KEYS=70 HAS_POS_BIAS=0 DIS_BIAS=24 DIS_RANGE=20 HAS_MASK=1 MASK_PER_ROW=1 MASK_SEQ=1";

    private const string Flash = " FA_SPLIT=0 FA_KSPLIT=1";

    [Theory]
    [InlineData("main", PositionBias)]
    [InlineData("main", Disentangled)]
    [InlineData("fa", PositionBias + Flash)]
    [InlineData("fa", Disentangled + Flash)]
    [InlineData("fe", Disentangled + Flash)]
    [InlineData("fe", Disentangled + Flash + " FE_REG=1 FE_BR=64 FE_BC=32 FE_DS=1 FE_QPASS=1 FE_KVSHARE=0")]
    [InlineData("fe", " SEQ_KEYS=33 HAS_POS_BIAS=0 DIS_BIAS=0 DIS_RANGE=0 HAS_MASK=1 MASK_PER_ROW=1 MASK_SEQ=1" + Flash)]
    public void BatchedFormsCompile(string entry, string form)
    {
        var compiler = new SlangCompiler();
        var macros = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string item in (Full + form).Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] kv = item.Split('=');
            macros[kv[0]] = kv[1];
        }

        Assert.True(compiler.CompileLibrary("attention.slang", entry, ShaderTarget.SpirV, macros, null, TestContext.Current.CancellationToken).Code.Length > 0,
            $"{entry} SPIR-V");
        Assert.True(compiler.CompileLibrary("attention.slang", entry, ShaderTarget.CudaSource, macros, null, TestContext.Current.CancellationToken).Code.Length > 0,
            $"{entry} CUDA C++");
    }
}
