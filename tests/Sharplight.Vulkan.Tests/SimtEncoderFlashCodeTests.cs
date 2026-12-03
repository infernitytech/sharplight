using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The f32 encoder flash kernel <c>fes</c> compiles to SPIR-V, CUDA C++ and Metal without a device with two and four lanes per query
/// (head sizes above 64, FS_DS) and 16-key tiles, f32 and f16 K / V, masks, key ranges and sequence rows, as the lowering writes them
/// (GraphLowerer.Attention.cs). <see cref="FullAttentionTests.WithoutMatrixUnits"/> runs it on a GPU; this one keeps hosts without one
/// (or without Vulkan) from missing a SPIR-V-only compile error.
/// </summary>
public sealed class SimtEncoderFlashCodeTests
{
    private static readonly ShaderTarget[] Targets = [ShaderTarget.SpirV, ShaderTarget.CudaSource, ShaderTarget.Metal];

    private const string Common = "SG=32 PAGED=0 PAGE_BS=1 PAGE_MB=1 MULTI_SEQ=0 SLOT_CTX=0 RT_N_PAST=0 WINDOW=0 CHUNK=0 HAS_SOFTCAP=0 "
        + "SOFTCAP=1.0 HAS_SINKS=0 SINK_ROWS=0 SPANS=0 CAUSAL=0 SELECTED=0 SEL_HEADS=1 MASK_PER_ROW=0 HAS_ALIBI=0 HAS_POS_BIAS=0 "
        + "REL_BIAS=0 DIS_BIAS=0 DIS_RANGE=0 COMP_ATTN=0 KV_COMP=1 COMP_SLOT_CTX=0 FULL_ATTN=1";

    [Theory]
    [InlineData("HQ=2 HKV=2 D=128 DV=128 VRS=128 QS0=256 QS1=128 SCALE=0.088 KV_F16=0 KV_FMT=0 CROSS_ATTN=1 SEQ_ROWS=0 SEQ_KEYS=0 HAS_MASK=0 FA_KSPLIT=8 FS_DS=2 FS_BC=32")]
    [InlineData("HQ=4 HKV=4 D=96 DV=96 VRS=96 QS0=384 QS1=96 SCALE=0.1 KV_F16=1 KV_FMT=1 CROSS_ATTN=0 SEQ_ROWS=50 SEQ_KEYS=50 HAS_MASK=1 FA_KSPLIT=1 FS_DS=2 FS_BC=32")]
    [InlineData("HQ=2 HKV=2 D=160 DV=160 VRS=160 QS0=320 QS1=160 SCALE=0.079 KV_F16=0 KV_FMT=0 CROSS_ATTN=1 SEQ_ROWS=0 SEQ_KEYS=0 HAS_MASK=1 FA_KSPLIT=5 FS_DS=4 FS_BC=16")]
    [InlineData("HQ=2 HKV=2 D=256 DV=256 VRS=256 QS0=512 QS1=256 SCALE=0.0625 KV_F16=1 KV_FMT=1 CROSS_ATTN=0 SEQ_ROWS=77 SEQ_KEYS=77 HAS_MASK=0 FA_KSPLIT=1 FS_DS=4 FS_BC=16")]
    public void WideHeadsCompileToEveryCodeTarget(string form)
    {
        var compiler = new SlangCompiler();
        var macros = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string item in (Common + " " + form).Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] kv = item.Split('=');
            macros[kv[0]] = kv[1];
        }

        foreach (var target in Targets)
        {
            var kernel = compiler.CompileLibrary("attention.slang", "fes", target, macros, null, TestContext.Current.CancellationToken);
            Assert.True(kernel.Code.Length > 0, $"fes {target} {form}");
        }
    }
}
