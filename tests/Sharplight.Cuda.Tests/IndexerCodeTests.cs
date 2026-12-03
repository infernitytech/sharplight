using Sharplight.Shaders;

namespace Sharplight.Cuda.Tests;

/// <summary>The IndexerTopK kernels of Kolibri 1.1's forms through NVRTC, which needs no GPU.</summary>
public sealed class IndexerCodeTests
{
    [Theory]
    [InlineData(16, 4, true, 0, 0, 0)]
    [InlineData(10, 1, false, 2, 4, 4)]
    [InlineData(8, 1, false, 3, 2, 0)]
    public void KernelsCompileToPtx(int budget, int group, bool mean, int sink, int local, int candidates)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        var compiler = new SlangCompiler(new NvrtcTranslator(75));
        var macros = new Dictionary<string, string>
        {
            ["SG"] = "32", ["MULTI_SEQ"] = "0", ["SLOT_CTX"] = "0", ["PAGED"] = "0", ["PAGE_BS"] = "1", ["PAGE_MB"] = "1", ["H"] = "2", ["D"] = "16",
            ["BUDGET"] = $"{budget}", ["GROUP"] = $"{group}", ["GROUP_POOLED"] = "0", ["GROUP_MEAN"] = mean ? "1" : "0", ["POOL_NORM"] = "0", ["POOL_EPS"] = "0.0",
            ["POOL_ROPE"] = "0", ["POOL_BASE"] = "10000.0", ["POOL_GPTJ"] = "0", ["POOL_LAST"] = "0", ["OWN_GROUP"] = "0", ["LOCAL"] = $"{local}", ["SINK"] = $"{sink}",
            ["KEY_NVFP4"] = "1", ["TAIL"] = "0", ["PER_HEAD"] = "0", ["WIDTH"] = $"{budget}", ["CTX"] = "128", ["KEY_F16"] = "0", ["WG"] = "256",
            ["RT_N_PAST"] = "0", ["KV_COMP"] = "1", ["COMP_SLOT_CTX"] = "0",
        };
        if (candidates > 0)
        {
            macros["CAND_GROUP"] = $"{candidates}";
            macros["CAND_M"] = "16";
        }

        foreach (string entry in new[] { "index_scores", "index_select" })
        {
            Assert.NotEmpty(compiler.CompileLibrary("indexer.slang", entry, ShaderTarget.Ptx, macros, null, TestContext.Current.CancellationToken).Code);
        }
    }
}
