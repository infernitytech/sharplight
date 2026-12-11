using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The IndexerTopK kernels (indexer.slang) of every selection form compile to SPIR-V, CUDA C++ and Metal without a device: Kolibri 1.1's
/// NVFP4 pools of mean blocks and its selection with sink and latest positions next to candidate blocks, on one sequence and on paged slots,
/// besides the older forms, Hunyuan v4 Flash's M-RoPE pooled keys (#478: rotated at their first row's stored positions, paged) and Qwen QSA's
/// mean groups scored through block keys (#2660; one index_block_keys grid row per run, #2897).
/// </summary>
public sealed class IndexerKernelCodeTests
{
    /// <summary>The macro sets of the forms (as GraphLowerer.Indexer.cs writes them).</summary>
    internal static IEnumerable<(string Name, Dictionary<string, string> Macros)> Forms()
    {
        yield return ("kolibri pool (nvfp4 mean groups)", Macros(budget: 16, group: 4, mean: true, nvfp4: true));
        yield return ("kolibri selection (sink, local, candidates, nvfp4)", Macros(budget: 10, sink: 2, local: 4, candidates: 4, nvfp4: true));
        yield return ("kolibri selection paged f16", Macros(budget: 10, sink: 2, local: 4, candidates: 4, nvfp4: true, paged: true, f16: true));
        yield return ("plain with sink", Macros(budget: 8, sink: 3, local: 2));
        yield return ("candidates without forced positions (DeepSeek-V4.1)", Macros(budget: 8, candidates: 4));
        yield return ("mean groups", Macros(budget: 16, group: 4, mean: true));
        var mrope = Macros(budget: 8, group: 4, paged: true, f16: true);
        foreach (var (key, value) in new Dictionary<string, string>
        {
            ["GROUP_POOLED"] = "1", ["POOL_NORM"] = "1", ["POOL_EPS"] = "1e-5", ["POOL_ROPE"] = "8", ["POOL_GPTJ"] = "1", ["POOL_LAST"] = "1", ["OWN_GROUP"] = "1",
            ["TAIL"] = "1", ["WIDTH"] = "12", ["POOL_MROPE"] = "1", ["PSEC0"] = "1", ["PSEC1"] = "1", ["PSEC2"] = "2", ["PSEC3"] = "0", ["PIMROPE"] = "1",
        })
        {
            mrope[key] = value;
        }

        yield return ("hy_v4_flash M-RoPE pooled keys, paged", mrope);
        foreach (bool paged in new[] { false, true })
        {
            var blocks = Macros(budget: 8, group: 4, mean: true, paged: paged, f16: paged);
            foreach (var (key, value) in new Dictionary<string, string>
            {
                ["POOL_NORM"] = "1", ["POOL_EPS"] = "1e-6", ["POOL_ROPE"] = "8", ["TAIL"] = "1", ["WIDTH"] = "11", ["BLOCK_KEYS"] = "1", ["BK_KC"] = "16",
                ["SLICE_ROWS"] = "64",
            })
            {
                blocks[key] = value;
            }

            yield return ($"Qwen QSA mean groups through block keys (#2660){(paged ? ", paged" : "")}", blocks);
            if (paged)
            {
                // index_block_keys over the runs table (#2897).
                yield return ("Qwen QSA mean groups through block keys, paged, one grid row per run (#2897)", new Dictionary<string, string>(blocks) { ["BK_RUNS"] = "1" });
            }
        }
    }

    [Fact]
    public void KernelsCompileToEveryCodeTarget()
    {
        var compiler = new SlangCompiler();
        foreach (var (name, macros) in Forms())
        {
            foreach (var target in macros.ContainsKey("BLOCK_KEYS") ? [ShaderTarget.SpirV, ShaderTarget.CudaSource, ShaderTarget.Metal, ShaderTarget.Wgsl] : new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource, ShaderTarget.Metal })
            {
                foreach (string entry in macros.ContainsKey("BLOCK_KEYS") ? ["index_block_keys", "index_scores", "index_select"] : new[] { "index_scores", "index_select" })
                {
                    var kernel = compiler.CompileLibrary("indexer.slang", entry, target, macros, null, TestContext.Current.CancellationToken);
                    Assert.True(kernel.Code.Length > 0, $"{name} {entry} {target}");
                }
            }
        }
    }

    private static Dictionary<string, string> Macros(int budget, int group = 1, bool mean = false, int sink = 0, int local = 0, int candidates = 0, bool nvfp4 = false,
        bool paged = false, bool f16 = false)
    {
        var macros = new Dictionary<string, string>
        {
            ["SG"] = "32", ["MULTI_SEQ"] = paged ? "1" : "0", ["SLOT_CTX"] = paged ? "0" : "0", ["PAGED"] = paged ? "1" : "0", ["PAGE_BS"] = paged ? "16" : "1",
            ["PAGE_MB"] = paged ? "8" : "1", ["H"] = "2", ["D"] = "16", ["BUDGET"] = $"{budget}", ["GROUP"] = $"{group}", ["GROUP_POOLED"] = "0",
            ["GROUP_MEAN"] = mean ? "1" : "0", ["POOL_NORM"] = "0", ["POOL_EPS"] = "0.0", ["POOL_ROPE"] = "0", ["POOL_BASE"] = "10000.0", ["POOL_GPTJ"] = "0",
            ["POOL_LAST"] = "0", ["OWN_GROUP"] = "0", ["LOCAL"] = $"{local}", ["SINK"] = $"{sink}", ["KEY_NVFP4"] = nvfp4 ? "1" : "0", ["TAIL"] = "0",
            ["PER_HEAD"] = "0", ["WIDTH"] = $"{budget}", ["CTX"] = "128", ["KEY_F16"] = f16 ? "1" : "0", ["WG"] = "256", ["RT_N_PAST"] = "0", ["KV_COMP"] = "1",
            ["COMP_SLOT_CTX"] = "0",
        };
        if (candidates > 0)
        {
            macros["CAND_GROUP"] = $"{candidates}";
            macros["CAND_M"] = "16";
        }

        return macros;
    }
}
