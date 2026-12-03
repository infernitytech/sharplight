using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The chunked delta-rule kernels (chunked.slang) of ONNX LinearAttention with grouped query heads compile to SPIR-V and CUDA C++
/// without a device, with the key/value-head work shared per key/value head (<c>KV_SHARED</c>, #277) and without, for the delta and
/// the linear (<c>NO_DELTA</c>) rules in one and two f16 parts.
/// </summary>
public sealed class ChunkedDeltaKernelCodeTests
{
    [Fact]
    public void GroupedHeadKernelsCompileToSpirvAndCuda()
    {
        var compiler = new SlangCompiler();
        foreach (bool shared in new[] { true, false })
        {
            foreach (bool noDelta in new[] { false, true })
            {
                foreach (int parts in new[] { 1, 2 })
                {
                    var macros = Macros(shared, noDelta, parts);
                    foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource })
                    {
                        foreach (string entry in new[] { "delta_chunk_qk", "delta_chunk_prep", "delta_chunk_state" })
                        {
                            var kernel = compiler.CompileLibrary("chunked.slang", entry, target, macros, null, TestContext.Current.CancellationToken);
                            Assert.True(kernel.Code.Length > 0, $"shared {shared} no_delta {noDelta} parts {parts} {entry} {target}");
                        }
                    }
                }
            }
        }
    }

    /// <summary>The macros GraphLowerer.LinearAttention.cs writes for 32 query heads over 8 key/value heads of 128 (gated, beta per head).</summary>
    private static Dictionary<string, string> Macros(bool shared, bool noDelta, int parts) => new()
    {
        ["SG"] = "32", ["HK"] = "32", ["HV"] = "32", ["KV_REP"] = "4", ["KV_SHARED"] = shared ? "1" : "0", ["NO_DELTA"] = noDelta ? "1" : "0",
        ["DK"] = "128", ["DV"] = "128", ["QS0"] = "4096", ["QS1"] = "128", ["KS0"] = "1024", ["KS1"] = "128", ["VS0"] = "1024", ["VS1"] = "128",
        ["SCALE"] = "0.088388346", ["NORM_Q"] = "0", ["EPS_Q"] = "0.0", ["NORM_K"] = "0", ["EPS_K"] = "0.0", ["GROUPED_HEADS"] = "0",
        ["MULTI_SEQ"] = "1", ["CHANNEL_DECAY"] = "0", ["ADDITIVE"] = "0", ["G_TS"] = "8", ["G_HS"] = "1", ["B_TS"] = noDelta ? "0" : "8",
        ["B_HS"] = noDelta ? "0" : "1", ["STATE_FMT"] = "0", ["PARTS"] = $"{parts}", ["BV"] = "32", ["STATE_THREADS"] = parts == 2 ? "128" : "256",
        ["SROWS"] = "4160", ["CHUNK_MIN"] = "4096", ["SSD_HPW"] = "1",
    };
}
