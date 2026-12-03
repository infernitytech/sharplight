using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The chunked delta-rule / Mamba-2 SSD kernels (chunked.slang) of every form compile to SPIR-V and CUDA C++ without a device: the
/// state pass has target-specific forms (#177 / #422: CUDA and NVIDIA Vulkan split the state in registers and double-buffer G / dt), so a host without a
/// working Vulkan driver still checks that the SPIR-V side compiles.
/// </summary>
public sealed class ChunkedKernelCodeTests
{
    /// <summary>The macro sets of the forms (as GraphLowerer.DeltaChunk.cs / Recurrent.cs / Ssm.cs / LinearAttention.cs write them).</summary>
    internal static IEnumerable<(string Name, Dictionary<string, string> Macros)> Forms()
    {
        yield return ("delta rule, two parts, 32 x 4", Macros(parts: 2, bv: 32, threads: 128));
        yield return ("delta rule, one part, 32 x 8", Macros(parts: 1, bv: 32, threads: 256));
        yield return ("delta rule, bf16 state, snapshots", Macros(parts: 2, bv: 32, threads: 128, stateFmt: 2, multiSeq: true, snapshot: true));
        yield return ("delta rule, 64 x 8", Macros(parts: 2, bv: 64, threads: 256));
        yield return ("ssd, 64 x 8", Macros(parts: 2, bv: 64, threads: 256, ssd: true));
        yield return ("ssd, 32 x 4, bf16 state, snapshots", Macros(parts: 2, bv: 32, threads: 128, ssd: true, stateFmt: 2, multiSeq: true, snapshot: true));
        yield return ("ssd, one part, f16 state", Macros(parts: 1, bv: 64, threads: 256, ssd: true, stateFmt: 1));
        yield return ("linear attention (no delta, kv rep)", Macros(parts: 2, bv: 32, threads: 128, noDelta: true, kvRep: 2));
        yield return ("ssd, 32 x 4, 3 segments", Macros(parts: 2, bv: 32, threads: 128, ssd: true, multiSeq: true, segs: 3));
        // The register split of Vulkan devices with the MMA fragment layout (#422; CUDA takes it in every form).
        yield return ("delta rule, 32 x 8, register split", WithRegSplit(Macros(parts: 2, bv: 32, threads: 256)));
        yield return ("ssd, 32 x 8, register split", WithRegSplit(Macros(parts: 2, bv: 32, threads: 256, ssd: true, multiSeq: true)));
        yield return ("ssd, 32 x 4, bf16 state, snapshots, register split",
            WithRegSplit(Macros(parts: 2, bv: 32, threads: 128, ssd: true, stateFmt: 2, multiSeq: true, snapshot: true)));
        yield return ("ssd, one part, f32 state, register split", WithRegSplit(Macros(parts: 1, bv: 32, threads: 256, ssd: true)));
        yield return ("ssd, 16 x 8", Macros(parts: 2, bv: 16, threads: 256, ssd: true, multiSeq: true));
        // 16 columns with the register split (devices with DeviceFeatures.NarrowStateRegisterSplit, #556).
        yield return ("ssd, 16 x 8, register split", WithRegSplit(Macros(parts: 2, bv: 16, threads: 256, ssd: true, multiSeq: true)));
        yield return ("delta rule, 16 x 8, register split", WithRegSplit(Macros(parts: 2, bv: 16, threads: 256)));
        yield return ("ssd, one part, 64 x 8, 2 segments", Macros(parts: 1, bv: 64, threads: 256, ssd: true, segs: 2));
    }

    [Fact]
    public void KernelsCompileToSpirVAndCuda()
    {
        var compiler = new SlangCompiler();
        foreach (var (name, macros) in Forms())
        {
            foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource })
            {
                string[] entries = macros["SEGS"] != "1" ? ["delta_chunk_qk", "delta_chunk_prep", "delta_chunk_state", "delta_chunk_segpass", "delta_chunk_segfix"]
                    : ["delta_chunk_qk", "delta_chunk_prep", "delta_chunk_state"];
                foreach (string entry in entries)
                {
                    var kernel = compiler.CompileLibrary("chunked.slang", entry, target, macros, null, TestContext.Current.CancellationToken);
                    Assert.True(kernel.Code.Length > 0, $"{name} {entry} {target}");
                }
            }
        }
    }

    private static Dictionary<string, string> WithRegSplit(Dictionary<string, string> macros)
    {
        macros["REG_SPLIT"] = "1";
        return macros;
    }

    private static Dictionary<string, string> Macros(int parts, int bv, int threads, bool ssd = false, int stateFmt = 0, bool multiSeq = false,
        bool snapshot = false, bool noDelta = false, int kvRep = 1, int segs = 1)
    {
        int hk = ssd ? 1 : 4, hv = ssd ? 8 : 4, dk = 128, dv = ssd ? 64 : 128;
        return new Dictionary<string, string>
        {
            ["SG"] = "32", ["HK"] = $"{hk}", ["HV"] = $"{hv}", ["DK"] = $"{dk}", ["DV"] = $"{dv}",
            ["QS0"] = $"{hk * dk}", ["QS1"] = $"{dk}", ["KS0"] = $"{hk * dk}", ["KS1"] = $"{dk}", ["VS0"] = $"{hv * dv}", ["VS1"] = $"{dv}",
            ["SCALE"] = ssd ? "1.0" : "0.08838835", ["NORM_Q"] = ssd ? "0" : "1", ["EPS_Q"] = "1e-6", ["NORM_K"] = ssd ? "0" : "1", ["EPS_K"] = "1e-6",
            ["GROUPED_HEADS"] = "1", ["MULTI_SEQ"] = multiSeq ? "1" : "0", ["SSD"] = ssd ? "1" : "0", ["DT_MIN"] = "0.0",
            ["G_TS"] = ssd ? $"{hv}" : $"{hv}", ["G_HS"] = "1", ["B_TS"] = $"{hv}", ["STATE_FMT"] = $"{stateFmt}", ["SNAPSHOT"] = snapshot ? "1" : "0",
            ["NO_DELTA"] = noDelta ? "1" : "0", ["KV_REP"] = $"{kvRep}",
            ["PARTS"] = $"{parts}", ["BV"] = $"{bv}", ["STATE_THREADS"] = $"{threads}", ["SROWS"] = "320", ["CHUNK_MIN"] = multiSeq ? "64" : "0",
            ["SSD_HPW"] = "4", ["SEGS"] = $"{segs}",
        };
    }
}
