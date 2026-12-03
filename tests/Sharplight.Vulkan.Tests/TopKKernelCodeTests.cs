using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// <c>topk_rows_sg</c> (#435: subgroup shuffles, prefix sums and shared-memory atomics with results) compiles to SPIR-V and CUDA C++
/// without a device, in the forms GraphLowerer.TopK.cs writes: rows in registers or re-read, a symbolic k and length, subgroups of 16-64.
/// Hosts without a working Vulkan driver still check its SPIR-V side.
/// </summary>
public sealed class TopKKernelCodeTests
{
    [Theory]
    [InlineData(24000, 300, 1024, 24, false, 32)]
    [InlineData(8400, 300, 1024, 9, false, 32)]
    [InlineData(100000, 300, 1024, 0, false, 32)]
    [InlineData(700, 200, 512, 0, true, 32)]
    [InlineData(2000, 100, 256, 8, false, 64)]
    [InlineData(2000, 100, 256, 8, false, 16)]
    public void TopKRowsSgCompiles(long len, long k, int wg, long rowKeys, bool dynamic, int sg)
    {
        var compiler = new SlangCompiler();
        var macros = new Dictionary<string, string>
        {
            ["SG"] = $"{sg}", ["LEN"] = $"{len}", ["K"] = $"{k}", ["INNER"] = "1", ["LARGEST"] = "1", ["WG"] = $"{wg}", ["P2"] = "512",
            ["DYNAMIC"] = dynamic ? "1" : "0", ["ROW_KEYS"] = $"{rowKeys}",
        };
        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource })
        {
            var kernel = compiler.CompileLibrary("topk.slang", "topk_rows_sg", target, macros, null, TestContext.Current.CancellationToken);
            Assert.True(kernel.Code.Length > 0, $"len={len} k={k} wg={wg} {target}");
        }
    }

    /// <summary>
    /// The workgroup stays within the device's limit (#475; Vulkan guarantees 256 invocations, desktop drivers report 1024): smaller
    /// <c>topk_rows_sg</c> workgroups, or <c>topk_rows</c> (256 threads) where k needs more threads.
    /// </summary>
    [Theory]
    [InlineData(24000, 300, 1024, "topk_rows_sg", 1024)]
    [InlineData(24000, 300, 2048, "topk_rows_sg", 1024)]   // a larger device limit keeps topk_rows_sg's own
    [InlineData(24000, 300, 512, "topk_rows_sg", 512)]
    [InlineData(24000, 300, 768, "topk_rows_sg", 512)]     // a limit that is no power of two
    [InlineData(24000, 300, 256, "topk_rows", 256)]
    [InlineData(24000, 200, 256, "topk_rows_sg", 256)]
    [InlineData(30000, 513, 512, "topk_rows", 256)]
    public void WorkgroupsStayWithinTheDeviceLimit(long len, long k, int limit, string entryPoint, int threads)
    {
        Assert.SkipWhen(Shaders.DiagnosticSwitches.NoTopKSubgroupRows || Shaders.DiagnosticSwitches.TopKRowsWorkgroup is not null, "a TopK diagnostic switch is set");
        var tg = new TG();
        var x = tg.InF("x", TG.T, len);
        var outs = tg.B.Emit("TopK", [x], Attributes.From(("k", k), ("axis", 1L), ("largest", true)));
        tg.B.Output("v", outs[0]);
        tg.B.Output("i", outs[1]);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [.. outs], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.SubgroupOps },
            MaxWorkgroupThreads = limit,
            Compile = new CompileOptions { MaxTokens = 4 },
        });
        var kernel = Assert.Single(program.Launches.Single(l => l.Name.StartsWith("topk ", StringComparison.Ordinal)).Variants).Kernel;
        Assert.Equal($"topk.slang:{entryPoint}", kernel.Name.Contains(':') ? kernel.Name : $"{kernel.Name}:{kernel.EntryPoint}");
        Assert.Equal(threads, LocalSizeX(kernel.Code));
    }

    /// <summary>The x size of the module's <c>OpExecutionMode LocalSize</c>.</summary>
    private static int LocalSizeX(byte[] spirv)
    {
        var words = MemoryMarshal.Cast<byte, uint>(spirv);
        for (int i = 5; i < words.Length; i += (int)(words[i] >> 16))
        {
            if ((words[i] & 0xFFFF) == 16 && words[i + 2] == 17)
            {
                return (int)words[i + 3];
            }
        }

        throw new InvalidDataException("The module has no LocalSize.");
    }
}
