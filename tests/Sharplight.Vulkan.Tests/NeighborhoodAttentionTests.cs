using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// NeighborhoodAttention2D (#1280) on the GPU against the CPU oracle: plain and dilated windows, lengths the dilation does not divide, a partial last
/// workgroup, and q / k / v read as column slices of one fused projection (strided views). The tiled kernel (#1152) runs when the head size is a multiple
/// of 4: several row and column tiles per residue class, and slices that start off a 16-byte boundary (<c>offset</c> leading columns: scalar staging);
/// a head size of 6 takes the per-query kernel.
/// </summary>
public sealed class NeighborhoodAttentionTests
{
    [Theory]
    [InlineData(9, 11, 3, 1, 2, 8)]
    [InlineData(14, 13, 5, 2, 3, 4)]
    [InlineData(23, 17, 3, 5, 2, 8)]
    [InlineData(33, 40, 7, 3, 2, 32)]
    [InlineData(24, 26, 11, 2, 1, 32)]
    [InlineData(70, 75, 7, 2, 2, 16)]
    [InlineData(37, 90, 5, 1, 2, 8)]
    [InlineData(24, 26, 11, 2, 1, 32, 1)]
    [InlineData(19, 21, 5, 1, 3, 6)]
    public void MatchesTheCpu(int height, int width, int kernel, int dilation, int heads, int dim, int offset = 0)
    {
        int n = height * width;
        int c = heads * dim;
        int side = (2 * kernel) - 1;
        var tg = new TG();
        var qkv = tg.InF("qkv", n, offset + (3 * c));
        var rpb = tg.InF("rpb", heads, side, side);
        var q = tg.B.Slice(qkv, 1, offset, c);
        var k = tg.B.Slice(qkv, 1, offset + c, c);
        var v = tg.B.Slice(qkv, 1, offset + (2 * c), c);
        tg.B.Output("y", tg.B.Emit1("NeighborhoodAttention2D", [q, k, v, rpb], Attributes.From(("height", (long)height), ("width", (long)width),
            ("kernel", (long)kernel), ("dilation", (long)dilation), ("heads", (long)heads))));
        var step = new Step(1, 0, (qkv, Rnd.F((long)n * (offset + (3 * c)), 5)), (rpb, Rnd.F((long)heads * side * side, 6)));
        Diff.Check("NeighborhoodAttention2D", tg.B.Build(), step, atol: 1e-5, rtol: 1e-4, what: $"{height}x{width} k{kernel} d{dilation} heads {heads}x{dim} offset {offset}");
    }

    /// <summary>The kernel compiles to SPIR-V on the Vulkan provider's compile-only device (no driver): DiNAT's 11 x 11 window, dilation 1 and 3.</summary>
    [Fact]
    public async Task CompilesToSpirvWithoutADevice()
    {
        var provider = new VulkanProvider();
        var profile = new DeviceProfile { Provider = provider.Name, Name = "profile", CodeTarget = "spirv_1_6", SubgroupSize = 32, MaxSharedMemory = 49152 };
        Assert.True(provider.CanCompileFor(profile));
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(profile, Workload), TestContext.Current.CancellationToken);
        Assert.Equal(2, portable.Entries.Count(e => e.Key.StartsWith("kernel/", StringComparison.Ordinal)));
    }

    /// <summary>
    /// q / k / v as column slices of one fused qkv projection are read in place at its row stride (#1839): the compiled model holds only the attention
    /// kernels, no <c>dense_f32:natten-*</c> copies — tiled (head size 32, aligned and off a 16-byte boundary) and per-query (head size 6).
    /// </summary>
    [Fact]
    public async Task FusedQkvSlicesNeedNoCopies()
    {
        var provider = new VulkanProvider();
        var profile = new DeviceProfile { Provider = provider.Name, Name = "profile", CodeTarget = "spirv_1_6", SubgroupSize = 32, MaxSharedMemory = 49152 };
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(profile, FusedQkvWorkload), TestContext.Current.CancellationToken);
        Assert.Equal(3, portable.Entries.Count(e => e.Key.StartsWith("kernel/", StringComparison.Ordinal)));
    }

    private static void FusedQkvWorkload(IComputeDevice device, CompilationArtifacts artifacts, CancellationToken cancellationToken)
    {
        var tg = new TG("natten-qkv");
        foreach (var (name, heads, dim, offset) in new (string, long, long, long)[] { ("a", 2, 32, 0), ("b", 2, 32, 1), ("c", 3, 6, 0) })
        {
            long c = heads * dim;
            var qkv = tg.InF($"qkv{name}", 1600, offset + (3 * c));
            var rpb = tg.InF($"rpb{name}", heads, 21, 21);
            var q = tg.B.Slice(qkv, 1, offset, c);
            var k = tg.B.Slice(qkv, 1, offset + c, c);
            var v = tg.B.Slice(qkv, 1, offset + (2 * c), c);
            tg.B.Output($"y{name}", tg.B.Emit1("NeighborhoodAttention2D", [q, k, v, rpb], Attributes.From(("height", 40L), ("width", 40L), ("kernel", 11L),
                ("dilation", 1L), ("heads", heads))));
        }

        using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For },
            DeviceReserveBytes = 0,
        });
    }

    private static void Workload(IComputeDevice device, CompilationArtifacts artifacts, CancellationToken cancellationToken)
    {
        var tg = new TG("natten");
        var q = tg.InF("q", 1600, 64);
        var rpb = tg.InF("rpb", 2, 21, 21);
        foreach (long dilation in new long[] { 1, 3 })
        {
            tg.B.Output($"y{dilation}", tg.B.Emit1("NeighborhoodAttention2D", [q, q, q, rpb], Attributes.From(("height", 40L), ("width", 40L), ("kernel", 11L),
                ("dilation", dilation), ("heads", 2L))));
        }

        using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For },
            DeviceReserveBytes = 0,
        });
    }
}
