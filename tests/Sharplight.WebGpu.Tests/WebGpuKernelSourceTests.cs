namespace Sharplight.WebGpu.Tests;

/// <summary>Preparing compiled WGSL for an implementation (<see cref="WebGpuKernelSource"/>).</summary>
public sealed class WebGpuKernelSourceTests
{
    private const string Kernel = """
        // sharplight-threads: 64 1 1
        enable f16;
        enable subgroups;
        @compute @workgroup_size(64, 1, 1)
        fn main_0(@builtin(local_invocation_id) l : vec3<u32>)
        {
            var a : f32 = subgroupShuffle(s_0[u32(0)][u32(0)], i32((l.x ^ (u32(4)))));
            var b : f32 = subgroupShuffleXor(f(1, 2), 3);
        }
        """;

    [Fact]
    public void ShuffleLanesBecomeUnsigned()
    {
        var source = WebGpuKernelSource.Parse(Kernel, standardSubgroups: true);
        Assert.Contains("subgroupShuffle(s_0[u32(0)][u32(0)], u32( i32((l.x ^ (u32(4))))))", source.Wgsl, StringComparison.Ordinal);
        Assert.Contains("subgroupShuffleXor(f(1, 2), u32( 3))", source.Wgsl, StringComparison.Ordinal);
        Assert.Equal("main_0", source.EntryPoint);
    }

    [Fact]
    public void TheSubgroupsDirectiveIsDroppedForNativeSubgroups()
    {
        Assert.Contains("enable subgroups;", WebGpuKernelSource.Parse(Kernel, standardSubgroups: true).Wgsl, StringComparison.Ordinal);
        var native = WebGpuKernelSource.Parse(Kernel, standardSubgroups: false).Wgsl;
        Assert.DoesNotContain("enable subgroups;", native, StringComparison.Ordinal);
        Assert.DoesNotContain("// sharplight-", native, StringComparison.Ordinal);
        Assert.Contains("enable f16;", native, StringComparison.Ordinal);
    }

    [Fact]
    public void StandardSubgroupsTurnOffTheSubgroupUniformityDiagnosticAfterTheDirectives()
    {
        string[] lines = WebGpuKernelSource.Parse(Kernel, standardSubgroups: true).Wgsl.Split('\n');
        Assert.Equal(["enable f16;", "enable subgroups;", "diagnostic(off, subgroup_uniformity);"], lines[..3]);
        Assert.DoesNotContain("diagnostic(", WebGpuKernelSource.Parse(Kernel, standardSubgroups: false).Wgsl, StringComparison.Ordinal);
        string withoutSubgroups = Kernel.Replace("enable subgroups;\n", "", StringComparison.Ordinal);
        Assert.DoesNotContain("diagnostic(", WebGpuKernelSource.Parse(withoutSubgroups, standardSubgroups: true).Wgsl, StringComparison.Ordinal);
    }

    [Fact]
    public void UniformityAnalysisIsDisabledOnlyOnRequest()
    {
        string[] lines = WebGpuKernelSource.Parse(Kernel, standardSubgroups: true, disableUniformityAnalysis: true).Wgsl.Split('\n');
        Assert.Equal(["enable f16;", "enable subgroups;", "diagnostic(off, subgroup_uniformity);", "enable chromium_disable_uniformity_analysis;"], lines[..4]);
        Assert.DoesNotContain("chromium_disable_uniformity_analysis", WebGpuKernelSource.Parse(Kernel, standardSubgroups: true).Wgsl, StringComparison.Ordinal);
    }
}
