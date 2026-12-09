using System.Text;
using Sharplight.Runtime;
using Sharplight.Shaders;

namespace Sharplight.Hip.Tests;

/// <summary>
/// Native 64-lane subgroups on CDNA (#2077): kernels lowered with <c>SG</c> 64 for the HIP target take wave64_hip.slang's wave operations
/// over the whole wavefront. Compile-only (no agent machine has a CDNA GPU); the hiprtc cases skip without hiprtc.
/// </summary>
public sealed class HipWave64Tests
{
    /// <summary>Every wave operation the kernels use, on scalars and vectors of the types they reduce.</summary>
    private const string EveryWaveOperation = """
        #include "common.slang"
        struct Params { float* y; int* iy; uint* uy; half* hy; uint lanes; };
        [shader("compute")]
        [numthreads(256, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID, uniform Params p)
        {
            uint i = tid.x;
            float v = p.y[i];
            float4 v4 = float4(v, v + 1.0, v * 2.0, -v);
            int iv = p.iy[i];
            uint uv = p.uy[i];
            half hv = p.hy[i];
            float s = WaveActiveSum(v) + WaveActiveMax(v) + WaveActiveMin(v) + WaveActiveProduct(v) + WavePrefixSum(v);
            float4 s4 = WaveActiveSum(v4) + WaveActiveMax(v4) + WaveActiveMin(v4) + WavePrefixSum(v4) + WaveReadLaneAt(v4, 3);
            int si = WaveActiveSum(iv) + WaveActiveMax(iv) + WaveActiveMin(iv) + WavePrefixSum(iv);
            uint su = WaveActiveSum(uv) + WaveActiveMax(uv) + WaveActiveMin(uv) + WaveActiveCountBits(v > 0.0) + WavePrefixCountBits(v > 0.0);
            half sh = WaveActiveSum(hv) + WaveActiveMax(hv) + WaveActiveMin(hv);
            uint4 ballot = WaveActiveBallot(v > 1.0);
            if (WaveActiveAllTrue(v >= 0.0) || WaveActiveAnyTrue(v < -1.0))
            {
                s += WaveReadLaneFirst(v) + WaveReadLaneAt(v, (WaveGetLaneIndex() + 1) % WaveGetLaneCount());
            }
            if (v > 0.5)
            {
                // A reduction in divergent control flow: the active lanes in lane order.
                s += WaveActiveSum(v) + WavePrefixSum(v);
            }
            if (WaveIsFirstLane() || wave_first_lane())
            {
                s += wave_sum_f(v) + wave_max_f(v);
            }
            p.y[i] = s + s4.x + s4.y + s4.z + s4.w + float(sh);
            p.iy[i] = si;
            p.uy[i] = su + ballot.x + ballot.y + p.lanes;
        }
        """;

    [Theory]
    [InlineData("gfx90a")]
    [InlineData("gfx942")]
    [InlineData("gfx950")]
    public void EveryWaveOperationCompilesOverTheWholeWavefront(string architecture)
    {
        HipTestEnvironment.RequireHiprtc();
        var compiler = new SlangCompiler(new HiprtcTranslator(architecture));

        var kernel = compiler.Compile("wave64.slang", EveryWaveOperation, "main", ShaderTarget.HipCode, new Dictionary<string, string> { ["SG"] = "64" }, null, TestContext.Current.CancellationToken);

        HipTestEnvironment.AssertAmdGpuElf(HipTestEnvironment.CodeObject(kernel.Code));
    }

    /// <summary>
    /// The 64-lane forms read the hardware lane and AMD's 64-bit ballots: compiled without the HIP prelude (e.g. for CUDA, whose warps
    /// have 32 lanes) they stop at the <c>#error</c> rather than giving wrong results.
    /// </summary>
    [Fact]
    public void TheWave64FormsRefuseToCompileWithoutTheHipPrelude()
    {
        HipTestEnvironment.RequireHiprtc();
        // The translator puts the HIP prelude in front of every kernel: undefining SL_HIP stands for a compile without it.
        string source = SlangCompiler.CudaThreadsHeader + "64 1 1\n#undef SL_HIP\n" + ExtractPrelude()
            + "extern \"C\" __global__ void k(float* y) { y[threadIdx.x] = sl_w64_sum(y[threadIdx.x]); }\n";

        var e = Assert.Throws<KernelCompilationException>(() => new HiprtcTranslator("gfx942").Translate("w64.cu", "k", Encoding.UTF8.GetBytes(source)));

        Assert.Contains("64-lane subgroups", e.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("mi210", "gfx90a")]
    [InlineData("mi300x", "gfx942")]
    [InlineData("mi355x", "gfx950")]
    public async Task ProfileDeviceCompilesEveryKernelOfAWorkloadForWave64(string model, string architecture)
    {
        HipTestEnvironment.RequireHiprtc();
        var provider = new HipProvider();
        var profile = provider.CreateKnownProfile(model);

        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(profile, HipCodeTests.Workload) { DeviceOptions = new DeviceOptions { SubgroupSize = 64 } },
            TestContext.Current.CancellationToken);

        Assert.Equal("hsaco_" + architecture, portable.Format);
        Assert.NotEmpty(portable.Entries);
        Assert.All(portable.Entries.Values, code => HipTestEnvironment.AssertAmdGpuElf(HipTestEnvironment.CodeObject(code.Span)));
    }

    [Theory]
    [InlineData("gfx942", 32, true)]
    [InlineData("gfx942", 64, true)]
    [InlineData("gfx90a", 64, true)]
    [InlineData("gfx950", 64, true)]
    [InlineData("gfx1100", 32, true)]
    [InlineData("gfx1100", 64, false)]
    [InlineData("gfx942", 16, false)]
    [InlineData("gfx942", 128, false)]
    public void SubgroupSizesFollowTheWavefront(string architecture, int subgroupSize, bool supported)
        => Assert.Equal(supported, HipCodeGenerator.SupportsSubgroupSize(architecture, subgroupSize));

    [Fact]
    public void ProfileDeviceLowersForTheRequestedSubgroupSize()
    {
        var provider = new HipProvider();
        var profile = provider.CreateKnownProfile("mi300x");
        Assert.Equal(32, profile.SubgroupSize);

        using var device = new HipProfileDevice(profile, new DeviceOptions { SubgroupSize = 64 });

        Assert.Equal(64, device.Profile.SubgroupSize);
        Assert.Equal(profile.CodeTarget, device.Profile.CodeTarget);
        Assert.Equal(profile.Features, device.Profile.Features);
        Assert.Equal("64", device.ArtifactTargets[0].Descriptor[ArtifactDescriptorKeys.Subgroup]);
        using var defaultDevice = new HipProfileDevice(profile, new DeviceOptions());
        Assert.Equal("32", defaultDevice.ArtifactTargets[0].Descriptor[ArtifactDescriptorKeys.Subgroup]);

        // The cooperative-matrix fragments are 32-lane ones (MFMA forms, #2392): only the 32-lane lowering uses the matrix features.
        Assert.Contains(DeviceFeatures.MatrixF16, profile.Features);
        Assert.Contains(DeviceFeatures.MatrixF16, defaultDevice.EnabledFeatures);
        Assert.Contains(DeviceFeatures.MatrixF16, defaultDevice.ArtifactTargets[0].Descriptor[ArtifactDescriptorKeys.Features], StringComparison.Ordinal);
        foreach (var feature in HipDeviceProperties.MatrixFeatures)
        {
            Assert.DoesNotContain(feature, device.EnabledFeatures);
            Assert.DoesNotContain(feature, device.ArtifactTargets[0].Descriptor[ArtifactDescriptorKeys.Features], StringComparison.Ordinal);
        }

        Assert.Contains(DeviceFeatures.SubgroupOps, device.EnabledFeatures);
    }

    [Fact]
    public void RdnaRejectsSixtyFourLaneSubgroups()
    {
        var profile = new HipProvider().CreateKnownProfile("rx-7900-xtx");

        var e = Assert.Throws<ArgumentException>(() => new HipProfileDevice(profile, new DeviceOptions { SubgroupSize = 64 }));

        Assert.Contains("not 64", e.Message, StringComparison.Ordinal);
    }

    /// <summary>The C++ of wave64_hip.slang's prelude string (between <c>R"(</c> and <c>)"</c>).</summary>
    private static string ExtractPrelude()
    {
        string slang = KernelLibrary.ReadSource("wave64_hip.slang");
        int start = slang.IndexOf("R\"(", StringComparison.Ordinal) + 3;
        return slang[start..slang.IndexOf(")\"", start, StringComparison.Ordinal)];
    }
}
