using Sharplight.Runtime;

namespace Sharplight.Hip.Tests;

/// <summary>
/// The HIP provider's device list and known models (#2065). Without the HIP runtime or an AMD GPU (every agent machine) the provider
/// reports itself unavailable and lists nothing, without throwing.
/// </summary>
public sealed class HipProviderTests
{
    [Fact]
    public void ReportsItselfUnavailableWithAReason()
    {
        using var provider = new HipProvider();

        var availability = provider.CheckAvailability();

        Assert.False(availability.IsAvailable);
        Assert.False(string.IsNullOrWhiteSpace(availability.Reason));
        Assert.All(provider.GetDevices(), d => Assert.Equal("hip", d.Provider));
        Assert.Equal("hsaco", provider.PortableCodeFormat);
    }

    [Fact]
    public void OpeningADeviceIsNotSupportedYet()
    {
        using var provider = new HipProvider();
        var device = new DeviceInfo { Provider = "hip", Index = 0, Name = "AMD Radeon RX 7900 XTX", Kind = DeviceKind.DiscreteGpu };

        Assert.Throws<NotSupportedException>(() => provider.OpenDevice(device));
        Assert.Throws<ArgumentException>(() => provider.OpenDevice(device with { Provider = "vulkan" }));
    }

    [Fact]
    public void ModelIdsAreUniqueLowerCaseAndQualified()
    {
        var known = new HipProvider().KnownDevices;

        Assert.NotEmpty(known);
        Assert.Equal(known.Count, known.Select(d => d.Id).Distinct(StringComparer.OrdinalIgnoreCase).Count());
        Assert.All(known, d =>
        {
            Assert.Equal("hip", d.Provider);
            Assert.Equal(d.Id.ToLowerInvariant(), d.Id);
            Assert.Equal("hip:" + d.Id, d.QualifiedId);
        });
    }

    [Fact]
    public void ProfileFollowsTheModelsSpecification()
    {
        var provider = new HipProvider();

        var profile = provider.CreateKnownProfile("RX-7900-XTX");

        Assert.Equal("hip", profile.Provider);
        Assert.Equal("AMD Radeon RX 7900 XTX", profile.Name);
        Assert.Equal("AMD", profile.Vendor);
        Assert.Equal("hsaco_gfx1100", profile.CodeTarget);
        Assert.Equal(32, profile.SubgroupSize);
        Assert.Equal(64 * 1024, profile.MaxSharedMemory);
        Assert.Equal(24L << 30, profile.TotalMemory);
        Assert.Equal("96", profile.Properties["compute_units"]);
        Assert.Equal("gfx1100", profile.Properties["gfx_arch"]);
        Assert.Equal("hip:rx-7900-xtx", profile.Properties["known_device"]);
        Assert.False(profile.Properties.ContainsKey("pci_bus_id"));
        Assert.Equal(HipDeviceProperties.Features("gfx1100").Order(StringComparer.Ordinal), profile.Features);
        Assert.True(provider.CanCompileFor(profile));
        var copy = DeviceProfile.FromJson(profile.ToJson());
        Assert.Equal(profile.CodeTarget, copy.CodeTarget);
        Assert.Equal(profile.Features, copy.Features);
    }

    /// <summary>
    /// The matrix forms of the cooperative-matrix kernels: WMMA on RDNA 3 / 3.5 / 4 (#2076), MFMA on CDNA (#2392) list the matrix features,
    /// RDNA 2 does not.
    /// </summary>
    [Theory]
    [InlineData("gfx1100", true, false)]
    [InlineData("gfx1151", true, false)]
    [InlineData("gfx1201", true, false)]
    [InlineData("gfx1030", false, false)]
    [InlineData("gfx908", false, true)]
    [InlineData("gfx90a", false, true)]
    [InlineData("gfx942", false, true)]
    [InlineData("gfx950", false, true)]
    public void MatrixFeaturesFollowTheMatrixCores(string architecture, bool wmma, bool mfma)
    {
        var features = HipDeviceProperties.Features(architecture);

        Assert.Equal(wmma, HipDeviceProperties.HasWmma(architecture));
        Assert.Equal(mfma, HipDeviceProperties.HasMfma(architecture));
        foreach (var feature in new[] { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixBF16, DeviceFeatures.MatrixInt8, DeviceFeatures.MatrixMmaLayout })
        {
            Assert.Equal(wmma || mfma, features.Contains(feature));
        }

        Assert.DoesNotContain(DeviceFeatures.MatrixFp8, features);
        Assert.Contains(DeviceFeatures.SubgroupOps, features);
    }

    [Fact]
    public void IntegratedModelIsAnIntegratedGpu()
    {
        var profile = new HipProvider().CreateKnownProfile("radeon-8060s");

        Assert.Equal(DeviceKind.IntegratedGpu, profile.Kind);
        Assert.Equal("hsaco_gfx1151", profile.CodeTarget);
    }

    [Theory]
    [InlineData("hip", "hsaco_gfx1201", true)]
    [InlineData("hip", "hsaco_gfx1030", true)]
    // CDNA (wave64): the kernels run as two logical 32-lane warps per wavefront.
    [InlineData("hip", "hsaco_gfx90a", true)]
    [InlineData("hip", "hsaco_gfx942", true)]
    [InlineData("hip", "hsaco_gfx950", true)]
    // GCN (Vega) and older wave64 GPUs are not compiled for.
    [InlineData("hip", "hsaco_gfx906", false)]
    [InlineData("hip", "ptx_89", false)]
    [InlineData("cuda", "hsaco_gfx1100", false)]
    public void CompilesForRdnaAndCdnaTargets(string provider, string codeTarget, bool expected)
    {
        var profile = new DeviceProfile { Provider = provider, Name = "x", CodeTarget = codeTarget, SubgroupSize = 32, MaxSharedMemory = 65536 };

        Assert.Equal(expected, new HipProvider().CanCompileFor(profile));
    }

    [Fact]
    public void UnknownModelsAndOptionalFeaturesAreRejected()
    {
        var provider = new HipProvider();
        var options = new KnownDeviceOptions();
        options.OptionalFeatures.Add(DeviceFeatures.LibraryGemm);

        Assert.Throws<ArgumentException>(() => provider.CreateKnownProfile("rtx-4090"));
        Assert.Throws<ArgumentException>(() => provider.CreateKnownProfile("rx-7900-xtx", options));
    }

    [Theory]
    [InlineData("gfx90a:sramecc+:xnack-", "gfx90a")]
    [InlineData("gfx1100", "gfx1100")]
    public void ArchitectureDropsTargetFeatures(string gcnArchName, string expected)
        => Assert.Equal(expected, HipDeviceProperties.BaseArchitecture(gcnArchName));

    [Fact]
    public void RuntimeVersionIsMajorDotMinor() => Assert.Equal("7.1", HipDeviceProperties.RuntimeVersionText(70_151_234));

    [Fact]
    public void RdnaAndCdnaDevicesAreSupportedOlderGcnIsNot()
    {
        var mi300 = new HipDeviceProperties { Name = "AMD Instinct MI300X", Architecture = "gfx942", WarpSize = 64 };
        var w7900 = new HipDeviceProperties { Name = "AMD Radeon PRO W7900", Architecture = "gfx1100", WarpSize = 32 };
        var vega = new HipDeviceProperties { Name = "AMD Radeon VII", Architecture = "gfx906", WarpSize = 64 };

        Assert.Null(mi300.Unsupported);
        Assert.Null(w7900.Unsupported);
        Assert.NotNull(vega.Unsupported);
    }

    [Fact]
    public void InstinctProfilesLowerFor32LaneSubgroups()
    {
        var provider = new HipProvider();

        var profile = provider.CreateKnownProfile("mi300x");

        Assert.Equal("AMD Instinct MI300X", profile.Name);
        Assert.Equal("hsaco_gfx942", profile.CodeTarget);
        Assert.Equal(32, profile.SubgroupSize);
        Assert.Equal("32", profile.Properties["subgroup_size"]);
        Assert.Equal("64", profile.Properties["wavefront_size"]);
        Assert.Equal(192L << 30, profile.TotalMemory);
        Assert.True(provider.CanCompileFor(profile));
        Assert.Equal("hsaco_gfx950", provider.CreateKnownProfile("mi355x").CodeTarget);
        Assert.Equal(DeviceKind.IntegratedGpu, provider.CreateKnownProfile("mi300a").Kind);
    }
}
