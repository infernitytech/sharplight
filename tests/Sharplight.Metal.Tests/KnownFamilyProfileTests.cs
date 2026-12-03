using Sharplight.Runtime;

namespace Sharplight.Metal.Tests;

/// <summary>
/// Profiles of Apple GPU families that are not present (<see cref="IKnownDeviceCatalog"/> on <see cref="MetalProvider"/>, #252): built from the
/// family table on any OS, their code tier equals what a live Mac of the family asks for. Only the last test needs a Mac with a Metal GPU.
/// </summary>
public sealed class KnownFamilyProfileTests
{
    [Fact]
    public void FamilyIdsAreUniqueLowerCaseAndQualified()
    {
        var known = new MetalProvider().KnownDevices;

        Assert.Equal(["apple7", "apple8", "apple9", "apple10"], known.Select(d => d.Id));
        Assert.All(known, d =>
        {
            Assert.Equal("metal", d.Provider);
            Assert.Equal("metal:" + d.Id, d.QualifiedId);
            Assert.Empty(d.OptionalFeatures);
            Assert.Equal(new MetalProvider().CreateKnownProfile(d.Id).Name, d.Name);
        });
    }

    [Theory]
    [InlineData("apple7", 7)]
    [InlineData("APPLE9", 9)]
    [InlineData("apple10", 10)]
    public void ProfileHasTheCodeGenerationOfEveryAppleGpu(string id, int generation)
    {
        var provider = new MetalProvider();

        var profile = provider.CreateKnownProfile(id);

        Assert.Equal("metal", profile.Provider);
        Assert.Equal("Apple", profile.Vendor);
        Assert.Equal(DeviceKind.IntegratedGpu, profile.Kind);
        Assert.Equal("metal", profile.CodeTarget);
        Assert.Equal(32, profile.SubgroupSize);
        Assert.Equal(32768, profile.MaxSharedMemory);
        Assert.Equal(64, profile.ConcurrentWorkgroups);
        Assert.Equal(0, profile.TotalMemory);
        Assert.Equal([DeviceFeatures.Float16, DeviceFeatures.IntDot, DeviceFeatures.MatrixF16Small, DeviceFeatures.SubgroupOps], profile.Features);
        Assert.Equal(generation.ToString(System.Globalization.CultureInfo.InvariantCulture), profile.Properties["apple_family"]);
        Assert.Equal("metal:" + id.ToLowerInvariant(), profile.Properties["known_device"]);
        Assert.Equal("13.0", profile.Properties["os_version"]);
        Assert.Equal("False", profile.Properties["metal4"]);
        Assert.False(profile.Properties.ContainsKey("registry_id"));
        Assert.False(profile.Properties.ContainsKey("architecture"));
        Assert.True(provider.CanCompileFor(profile));
    }

    [Fact]
    public void DriverIsTheMacOsVersionAndDisabledFeaturesApply()
    {
        var options = new KnownDeviceOptions { Driver = "26" };
        options.DisabledFeatures.Add(DeviceFeatures.MatrixF16Small);

        var profile = new MetalProvider().CreateKnownProfile("apple8", options);

        Assert.Equal("26.0", profile.Properties["os_version"]);
        Assert.Equal("True", profile.Properties["metal4"]);
        Assert.DoesNotContain(DeviceFeatures.MatrixF16Small, profile.Features);
        var copy = DeviceProfile.FromJson(profile.ToJson());
        Assert.Equal(profile.Features, copy.Features);
        Assert.Equal(profile.Properties["known_device"], copy.Properties["known_device"]);
    }

    [Theory]
    [InlineData("apple7", "14.5", false)]
    [InlineData("apple7", "15.0", true)]
    [InlineData("apple10", "26", true)]
    public void CoherentDeviceMemoryNeedsMacOS15(string id, string driver, bool coherent)
    {
        // MSL 3.2 (coherent(device), device-scope fences) compiles from macOS 15 on: split-K decode attention merges its key ranges in
        // the decode launch there (#934), and such profiles get their own code tier.
        var provider = new MetalProvider();
        var profile = provider.CreateKnownProfile(id, new KnownDeviceOptions { Driver = driver });

        Assert.Equal(coherent, profile.Features.Contains(DeviceFeatures.CoherentDeviceMemory));
    }

    [Theory]
    [InlineData("apple7", "26", false)]
    [InlineData("apple9", "27.1", false)]
    [InlineData("apple10", "15.4", false)]
    [InlineData("apple10", "26", true)]
    public void TensorOpsNeedMetal4AndAFamilyWithMatrixUnits(string id, string driver, bool tensorOps)
    {
        // Metal 4 tensor operations (matmul2d) beat simdgroup matrices only on the matrix units of GPU family 10 (M5 / M6), and the
        // headers need macOS 26; such profiles get their own code tier (gemm_sg multiplies on matmul2d there).
        var provider = new MetalProvider();
        var profile = provider.CreateKnownProfile(id, new KnownDeviceOptions { Driver = driver });

        Assert.Equal(tensorOps, profile.Features.Contains(DeviceFeatures.MatrixTensorOps));
        Assert.Equal(tensorOps.ToString(), profile.Properties["tensor_ops"]);
        using var device = new MetalProfileDevice(profile, new DeviceOptions());
        // macOS 15 without Metal 4: the same coherent device memory as every driver above (#934), no tensor operations.
        using var plain = new MetalProfileDevice(provider.CreateKnownProfile(id, new KnownDeviceOptions { Driver = "15.0" }), new DeviceOptions());
        Assert.Equal(tensorOps, Assert.Single(device.ArtifactTargets).ToString() != Assert.Single(plain.ArtifactTargets).ToString());
    }

    [Theory]
    [InlineData("apple6", null, null)]
    [InlineData("m1", null, null)]
    [InlineData("apple7", "12.7", null)]
    [InlineData("apple7", "fifteen", null)]
    [InlineData("apple7", "15.1.2.3", null)]
    [InlineData("apple7", null, DeviceFeatures.LibraryGemm)]
    public void RejectsUnknownFamiliesDriversAndOptionalFeatures(string id, string? driver, string? optional)
    {
        var options = new KnownDeviceOptions { Driver = driver };
        if (optional is not null)
        {
            options.OptionalFeatures.Add(optional);
        }

        Assert.Throws<ArgumentException>(() => new MetalProvider().CreateKnownProfile(id, options));
    }

    [Fact]
    public void UnifiedMemoryDevicesReserveHalfTheDefault()
    {
        // #1297: the working set is already the system's headroom figure and Metal has no library workspaces, so a placement keeps 512 MiB
        // free on unified memory instead of 1 GiB; a profile reports what the live device does.
        var provider = new MetalProvider();
        using var profiled = new MetalProfileDevice(provider.CreateKnownProfile("apple10"), new DeviceOptions());
        Assert.Equal(512L << 20, profiled.Info.PlacementReserveBytes);
        Assert.Equal(512L << 20, PlacementOptions.DefaultReserveFor([new DeviceSlot { Device = profiled }]));
        Assert.Equal(0, MetalDeviceProperties.PlacementReserveBytesOf(DeviceKind.DiscreteGpu));
        if (provider.CheckAvailability().IsAvailable)
        {
            var live = provider.GetDevices()[0];
            Assert.Equal(live.Kind == DeviceKind.IntegratedGpu ? 512L << 20 : 0, live.PlacementReserveBytes);
        }
    }

    [Fact]
    public void FamiliesShareOneCodeTier()
    {
        // MSL precompiled for one family serves every Apple-silicon Mac: the code tier descriptor (what stored sets are matched on) is the same
        // (at the default macOS 13; from macOS 26 on family 10 adds matrix_tensor_ops, TensorOpsNeedMetal4AndAFamilyWithMatrixUnits).
        var provider = new MetalProvider();
        var descriptors = provider.KnownDevices.Select(d =>
        {
            using var device = new MetalProfileDevice(provider.CreateKnownProfile(d.Id), new DeviceOptions());
            return Assert.Single(device.ArtifactTargets).ToString();
        }).Distinct().ToList();

        Assert.Single(descriptors);
    }

    [Fact]
    public void ProfileMatchesTheLiveDevicesCodeTier()
    {
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        using var live = (MetalDevice)provider.OpenDevice(provider.GetDevices()[0]);
        var liveProfile = live.CreateProfile();
        int generation = int.Parse(liveProfile.Properties["apple_family"], System.Globalization.CultureInfo.InvariantCulture);
        var family = MetalKnownFamilies.All.FirstOrDefault(f => f.Generation == generation);
        Assert.SkipWhen(family is null, $"{liveProfile.Name} is not an Apple-silicon family the catalog lists (apple_family {generation}).");

        // The live OS version: from macOS 26 on, family 10 has Metal 4 tensor operations (a code tier of its own).
        var os = Environment.OSVersion.Version;
        var known = provider.CreateKnownProfile(family!.Id, new KnownDeviceOptions { Driver = $"{os.Major}.{os.Minor}" });

        Assert.Equal(liveProfile.CodeTarget, known.CodeTarget);
        Assert.Equal(liveProfile.SubgroupSize, known.SubgroupSize);
        Assert.Equal(liveProfile.MaxSharedMemory, known.MaxSharedMemory);
        Assert.Equal(liveProfile.Features, known.Features);
        Assert.Equal(liveProfile.SubmissionBudgetMs, known.SubmissionBudgetMs);
        Assert.Equal(liveProfile.ConcurrentWorkgroups, known.ConcurrentWorkgroups);
        foreach (var key in new[] { "apple_family", "metal3", "metal4", "tensor_ops", "mac2", "argument_buffers_tier", "unified_memory", "max_shared_memory", "max_threads_per_threadgroup", "subgroup_size" })
        {
            Assert.Equal(liveProfile.Properties[key], known.Properties[key]);
        }

        var liveCode = live.ArtifactTargets.Single(t => t.Tier == ArtifactTiers.Code);
        using var profileDevice = new MetalProfileDevice(known, new DeviceOptions());
        Assert.Equal(liveCode.ToString(), Assert.Single(profileDevice.ArtifactTargets).ToString());
    }
}
