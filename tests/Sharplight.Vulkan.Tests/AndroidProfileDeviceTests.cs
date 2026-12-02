using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The Android-profile kernels (#710, <see cref="AndroidProfileTests"/>) run on a real driver with mobile limits (#748): the Mesa
/// llvmpipe (lavapipe) or RADV device, opened with every matrix feature, f16 arithmetic and integer dot products disabled and the
/// workgroup hint of a phone (<c>concurrent_workgroups</c> 64), runs the decoder layers (f16 / Q8_0 / Q4_0 / Q4_K / Q6_K weights,
/// a 64-row prompt then a 1-row decode step over the cache) and the vision graph, compared with the CPU provider.
/// </summary>
/// <remarks>
/// <para>
/// Subgroup sizes: the device setting <c>subgroup_size</c> pins another size of the driver's range through
/// <c>VK_EXT_subgroup_size_control</c>. llvmpipe reports one size, its vector width: 8 at 256 bits (the default on AVX2), 16 at
/// 512 bits (<c>LP_NATIVE_VECTOR_WIDTH=512</c> in the test process's environment: the Mali class); RADV runs 32 and 64 (Xclipse, Adreno's
/// default). 128 (Adreno wave128) needs a driver with that range; no desktop Mesa driver has it. A size no device covers skips.
/// llvmpipe at 512 bits before Mesa 27 aborts the process while it JIT-compiles the SIMT gemm ("stack smashing detected": the NIR
/// translator's <c>lp_build_pack</c> in <c>lp_bld_nir_soa.c</c> writes 2 x 16 shuffle indices into a 16-entry array; fixed by Mesa commit
/// 06cfd2aee, "gallivm: size NIR pack shuffles for two entries per lane", on main for 27.0, not in 26.3.1). Such drivers are skipped
/// (<see cref="MesaPackOverflow"/>); with Mesa main built locally the 16 case passes (#761, docs/android.md "Vulkan mobile profiles").
/// </para>
/// <para>
/// Shared memory: the <c>max_shared_memory</c> device setting caps it at 16 KiB, the PowerVR class's (and the Vulkan minimum), so the
/// lowering picks the tiles a 16 KiB device can hold.
/// </para>
/// <para>
/// Only llvmpipe and RADV take part (the issue's Mesa drivers on any Linux host; CI's lavapipe), not the GPU under test: these
/// checks are about the mobile-limited lowering, not the device's fast paths. The test output lists the sizes each case ran.
/// </para>
/// </remarks>
public sealed class AndroidProfileDeviceTests
{
    /// <summary>The features a phone's driver lacks: every cooperative-matrix form, f16 / bf16 / fp8 arithmetic, integer dot products.</summary>
    internal static readonly IReadOnlyList<string> MobileDisabledFeatures =
    [
        DeviceFeatures.MatrixF16, DeviceFeatures.MatrixF16Small, DeviceFeatures.MatrixBF16, DeviceFeatures.MatrixInt8, DeviceFeatures.MatrixFp8,
        DeviceFeatures.MatrixWorkgroup, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.BFloat16, DeviceFeatures.Float8,
        DeviceFeatures.IntDot,
    ];

    private static readonly DataType[] s_weightTypes = [DataType.F16, DataType.Q8_0, DataType.Q4_0, DataType.Q4_K, DataType.Q6_K];

    /// <summary>Subgroup size (0: the driver's default) and shared-memory cap (0: none).</summary>
    public static TheoryData<int, int> Cases()
    {
        var data = new TheoryData<int, int>();
        foreach (int size in new[] { 0, 16, 32, 64, 128 })
        {
            data.Add(size, 0);
        }

        data.Add(0, 16384);
        data.Add(32, 16384);
        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void MobileLimitedKernelsMatchTheCpu(int subgroupSize, int sharedMemory)
    {
        Assert.SkipUnless(TestSwitches.Provider == "vulkan", "Runs Vulkan devices; the provider under test is " + TestSwitches.Provider);
        var provider = new VulkanProvider();
        var availability = provider.CheckAvailability();
        Assert.SkipUnless(availability.IsAvailable, "Vulkan: " + availability.Reason);
        var devices = provider.GetDevices().Where(IsMesaReference).Where(d => Covers(d, subgroupSize)).ToList();
        Assert.SkipWhen(devices.Count == 0, subgroupSize == 0 ? "No llvmpipe or RADV device"
            : $"No llvmpipe or RADV device runs subgroups of {subgroupSize} (llvmpipe: LP_NATIVE_VECTOR_WIDTH=512 for 16; RADV: 32 and 64)");

        var output = TestContext.Current.TestOutputHelper;
        var crashing = devices.Where(MesaPackOverflow).ToList();
        devices = [.. devices.Except(crashing)];
        if (devices.Count == 0)
        {
            Assert.Skip($"{crashing[0].Name} (Mesa {MesaVersion(crashing[0])}) at 16 lanes aborts the process in lp_build_pack before Mesa 27"
                + " (commit 06cfd2aee): run with a newer lavapipe (docs/android.md, #761)");
        }

        foreach (var info in devices)
        {
            var options = new DeviceOptions();
            options.DisabledFeatures.UnionWith(MobileDisabledFeatures);
            options.Settings["concurrent_workgroups"] = "64";
            if (subgroupSize != 0)
            {
                options.Settings["subgroup_size"] = subgroupSize.ToString(CultureInfo.InvariantCulture);
            }

            if (sharedMemory != 0)
            {
                options.Settings["max_shared_memory"] = sharedMemory.ToString(CultureInfo.InvariantCulture);
            }

            using var device = (VulkanDevice)provider.OpenDevice(info, options);
            Assert.Empty(device.EnabledFeatures.Intersect(MobileDisabledFeatures));
            Assert.Equal(subgroupSize == 0 ? device.Phys.SubgroupSize : (uint)subgroupSize, device.SubgroupSize);
            Assert.Equal(device.SubgroupSize.ToString(CultureInfo.InvariantCulture), device.Info.Capabilities["subgroup_size"]);
            Assert.Equal((int)device.SubgroupSize, device.Code.SubgroupSize);
            Assert.Equal(64, device.Code.ConcurrentWorkgroups);
            if (sharedMemory != 0)
            {
                Assert.Equal(sharedMemory.ToString(CultureInfo.InvariantCulture), device.Info.Capabilities["max_shared_memory"]);
                Assert.Equal(sharedMemory, device.Code.MaxSharedMemory);
            }

            string what = $"{info.Name} subgroup {device.SubgroupSize}" + (sharedMemory != 0 ? $" shared {sharedMemory / 1024} KiB" : "");
            foreach (var type in s_weightTypes)
            {
                var g = AndroidProfileTests.DecoderLayer(type);
                Diff.Check("android-decoder", g, DecoderSteps(g), atol: 2e-4, rtol: 2e-2, maxTokens: 64, ctx: 128, what: $"{type.Name} {what}", device: device);
            }

            var vision = AndroidProfileTests.VisionGraph();
            var image = vision.Inputs.Single();
            Diff.Check("android-vision", vision, [new Step(1, 0, (image, Rnd.F(1 * 3 * 32 * 32, 748)))], atol: 2e-4, rtol: 2e-2, what: what, device: device);
            output?.WriteLine($"ran: {what} ({device.Phys.MinSubgroupSize}-{device.Phys.MaxSubgroupSize})");
        }
    }

    /// <summary>A device setting <c>subgroup_size</c> outside the driver's range fails the open instead of running other kernels.</summary>
    [Fact]
    public void SubgroupSizeOutsideTheRangeIsRefused()
    {
        Assert.SkipUnless(TestSwitches.Provider == "vulkan", "Runs Vulkan devices; the provider under test is " + TestSwitches.Provider);
        var provider = new VulkanProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No Vulkan");
        var info = provider.GetDevices().FirstOrDefault(IsMesaReference);
        Assert.SkipWhen(info is null, "No llvmpipe or RADV device");
        var options = new DeviceOptions();
        options.Settings["subgroup_size"] = "256";
        Assert.Throws<ArgumentException>(() => provider.OpenDevice(info, options));
        options.Settings["subgroup_size"] = "24";
        Assert.Throws<ArgumentException>(() => provider.OpenDevice(info, options));
    }

    /// <summary>A 64-row prompt, then one decode row reading the 64 cached rows.</summary>
    private static Step[] DecoderSteps(ComputeGraph g)
    {
        var ids = g.Inputs.Single(v => v.Name == "ids");
        var pos = g.Inputs.Single(v => v.Name == "pos");
        var rnd = new Random(748);
        int[] Ids(int n) => [.. Enumerable.Range(0, n).Select(_ => rnd.Next(1024))];
        int[] Positions(int past, int n) => [.. Enumerable.Range(past, n)];
        return [new Step(64, 0, (ids, Ids(64)), (pos, Positions(0, 64))), new Step(1, 64, (ids, Ids(1)), (pos, Positions(64, 1)))];
    }

    private static bool IsMesaReference(DeviceInfo device)
        => device.Name.Contains("llvmpipe", StringComparison.OrdinalIgnoreCase) || device.Name.Contains("RADV", StringComparison.Ordinal);

    /// <summary>
    /// llvmpipe at 16 lanes (<c>LP_NATIVE_VECTOR_WIDTH=512</c>) of a Mesa before 27.0: its NIR <c>lp_build_pack</c> overflows a stack
    /// array while compiling the SIMT gemm and the process aborts (#761), so such a device is never opened. lavapipe's
    /// <c>driverVersion</c> is the Mesa version in <c>VK_MAKE_VERSION</c> form; main builds of 27.0-devel report 26.99.99 and count as
    /// fixed (the few from before 2026-10-14 are not).
    /// </summary>
    private static bool MesaPackOverflow(DeviceInfo device)
        => device.Name.Contains("llvmpipe", StringComparison.OrdinalIgnoreCase)
           && device.Capabilities.GetValueOrDefault("subgroup_size_range", "").Split('-') is [_, var max] && int.TryParse(max, out int lanes) && lanes >= 16
           && uint.TryParse(device.Driver, out uint version) && version < ((26u << 22) | (99u << 12));

    private static string MesaVersion(DeviceInfo device)
        => uint.TryParse(device.Driver, out uint v) ? $"{v >> 22}.{(v >> 12) & 0x3FF}.{v & 0xFFF}" : device.Driver;

    private static bool Covers(DeviceInfo device, int size)
    {
        if (size == 0)
        {
            return true;
        }

        var range = device.Capabilities.GetValueOrDefault("subgroup_size_range", "").Split('-');
        return range.Length == 2 && int.TryParse(range[0], out int min) && int.TryParse(range[1], out int max) && size >= min && size <= max
            && (device.Features.Contains(DeviceFeatures.SubgroupSizeControl) || device.Capabilities.GetValueOrDefault("subgroup_size") == size.ToString(CultureInfo.InvariantCulture));
    }
}
