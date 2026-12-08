using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Metal;
using Sharplight.WebGpu;
using System.Runtime.ExceptionServices;
using Sharplight.Runtime;
using Vortice.Vulkan;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Device access: the GPU under test is a Vulkan device, or a Metal or CUDA device with <c>SHARPLIGHT_TEST_PROVIDER=metal|cuda</c>; tests skip when it
/// is not available.
/// </summary>
internal static class Gpu
{
    /// <summary>
    /// <c>SHARPLIGHT_TEST_PROVIDER=webgpu-profile</c>: a compile-only WebGPU device of the profile in <c>SHARPLIGHT_TEST_WEBGPU_PROFILE</c>
    /// (a device profile JSON, e.g. the one tools/webgpu-browser/run.sh reads from Chrome). Tests compile their graphs to WGSL and fail where
    /// they run them: with <c>SHARPLIGHT_DUMP_KERNELS</c> the suite dumps the WGSL of every kernel it compiles for tools/webgpu-browser/check-wgsl.sh.
    /// </summary>
    internal const string WebGpuProfileProvider = "webgpu-profile";

    private static readonly Lock s_gpuLock = new();
    private static (IComputeDevice? Dev, string Reason)? s_gpu;
    private static int s_deviceLost;
    private static int s_reopened;
    private static string? s_lostIn;
    private static int s_lossReported;
    private static string? s_lostAt;

    static Gpu()
    {
        AppDomain.CurrentDomain.FirstChanceException += NoteDeviceLoss;
    }

    /// <summary>
    /// A Vulkan call of any test reported a lost device: the shared device is replaced at the next access. A lost device fails every
    /// later submission, so without this one loss failed every test after it (MoltenVK core run 46533017556: 247 of 1107, #580).
    /// On a portability-subset device (MoltenVK) it is not replaced: after a GPU hang the Metal compiler fails every pipeline of a new
    /// device too ("Compute pipeline compile failed (Error code 2)"), and run 46580809122 hung twice more and crashed (SIGSEGV) after
    /// three reopens, leaving no result file (#588). There <see cref="Require"/> fails every later test at once instead.
    /// </summary>
    private static void NoteDeviceLoss(object? sender, FirstChanceExceptionEventArgs e)
    {
        // Since #649 / #668 the providers throw DeviceLostException; a VkException only from calls outside the device's checks.
        if (e.Exception is DeviceLostException or VkException { Result: VkResult.ErrorDeviceLost })
        {
            if (Interlocked.CompareExchange(ref s_lostIn, TestContext.Current.Test?.TestDisplayName ?? "(outside a test)", null) is null)
            {
                // How much the process had compiled when it lost the device (#594: MoltenVK core lost it after about 6000 pipelines,
                // in a different test once the first one was skipped).
                Volatile.Write(ref s_lostAt, PipelinesAtLoss());
            }

            Volatile.Write(ref s_deviceLost, 1);
        }
    }

    /// <summary>The shared device, opened on first use and opened again after a device loss.</summary>
    private static (IComputeDevice? Dev, string Reason) Shared
    {
        get
        {
            lock (s_gpuLock)
            {
                if (s_gpu is null)
                {
                    Interlocked.Exchange(ref s_deviceLost, 0);
                    s_gpu = OpenDevice(null);
                }
                else if (Volatile.Read(ref s_deviceLost) == 1 && s_gpu.Value.Dev is { } lost && Recovers(lost)
                         && Interlocked.Exchange(ref s_deviceLost, 0) == 1)
                {
                    // The lost device stays open (a test running in parallel may still hold it); DeviceTeardown disposes it after the
                    // last test. The line matches tools/xunit-run.py's driver errors, so CI's "xunit-trace" notice counts the losses.
                    int count = Interlocked.Increment(ref s_reopened);
                    Console.WriteLine($"VK_ERROR_DEVICE_LOST: the device under test was lost in {Interlocked.Exchange(ref s_lostIn, null)} ({Volatile.Read(ref s_lostAt)}); later tests open a new one ({count} so far)");
                    s_gpu = OpenDevice(null);
                }

                return s_gpu.Value;
            }
        }
    }

    /// <summary>The pipelines the shared device held and the process had created when the device was lost, for the loss's console line.</summary>
    private static string PipelinesAtLoss()
    {
        // A first-chance handler: never wait for the device lock (its holder may be the thread that threw).
        string held = "";
        if (s_gpuLock.TryEnter())
        {
            try
            {
                held = s_gpu?.Dev is VulkanDevice vulkan ? $"{vulkan.PipelineCount} pipelines on the device, " : "";
            }
            finally
            {
                s_gpuLock.Exit();
            }
        }

        return $"{held}{PipelineStatistics.Created} created by the process";
    }

    /// <summary>
    /// True when a new device can replace a lost one: not on portability-subset devices (MoltenVK), where the Metal compiler fails
    /// every pipeline after a GPU hang, also of a new device (#588).
    /// </summary>
    private static bool Recovers(IComputeDevice dev) => !IsPortabilitySubset(dev);

    private static bool IsPortabilitySubset(IComputeDevice dev)
        => dev.Info.Capabilities.TryGetValue("portability_subset", out var value) && value == "True";

    /// <summary>
    /// True when the GPU under test is a Vulkan portability-subset device (MoltenVK, which runs the kernels on Metal through
    /// SPIRV-Cross), false when it is another device or unavailable.
    /// </summary>
    public static bool PortabilitySubset => Device is { } dev && IsPortabilitySubset(dev);

    /// <summary>Opens another device of the provider under test (the same GPU) with <paramref name="options"/>; the caller disposes it.</summary>
    public static IComputeDevice Open(DeviceOptions options)
    {
        Require();
        return OpenDevice(options).Dev ?? throw new InvalidOperationException("The GPU under test could not be opened again.");
    }

    private static (IComputeDevice? Dev, string Reason) OpenDevice(DeviceOptions? options)
    {
        try
        {
            if (TestSwitches.Provider == WebGpuProfileProvider)
            {
                // Compile-only: every kernel a test compiles reaches WGSL (and SHARPLIGHT_DUMP_KERNELS) for the profile; running fails (#2146).
                string path = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_WEBGPU_PROFILE")
                    ?? throw new InvalidOperationException("SHARPLIGHT_TEST_PROVIDER=webgpu-profile needs SHARPLIGHT_TEST_WEBGPU_PROFILE=<profile.json>.");
                return (new WebGpuProfileDevice(DeviceProfile.Load(path), options ?? new DeviceOptions()), "");
            }

            IExecutionProvider p = TestSwitches.Provider switch
            {
                MetalProvider.ProviderName => new MetalProvider(),
                CudaProvider.ProviderName => new CudaProvider(),
                // The fallback (software) adapter unless SHARPLIGHT_WEBGPU_TEST_GPU=1: wgpu sees every GPU of the machine through Vulkan.
                WebGpuProvider.ProviderName => new WebGpuProvider(new WebGpuProviderOptions
                {
                    ForceFallbackAdapter = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_TEST_GPU") != true,
                }),
                _ => new VulkanProvider(),
            };
            var av = p.CheckAvailability();
            if (!av.IsAvailable)
            {
                return (null, av.Reason);
            }
            var devs = p.GetDevices();
            var dev = TestSwitches.DeviceIndex is { } index && index >= 0 && index < devs.Count ? devs[index]
                : devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
            if (dev is null)
            {
                return (null, $"no {p.Name} device");
            }

            // One GPU for every slot of the Mac mini (Metal or MoltenVK): wait until no other test run or benchmark uses it (#1898).
            Sharplight.Testing.GpuLock.Acquire();
            return (options is null ? p.OpenDevice(dev) : p.OpenDevice(dev, options), "");
        }
        catch (Exception e)
        {
            return (null, e.Message);
        }
    }

    private static readonly Lazy<IComputeDevice> s_cpu = new(() =>
    {
        var provider = new CpuProvider();
        return provider.OpenDevice(provider.GetDevices()[0]);
    });

    public static IComputeDevice Cpu => s_cpu.Value;

    /// <summary>The start of <see cref="Require"/>'s skip reason when the device under test cannot be opened (checked in child runs, #2161).</summary>
    public const string UnavailablePrefix = "No usable ";

    /// <summary>The GPU under test, or null when unavailable.</summary>
    public static IComputeDevice? Device => Shared.Dev;

    /// <summary>
    /// The compute units (SMs) the GPU under test reports (capability <c>compute_units</c>), or 0 when unknown: the lowering sizes
    /// waves and stream-K launches by them.
    /// </summary>
    public static int ComputeUnits
        => Device?.Info.Capabilities.TryGetValue("compute_units", out var text) is true && int.TryParse(text, System.Globalization.CultureInfo.InvariantCulture, out int units)
            ? units : 0;

    /// <summary>
    /// Skips the test without a GPU under test; fails it when a portability-subset device was lost earlier (MoltenVK does not
    /// recover from a GPU hang, see <see cref="NoteDeviceLoss"/>).
    /// </summary>
    public static void Require()
    {
        Assert.SkipUnless(Device is not null, $"{UnavailablePrefix}{TestSwitches.Provider} device: " + Shared.Reason);
        if (Volatile.Read(ref s_deviceLost) == 1 && Device is { } dev && !Recovers(dev))
        {
            if (Interlocked.Exchange(ref s_lossReported, 1) == 0)
            {
                // Counted by tools/xunit-run.py's "xunit-trace" notice as a driver error, with the test that lost the device.
                Console.WriteLine($"VK_ERROR_DEVICE_LOST: the device under test was lost in {Volatile.Read(ref s_lostIn)} ({Volatile.Read(ref s_lostAt)}); later tests fail without it (portability subset, #588)");
            }

            Assert.Fail($"The device under test was lost in {Volatile.Read(ref s_lostIn)}; a portability-subset device (MoltenVK) is not opened again (#588).");
        }
    }

    /// <summary>Requires the Vulkan provider under test (tests of Vulkan internals: pipeline caches, profile devices, segment statistics).</summary>
    public static void RequireVulkan()
    {
        Assert.SkipUnless(TestSwitches.Provider == "vulkan", "Tests Vulkan internals; the provider under test is " + TestSwitches.Provider);
        Require();
    }

    /// <summary>Requires the CUDA provider under test (tests of properties of its hand-written kernels, such as stream-K's summation order).</summary>
    public static void RequireCuda()
    {
        Assert.SkipUnless(TestSwitches.Provider == "cuda", "Tests CUDA kernels; the provider under test is " + TestSwitches.Provider);
        Require();
    }
}
