using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Metal;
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
    private static readonly Lock s_gpuLock = new();
    private static (IComputeDevice? Dev, string Reason)? s_gpu;
    private static int s_deviceLost;
    private static int s_reopened;

    static Gpu()
    {
        AppDomain.CurrentDomain.FirstChanceException += NoteDeviceLoss;
    }

    /// <summary>
    /// A Vulkan call of any test reported a lost device: the shared device is replaced at the next access. A lost device fails every
    /// later submission, so without this one loss failed every test after it (MoltenVK core run 46533017556: 247 of 1107, #580).
    /// </summary>
    private static void NoteDeviceLoss(object? sender, FirstChanceExceptionEventArgs e)
    {
        if (e.Exception is VkException { Result: VkResult.ErrorDeviceLost })
        {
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
                else if (Interlocked.Exchange(ref s_deviceLost, 0) == 1 && s_gpu.Value.Dev is not null)
                {
                    // The lost device stays open (a test running in parallel may still hold it); DeviceTeardown disposes it after the
                    // last test. The line matches tools/xunit-run.py's driver errors, so CI's "xunit-trace" notice counts the losses.
                    int count = Interlocked.Increment(ref s_reopened);
                    Console.WriteLine($"VK_ERROR_DEVICE_LOST: the device under test was lost; later tests open a new one ({count} so far)");
                    s_gpu = OpenDevice(null);
                }

                return s_gpu.Value;
            }
        }
    }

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
            IExecutionProvider p = TestSwitches.Provider switch
            {
                MetalProvider.ProviderName => new MetalProvider(),
                CudaProvider.ProviderName => new CudaProvider(),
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

    /// <summary>The GPU under test, or null when unavailable.</summary>
    public static IComputeDevice? Device => Shared.Dev;

    /// <summary>
    /// The compute units (SMs) the GPU under test reports (capability <c>compute_units</c>), or 0 when unknown: the lowering sizes
    /// waves and stream-K launches by them.
    /// </summary>
    public static int ComputeUnits
        => Device?.Info.Capabilities.TryGetValue("compute_units", out var text) is true && int.TryParse(text, System.Globalization.CultureInfo.InvariantCulture, out int units)
            ? units : 0;

    public static void Require() => Assert.SkipUnless(Device is not null, $"No usable {TestSwitches.Provider} device: " + Shared.Reason);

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
