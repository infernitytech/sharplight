using Sharplight.Runtime;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// <see cref="VulkanProvider.QueryMemory"/>: the VK_EXT_memory_budget figures of a device that has not been opened, read through
/// <c>vkGetPhysicalDeviceMemoryProperties2</c> without a logical device (#642, checked on a real GPU in #667). They must agree with
/// an opened device's <see cref="IComputeDevice.GetMemoryInfo"/> and follow what this process allocates.
/// </summary>
public sealed class QueryMemoryTests
{
    private const long Slack = 64L << 20;

    /// <summary>Every listed device answers (or returns null) without opening it, with figures inside its heap.</summary>
    [Fact]
    public void EveryListedDeviceAnswersWithoutOpening()
    {
        Gpu.RequireVulkan();
        var provider = new VulkanProvider(new VulkanProviderOptions { IncludeIntegrated = true });
        foreach (var d in provider.GetDevices())
        {
            if (provider.QueryMemory(d) is not { } m)
            {
                continue;
            }

            Assert.True(m.Total > 0, d.Name);
            Assert.InRange(m.Budget, 1, m.Total);
            Assert.InRange(m.Usage, 0, m.Total);
            Assert.Equal(0, m.UsedByUs);
            Assert.True(m.IsExact, d.Name);
        }
    }

    /// <summary>
    /// The unopened query and the opened device read the same heap: budgets and usage agree, and a 64 MiB weight held by a model on
    /// the opened device shows up in the unopened query's usage.
    /// </summary>
    [Fact]
    public void AgreesWithAnOpenedDeviceAndFollowsAllocations()
    {
        Gpu.RequireVulkan();
        var provider = new VulkanProvider();
        var devices = provider.GetDevices();
        var info = TestSwitches.DeviceIndex is { } index && index >= 0 && index < devices.Count ? devices[index]
            : devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices[0];
        Assert.SkipUnless(provider.QueryMemory(info) is not null, info.Name + " has no VK_EXT_memory_budget");

        using var device = provider.OpenDevice(info);
        var opened = device.GetMemoryInfo();
        var query = provider.QueryMemory(info)!.Value;
        Assert.Equal(opened.Total, query.Total);
        Assert.True(Math.Abs(opened.Budget - query.Budget) <= Slack, $"budget: opened {opened.Budget >> 20} MiB, query {query.Budget >> 20} MiB");
        Assert.True(Math.Abs(opened.Usage - query.Usage) <= Slack, $"usage: opened {opened.Usage >> 20} MiB, query {query.Usage >> 20} MiB");

        const int n = 4096;
        var tg = new TG();
        var x = tg.InF("x", TG.T, n);
        var w = tg.WF("w", Rnd.F(n * n, 11, 0.01f), n, n);
        tg.B.Output("y", tg.B.MatMul(x, w));
        using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 4, ContextLength = 4 },
            DeviceReserveBytes = 0,
        });

        var after = provider.QueryMemory(info)!.Value;
        long weightBytes = (long)n * n * sizeof(float);
        Assert.True(after.Usage - query.Usage >= weightBytes - Slack,
            $"usage grew by {(after.Usage - query.Usage) >> 20} MiB with a {weightBytes >> 20} MiB weight on the device");
        var openedAfter = device.GetMemoryInfo();
        Assert.True(Math.Abs(openedAfter.Usage - after.Usage) <= Slack, $"usage: opened {openedAfter.Usage >> 20} MiB, query {after.Usage >> 20} MiB");
    }
}
