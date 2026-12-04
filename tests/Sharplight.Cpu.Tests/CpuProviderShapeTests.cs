using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>The provider shape shared by all four providers (#1091): one constructor, a name constant, capability queries through the Core interface.</summary>
[Collection(CpuThreadsCollection.Name)]
public sealed class CpuProviderShapeTests
{
    [Fact]
    public void OneConstructorTakesOptionalOptions()
    {
        Assert.Equal(CpuProvider.ProviderName, new CpuProvider().Name);
        Assert.Equal(CpuProvider.ProviderName, new CpuProvider(null).Name);
        Assert.Single(typeof(CpuProvider).GetConstructors());
    }

    [Fact]
    public void TheWeightTypeCapabilityIsAnsweredThroughTheInterface()
    {
        IExecutionProvider provider = new CpuProvider();
        Assert.True(provider.SupportsWeightType(DataType.F32));
        Assert.True(provider.SupportsWeightType(DataType.I32));
        Assert.False(provider.SupportsWeightType(DataType.Q8_K));
        Assert.Null(typeof(CpuProvider).GetMethod(nameof(IExecutionProvider.SupportsWeightType)));
    }

    [Fact]
    public void DeviceOptionsThreadsTakePrecedenceOverTheProviderDefault()
    {
        int previous = CpuParallel.Threads;
        try
        {
            var provider = new CpuProvider(new CpuProviderOptions { Threads = 3 });
            using (provider.OpenDevice(provider.GetDevices()[0], new DeviceOptions { Threads = 2 }))
            {
                Assert.Equal(2, CpuParallel.Threads);
            }

            using (provider.OpenDevice(provider.GetDevices()[0]))
            {
                Assert.Equal(3, CpuParallel.Threads);
            }
        }
        finally
        {
            CpuParallel.Threads = previous;
        }
    }
}
