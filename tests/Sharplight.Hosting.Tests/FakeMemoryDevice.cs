using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>A device that only reports memory figures.</summary>
internal sealed class FakeMemoryDevice(DeviceInfo info, DeviceMemoryInfo memory) : IComputeDevice
{
    public DeviceInfo Info => info;

    public long AvailableMemory => memory.Available;

    public DeviceMemoryInfo GetMemoryInfo() => memory;

    public OpSupport Supports(Node node) => throw new NotSupportedException();

    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => throw new NotSupportedException();

    public void Dispose()
    {
    }
}
