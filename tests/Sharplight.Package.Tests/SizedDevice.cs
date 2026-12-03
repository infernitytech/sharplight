using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Package.Tests;

/// <summary>A device of a kind and a memory budget that compiles nothing (placement decisions only).</summary>
internal sealed class SizedDevice(DeviceKind kind, long available) : IComputeDevice
{
    public DeviceInfo Info { get; } = new() { Provider = "test", Index = 0, Name = $"sized {kind}", Kind = kind, TotalMemory = available };

    public long AvailableMemory => available;

    public OpSupport Supports(Node node) => OpSupport.Yes;

    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => throw new NotSupportedException("Placement decisions only.");

    public void Dispose()
    {
    }
}
