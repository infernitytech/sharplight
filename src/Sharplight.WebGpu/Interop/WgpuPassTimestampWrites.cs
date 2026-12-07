using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUPassTimestampWrites</c> in <c>webgpu.h</c>: the queries a pass writes its start and end time to.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuPassTimestampWrites
{
    /// <summary><c>WGPU_QUERY_SET_INDEX_UNDEFINED</c>: no write.</summary>
    public const uint Undefined = uint.MaxValue;

    public WgpuChainedStruct* NextInChain;
    public nint QuerySet;
    public uint BeginningOfPassWriteIndex;
    public uint EndOfPassWriteIndex;
}
