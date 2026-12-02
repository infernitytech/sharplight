using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_load_statistics</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeLoadStatistics
{
    public uint StructSize;
    public uint DeviceCount;
    public ulong ReadingMs;
    public ulong BuildingMs;
    public ulong PlacingMs;
    public ulong CompilingMs;
    public ulong DeviceCompilingMs;
    public ulong UploadingMs;
    public ulong Kernels;
    public ulong KernelsFromCache;
    public ulong Pipelines;
    public ulong PipelinesFromDeviceCode;
    public ulong RejectedDeviceCode;
    public ulong PipelineMs;
    public ulong ModelArtifactEntries;
}
