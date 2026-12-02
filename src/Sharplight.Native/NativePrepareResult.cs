using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_prepare_result</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativePrepareResult
{
    public uint StructSize;
    public uint DeviceCount;
    public ulong Kernels;
    public ulong KernelsCompiled;
    public ulong DevicePrograms;
    public long DeviceProgramsReused;
    public ulong DeviceCodeBytes;
    public ulong DurationMs;
    public ulong KernelsMs;
    public ulong DeviceStageMs;
    public byte* DeviceId;
}
