using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_model_info</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeModelInfo
{
    public uint StructSize;
    public int State;
    public ulong ResidentBytes;
    public ulong EstimatedBytes;
    public ulong IdleMs;
    public byte* Path;
    public byte* DeviceId;
    public byte* Error;
    public int ActiveRequests;
    public uint Reserved;
}
