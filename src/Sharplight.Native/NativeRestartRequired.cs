using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_restart_required</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeRestartRequired
{
    public uint StructSize;
    public int Required;
    public byte* DeviceId;
    public byte* Reason;
    public uint DeviceCount;
    public uint Reserved;
}
