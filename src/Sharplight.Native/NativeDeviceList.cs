using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_device_list</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeDeviceList
{
    public uint StructSize;
    public uint DeviceSize;
    public nuint Count;
    public NativeDevice* Devices;
}
