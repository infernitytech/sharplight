using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_device</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeDevice
{
    public uint StructSize;
    public int Kind;
    public byte* Id;
    public byte* Provider;
    public byte* Name;
    public byte* Vendor;
    public byte* Driver;
    public byte* Uuid;
    public ulong TotalMemory;
    public ulong FreeMemory;
    public int FreeMemoryIsExact;
    public uint FeatureCount;
    public byte** Features;
    public byte** CapabilityNames;
    public byte** CapabilityValues;
    public uint CapabilityCount;
    public uint Reserved;
}
