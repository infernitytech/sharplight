using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_engine_options</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeEngineOptions
{
    public uint StructSize;
    public uint AbiVersion;
    public byte* StorageRoot;
    public byte** Providers;
    public nuint ProviderCount;
    public delegate* unmanaged[Cdecl]<void*, int, byte*, byte*, void> LogCallback;
    public void* LogUserData;
    public byte* VulkanLibrary;
    public uint* VulkanDevices;
    public nuint VulkanDeviceCount;
    public ulong DeviceMemoryLimit;
    public ulong MaxAllocation;
    public byte** FeatureToggles;
    public nuint FeatureToggleCount;
    public int LogLevel;
    public uint Reserved;
}
