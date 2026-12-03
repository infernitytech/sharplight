using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_fit</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeFit
{
    public uint StructSize;
    public int Verdict;
    public ulong RequiredBytes;
    public ulong AvailableBytes;
    public ulong FreeBytes;
    public ulong TotalBytes;
    public ulong ReserveBytes;
    public ulong WeightBytes;
    public ulong KvBytes;
    public ulong ActivationBytes;
    public double CpuShare;
    public byte* DeviceId;
    public byte* DeviceName;
    public int LoadsAsConfigured;
    public uint Reserved;
}
