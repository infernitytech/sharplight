using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_image_generation_result</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeImageGenerationResult
{
    public uint StructSize;
    public uint ImageSize;
    public nuint ImageCount;
    public ulong Seed;
    public double TotalMs;
    public NativeImage* Images;
}
