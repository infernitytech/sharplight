using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_separation_result</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSeparationResult
{
    public uint StructSize;
    public uint StemSize;
    public nuint StemCount;
    public NativeAudioStem* Stems;
    public double TotalMs;
}
