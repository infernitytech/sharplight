using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_generation_progress</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeGenerationProgress
{
    public uint StructSize;
    public int Phase;
    public int Step;
    public int TotalSteps;
    public double Fraction;
    public nuint PreviewCount;
    public uint PreviewSize;
    public uint Reserved;
    public NativeImage* Previews;
}
