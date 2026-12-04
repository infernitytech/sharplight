using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_label_score</c> (#1485).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeLabelScore
{
    public uint StructSize;
    public int Index;
    public float Score;
    public float Logit;
    public byte* Label;
}
