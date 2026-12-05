using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_text_classification</c> (#1485).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTextClassification
{
    public uint StructSize;
    public uint LabelSize;
    public nuint LabelCount;
    public NativeLabelScore* Labels;
    public int TokenCount;
    public uint Reserved;
}
