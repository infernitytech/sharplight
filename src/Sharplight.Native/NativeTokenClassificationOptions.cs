using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_token_classification_options</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTokenClassificationOptions
{
    public uint StructSize;
    public uint Aggregation;
    public nint Cancellation;
    public byte** IgnoreLabels;
    public nuint IgnoreLabelCount;
}
