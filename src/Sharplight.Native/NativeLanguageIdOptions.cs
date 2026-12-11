using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_language_id_options</c> (#2872).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeLanguageIdOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public byte** Candidates;
    public nuint CandidateCount;
    public int TopK;
    public uint Reserved;
}
