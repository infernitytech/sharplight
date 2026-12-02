using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_transcription_options</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTranscriptionOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* Language;
    public byte* Prompt;
    public nint Cancellation;
}
