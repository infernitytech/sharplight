using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_audio_classification_options</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeAudioClassificationOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public int TopK;
    public int LongAudio;
}
