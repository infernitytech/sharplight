using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_audio_generation_options</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeAudioGenerationOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, NativeAudioProgress*, void> OnProgress;
    public void* UserData;
    public byte* NegativePrompt;
    public byte* Lyrics;
    public byte* Language;
    public ulong Seed;
    public uint DurationMs;
    public int Steps;
    public float GuidanceScale;
    public float Shift;

    /// <summary><c>const sharplight_output_allocator *output</c> (#1518): NULL = the large arrays stay in the result's allocation.</summary>
    public NativeOutputAllocator* Output;
}
