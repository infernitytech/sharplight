using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_speech_options</c> (#1485).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSpeechOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* Voice;
    public byte* Language;
    public byte* Instructions;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> OnAudio;
    public void* UserData;
    public float* VoiceSamples;
    public nuint VoiceFrames;
    public byte* VoiceText;
    public ulong Seed;
    public uint VoiceSampleRate;
    public uint VoiceChannels;
    public float Speed;
    public uint Reserved;

    /// <summary><c>const sharplight_output_allocator *output</c> (#1518): NULL = the large arrays stay in the result's allocation.</summary>
    public NativeOutputAllocator* Output;
}
