using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_music_options</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeMusicOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, NativeAudioProgress*, void> OnProgress;
    public delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> OnAudio;
    public void* UserData;
    public float* MelodySamples;
    public nuint MelodyFrames;
    public ulong Seed;
    public uint MelodySampleRate;
    public uint MelodyChannels;
    public uint DurationMs;
    public float GuidanceScale;
    public float Temperature;
    public int TopK;
    public float TopP;
    public uint Reserved;
}
