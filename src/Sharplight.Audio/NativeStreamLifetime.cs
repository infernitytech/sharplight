using Sharplight.Audio.Native;

namespace Sharplight.Audio;

/// <summary>Releases the native resources an audio stream owns.</summary>
internal static class NativeStreamLifetime
{
    /// <summary>
    /// Disposes the stream and gives back the context reference it took over, once: later calls do nothing.
    /// </summary>
    /// <param name="disposed">The caller's disposed flag; set on the first call.</param>
    /// <param name="stream">The stream handle to dispose.</param>
    /// <param name="context">The device context whose reference the stream's owner holds.</param>
    public static void Release(ref bool disposed, NativeStreamHandle stream, NativeContextHandle context)
    {
        if (disposed)
        {
            return;
        }

        disposed = true;
        stream.Dispose();
        context.DangerousRelease();
    }
}
