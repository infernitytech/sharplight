namespace Sharplight.Bashkit;

/// <summary>Receives one streamed output chunk of a running script, on the thread that executes it. <paramref name="chunk"/> is a borrowed view of
/// bashkit's memory, valid only during the call. An exception thrown here fails the run.</summary>
/// <param name="stream">The stream the bytes were written to.</param>
/// <param name="chunk">The bytes (not necessarily whole lines or whole UTF-8 sequences).</param>
public delegate void BashkitOutput(BashkitStream stream, ReadOnlySpan<byte> chunk);
