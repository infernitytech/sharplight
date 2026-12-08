namespace Sharplight.Bashkit;

/// <summary>Receives one streamed output chunk; <paramref name="chunk"/> is borrowed for the duration of the call.</summary>
internal delegate void BashkitOutput(BashkitStream stream, ReadOnlySpan<byte> chunk);
