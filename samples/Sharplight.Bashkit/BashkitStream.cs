namespace Sharplight.Bashkit;

/// <summary>The output stream of a streamed chunk (<c>BASHKIT_STREAM_*</c>).</summary>
internal enum BashkitStream : uint
{
    Stdout = 1,
    Stderr = 2,
}
