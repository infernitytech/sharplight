namespace Sharplight.Bashkit;

/// <summary>The output stream of a streamed chunk (<c>BASHKIT_STREAM_*</c>).</summary>
public enum BashkitStream : uint
{
    /// <summary>Standard output.</summary>
    Stdout = 1,

    /// <summary>Standard error.</summary>
    Stderr = 2,
}
