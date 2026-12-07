using System.Runtime.InteropServices;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving;

/// <summary>
/// Non-text prompt content whose embedding rows replace placeholder tokens (<see cref="PromptMedia"/>): an image or an audio clip, with the
/// encoder that computes the rows. Its <see cref="Hash"/> names the content in the prefix cache (the KV blocks it overlaps) and in the engine's
/// cache of encoder outputs, so a repeated image is neither encoded nor prefilled again.
/// </summary>
public abstract class MediaContent
{
    /// <summary>Creates the content.</summary>
    /// <param name="hash">Collision-resistant hash of everything the rows depend on (e.g. 128 bits of SHA-256 of the preprocessed pixels).</param>
    /// <param name="rows">Embedding rows the content fills.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="rows"/> is not positive.</exception>
    protected MediaContent(UInt128 hash, int rows)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(rows, 1);
        Hash = hash;
        Rows = rows;
    }

    /// <summary>Hash of the content (prefix-cache and encoder-cache key).</summary>
    public UInt128 Hash { get; }

    /// <summary>Number of embedding rows (prompt positions) the content fills.</summary>
    public int Rows { get; }

    /// <summary>The encoder that computes the rows; contents with the same encoder are encoded together.</summary>
    public abstract IMediaEncoder Encoder { get; }

    /// <summary>The content hash of rows <paramref name="first"/> … of a whole content (a split video slice's part, a recording's group of rows).</summary>
    /// <param name="whole">The hash of the whole content.</param>
    /// <param name="first">The first row of the part.</param>
    /// <param name="rows">The rows of the part.</param>
    internal static UInt128 PartHash(UInt128 whole, int first, int rows)
    {
        using var sha = Sha256.Create();
        Span<byte> header = stackalloc byte[24];
        MemoryMarshal.Write(header, in whole);
        MemoryMarshal.Write(header[16..], in first);
        MemoryMarshal.Write(header[20..], in rows);
        sha.AppendData(header);
        Span<byte> digest = stackalloc byte[32];
        sha.GetHashAndReset(digest);
        return MemoryMarshal.Read<UInt128>(digest);
    }
}
