using System.Buffers.Binary;
using Sharplight.Runtime;

namespace Sharplight.Vulkan;

/// <summary>
/// Serializes <see cref="PipelineBinaryEntry"/> values. A kernel's entry (<c>vulkan/pipeline_binary/&lt;kernel key&gt;</c>) is
/// <c>"SLPB"</c>, <c>u32 version</c>, the pipeline key, <c>u32 count</c>, then per binary its key, <c>u64 size</c> and the SHA-256 of
/// its data (little endian; keys as <c>u32 size</c> plus <see cref="MaxKeySize"/> bytes). The data of every binary is a separate,
/// content-addressed entry (<see cref="DataKey"/>, <c>vulkan/pipeline_binary/data/&lt;sha-256&gt;</c>) holding just the bytes, so a
/// binary that the driver returns for many pipelines is stored once per set: NVIDIA's 610 driver adds the same 2 MiB binary
/// (key <c>..._NVDICT_</c>) to every pipeline, which stored inline made a Qwen3-0.6B set 397 MiB instead of 5 MiB (#1324). Every
/// entry and every binary is checked completely before any byte reaches the driver: a truncated, corrupted, foreign or incomplete
/// entry is rejected, never trusted.
/// </summary>
internal static class PipelineBinaryCodec
{
    /// <summary>VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR.</summary>
    public const int MaxKeySize = 32;

    /// <summary>Format version written (1: binary data inline in the kernel's entry, no longer read).</summary>
    public const int Version = 2;

    /// <summary>Prefix of the entries holding binary data, below <see cref="VulkanDevice.PipelineBinaryPrefix"/>.</summary>
    public const string DataPrefix = VulkanDevice.PipelineBinaryPrefix + "data/";

    private const int HashSize = 32;
    private const int KeyFieldSize = sizeof(uint) + MaxKeySize;
    private static ReadOnlySpan<byte> Magic => "SLPB"u8;

    /// <summary>The key of the entry holding binary data with the SHA-256 <paramref name="hash"/>.</summary>
    public static string DataKey(ReadOnlySpan<byte> hash) => DataPrefix + Convert.ToHexStringLower(hash);

    /// <summary>Encodes an entry.</summary>
    /// <returns>The kernel's entry, and the data entries it refers to (key → bytes), one per distinct binary.</returns>
    /// <exception cref="ArgumentException">A key is longer than <see cref="MaxKeySize"/>, or a binary is empty.</exception>
    public static (byte[] Entry, IReadOnlyList<KeyValuePair<string, ReadOnlyMemory<byte>>> Data) Encode(PipelineBinaryEntry entry)
    {
        int size = Magic.Length + sizeof(uint) + KeyFieldSize + sizeof(uint) + entry.Binaries.Count * (KeyFieldSize + sizeof(ulong) + HashSize);
        var buffer = new byte[size];
        var span = buffer.AsSpan();
        Magic.CopyTo(span);
        int position = Magic.Length;
        BinaryPrimitives.WriteUInt32LittleEndian(span[position..], Version);
        position += sizeof(uint);
        position += WriteKey(span[position..], entry.PipelineKey);
        BinaryPrimitives.WriteUInt32LittleEndian(span[position..], (uint)entry.Binaries.Count);
        position += sizeof(uint);
        var data = new List<KeyValuePair<string, ReadOnlyMemory<byte>>>(entry.Binaries.Count);
        foreach (var (key, bytes) in entry.Binaries)
        {
            if (bytes.IsEmpty)
            {
                throw new ArgumentException("Pipeline binaries are never empty.", nameof(entry));
            }

            position += WriteKey(span[position..], key);
            BinaryPrimitives.WriteUInt64LittleEndian(span[position..], (ulong)bytes.Length);
            position += sizeof(ulong);
            var hash = span.Slice(position, HashSize);
            Sha256.HashData(bytes.Span, hash);
            position += HashSize;
            string dataKey = DataKey(hash);
            if (!data.Any(d => d.Key == dataKey))
            {
                data.Add(new(dataKey, bytes));
            }
        }

        return (buffer, data);
    }

    /// <summary>The keys of the data entries a kernel's entry refers to, or null when it is no entry of this format version.</summary>
    public static IReadOnlyList<string>? DataKeys(ReadOnlySpan<byte> stored)
    {
        if (!TryReadHeader(stored, out var references))
        {
            return null;
        }

        return [.. references.Binaries.Select(b => DataKey(b.Hash))];
    }

    /// <summary>Decodes and verifies an entry and the data of its binaries.</summary>
    /// <param name="stored">The stored bytes of the kernel's entry.</param>
    /// <param name="data">Looks up a data entry by key (<see cref="DataKey"/>); empty when there is none.</param>
    /// <param name="entry">The entry when valid.</param>
    /// <returns>False for anything but a complete, intact entry of this format version whose binaries are all present and intact.</returns>
    public static bool TryDecode(ReadOnlySpan<byte> stored, Func<string, ReadOnlyMemory<byte>> data, out PipelineBinaryEntry? entry)
    {
        entry = null;
        if (!TryReadHeader(stored, out var references))
        {
            return false;
        }

        var binaries = new List<(byte[], ReadOnlyMemory<byte>)>(references.Binaries.Count);
        Span<byte> actual = stackalloc byte[HashSize];
        foreach (var (key, size, hash) in references.Binaries)
        {
            var bytes = data(DataKey(hash));
            if ((ulong)bytes.Length != size)
            {
                return false;
            }

            Sha256.HashData(bytes.Span, actual);
            if (!actual.SequenceEqual(hash))
            {
                return false;
            }

            binaries.Add((key, bytes));
        }

        entry = new PipelineBinaryEntry(references.PipelineKey, binaries);
        return true;
    }

    /// <summary>Reads a kernel's entry without its data: pipeline key and per binary key, size and hash.</summary>
    private static bool TryReadHeader(ReadOnlySpan<byte> data, out (byte[] PipelineKey, List<(byte[] Key, ulong Size, byte[] Hash)> Binaries) references)
    {
        references = default;
        int position = 0;
        if (data.Length < Magic.Length + sizeof(uint) || !data[..Magic.Length].SequenceEqual(Magic))
        {
            return false;
        }

        position += Magic.Length;
        if (BinaryPrimitives.ReadUInt32LittleEndian(data[position..]) != Version)
        {
            return false;
        }

        position += sizeof(uint);
        if (!TryReadKey(data, ref position, out var pipelineKey) || !TryReadUInt32(data, ref position, out uint count) || count == 0 || count > 64)
        {
            return false;
        }

        var binaries = new List<(byte[], ulong, byte[])>((int)count);
        for (int i = 0; i < count; i++)
        {
            if (!TryReadKey(data, ref position, out var key) || data.Length - position < sizeof(ulong) + HashSize)
            {
                return false;
            }

            ulong size = BinaryPrimitives.ReadUInt64LittleEndian(data[position..]);
            position += sizeof(ulong);
            var hash = data.Slice(position, HashSize).ToArray();
            position += HashSize;
            if (size == 0 || size > int.MaxValue)
            {
                return false;
            }

            binaries.Add((key, size, hash));
        }

        if (position != data.Length)
        {
            return false;
        }

        references = (pipelineKey, binaries);
        return true;
    }

    private static int WriteKey(Span<byte> destination, byte[] key)
    {
        if (key.Length > MaxKeySize)
        {
            throw new ArgumentException($"Pipeline binary keys have at most {MaxKeySize} bytes.", nameof(key));
        }

        BinaryPrimitives.WriteUInt32LittleEndian(destination, (uint)key.Length);
        key.CopyTo(destination[sizeof(uint)..]);
        destination.Slice(sizeof(uint) + key.Length, MaxKeySize - key.Length).Clear();
        return KeyFieldSize;
    }

    private static bool TryReadKey(ReadOnlySpan<byte> data, ref int position, out byte[] key)
    {
        key = [];
        if (data.Length - position < KeyFieldSize)
        {
            return false;
        }

        uint size = BinaryPrimitives.ReadUInt32LittleEndian(data[position..]);
        if (size == 0 || size > MaxKeySize)
        {
            return false;
        }

        key = data.Slice(position + sizeof(uint), (int)size).ToArray();
        position += KeyFieldSize;
        return true;
    }

    private static bool TryReadUInt32(ReadOnlySpan<byte> data, ref int position, out uint value)
    {
        value = 0;
        if (data.Length - position < sizeof(uint))
        {
            return false;
        }

        value = BinaryPrimitives.ReadUInt32LittleEndian(data[position..]);
        position += sizeof(uint);
        return true;
    }
}
