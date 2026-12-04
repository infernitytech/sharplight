using System.Buffers.Binary;

namespace Sharplight.Vulkan.Tests;

/// <summary>Stored device code is checked completely before a byte reaches the driver (no GPU needed).</summary>
public sealed class DeviceCodeValidationTests
{
    private static readonly byte[] s_pipelineKey = [.. Enumerable.Range(1, 20).Select(i => (byte)i)];

    [Fact]
    public void KernelBinaryEntriesRoundTrip()
    {
        var entry = new PipelineBinaryEntry(s_pipelineKey, [([9, 8, 7], new byte[] { 1, 2, 3, 4, 5 }), ([6], new byte[] { 42 })]);
        var (encoded, data) = PipelineBinaryCodec.Encode(entry);
        Assert.Equal(2, data.Count);
        Assert.True(PipelineBinaryCodec.TryDecode(encoded, Lookup(data), out var decoded));
        Assert.Equal(entry.PipelineKey, decoded!.PipelineKey);
        Assert.Equal(2, decoded.Binaries.Count);
        Assert.Equal(entry.Binaries[0].Key, decoded.Binaries[0].Key);
        Assert.Equal(entry.Binaries[0].Data.ToArray(), decoded.Binaries[0].Data.ToArray());
        Assert.Equal(entry.Binaries[1].Data.ToArray(), decoded.Binaries[1].Data.ToArray());
        Assert.Equal([.. data.Select(d => d.Key)], PipelineBinaryCodec.DataKeys(encoded));
    }

    /// <summary>
    /// Binary data is content-addressed, so the binary a driver adds to every pipeline (NVIDIA 610: a 2 MiB <c>_NVDICT_</c> binary) is one
    /// entry of the set, not one copy per kernel (#1324); the kernel entry holds only keys, sizes and hashes.
    /// </summary>
    [Fact]
    public void BinaryDataSharedByKernelsIsOneEntry()
    {
        byte[] shared = [.. Enumerable.Range(0, 1 << 20).Select(i => (byte)(i * 31))];
        var first = PipelineBinaryCodec.Encode(new PipelineBinaryEntry(s_pipelineKey, [([1], new byte[] { 1, 2, 3 }), ([2], shared)]));
        var second = PipelineBinaryCodec.Encode(new PipelineBinaryEntry(s_pipelineKey, [([3], new byte[] { 4, 5 }), ([2], shared.ToArray())]));
        var sharedKey = PipelineBinaryCodec.DataKey(System.Security.Cryptography.SHA256.HashData(shared));
        Assert.Contains(first.Data, d => d.Key == sharedKey);
        Assert.Contains(second.Data, d => d.Key == sharedKey);
        Assert.True(first.Entry.Length < 256);
        Assert.StartsWith(VulkanDevice.PipelineBinaryPrefix, sharedKey, StringComparison.Ordinal);

        var set = first.Data.Concat(second.Data).DistinctBy(d => d.Key).ToList();
        Assert.Equal(3, set.Count);
        Assert.True(PipelineBinaryCodec.TryDecode(second.Entry, Lookup(set), out var decoded));
        Assert.Equal(shared, decoded!.Binaries[1].Data.ToArray());
    }

    [Fact]
    public void KernelBinaryEntriesWithMissingOrDamagedDataAreRejected()
    {
        var (encoded, data) = PipelineBinaryCodec.Encode(new PipelineBinaryEntry(s_pipelineKey, [([9, 8, 7], new byte[] { 1, 2, 3, 4, 5 }), ([6], new byte[] { 42 })]));
        Assert.False(PipelineBinaryCodec.TryDecode(encoded, Lookup([data[0]]), out _));
        Assert.False(PipelineBinaryCodec.TryDecode(encoded, Lookup([data[0], new(data[1].Key, new byte[] { 43 })]), out _));
        Assert.False(PipelineBinaryCodec.TryDecode(encoded, Lookup([data[0], new(data[1].Key, new byte[] { 42, 0 })]), out _));
        Assert.True(PipelineBinaryCodec.TryDecode(encoded, Lookup(data), out _));
    }

    /// <summary>
    /// NVIDIA's pipeline binaries are not portable (#1324: compressed against a dictionary of the capturing process's shader disk cache),
    /// so its driver stores device code as the pipeline cache; other drivers keep kernel binaries.
    /// </summary>
    [Fact]
    public void NvidiaDriversStoreDeviceCodeAsThePipelineCache()
    {
        var nvidia = VulkanDriverWorkarounds.All.Where(w => w.Matches(VulkanDriverWorkarounds.Nvidia, Vortice.Vulkan.VkDriverId.NVIDIAProprietary, 0x988e4100, "NVIDIA GeForce RTX 4090"));
        Assert.Contains(nvidia, w => w.DisabledFeatures.Contains(Runtime.DeviceFeatures.KernelBinaries));
        var radv = VulkanDriverWorkarounds.All.Where(w => w.Matches(0x1002, Vortice.Vulkan.VkDriverId.MESARadv, 0x6400000, "AMD Radeon 780M"));
        Assert.DoesNotContain(radv, w => w.DisabledFeatures.Contains(Runtime.DeviceFeatures.KernelBinaries));
    }

    private static Func<string, ReadOnlyMemory<byte>> Lookup(IReadOnlyList<KeyValuePair<string, ReadOnlyMemory<byte>>> data)
        => key => data.FirstOrDefault(d => d.Key == key).Value;

    [Fact]
    public void DamagedTruncatedOrForeignKernelBinaryEntriesAreRejected()
    {
        var (bytes, data) = PipelineBinaryCodec.Encode(new PipelineBinaryEntry(s_pipelineKey, [([9, 8, 7], new byte[] { 1, 2, 3, 4, 5 })]));
        var lookup = Lookup(data);
        Assert.True(PipelineBinaryCodec.TryDecode(bytes, lookup, out _));
        for (int cut = 0; cut < bytes.Length; cut++)
        {
            Assert.False(PipelineBinaryCodec.TryDecode(bytes.AsSpan(0, cut), lookup, out _), $"accepted a prefix of {cut} bytes");
        }

        var flipped = bytes.ToArray();
        flipped[^2] ^= 1;
        Assert.False(PipelineBinaryCodec.TryDecode(flipped, lookup, out _));

        var trailing = bytes.Append((byte)0).ToArray();
        Assert.False(PipelineBinaryCodec.TryDecode(trailing, lookup, out _));

        var otherVersion = bytes.ToArray();
        BinaryPrimitives.WriteUInt32LittleEndian(otherVersion.AsSpan(4), PipelineBinaryCodec.Version + 1);
        Assert.False(PipelineBinaryCodec.TryDecode(otherVersion, lookup, out _));

        var otherMagic = bytes.ToArray();
        otherMagic[0] = (byte)'X';
        Assert.False(PipelineBinaryCodec.TryDecode(otherMagic, lookup, out _));
    }

    [Fact]
    public void PipelineCacheBlobsMustNameTheDeviceAndDriverBuild()
    {
        const uint vendor = 0x10de;
        const uint device = 0x2bb1;
        var uuid = Enumerable.Range(0, 16).Select(i => (byte)(0xA0 + i)).ToArray();
        var blob = new byte[PipelineCacheHeader.Size + 100];
        BinaryPrimitives.WriteUInt32LittleEndian(blob, PipelineCacheHeader.Size);
        BinaryPrimitives.WriteUInt32LittleEndian(blob.AsSpan(4), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(blob.AsSpan(8), vendor);
        BinaryPrimitives.WriteUInt32LittleEndian(blob.AsSpan(12), device);
        uuid.CopyTo(blob, 16);
        var hex = Convert.ToHexString(uuid);

        Assert.True(PipelineCacheHeader.Matches(blob, vendor, device, hex));
        Assert.False(PipelineCacheHeader.Matches(blob, vendor, device + 1, hex));
        Assert.False(PipelineCacheHeader.Matches(blob, vendor + 1, device, hex));
        Assert.False(PipelineCacheHeader.Matches(blob, vendor, device, Convert.ToHexString(new byte[16])));
        Assert.False(PipelineCacheHeader.Matches(blob.AsSpan(0, 31), vendor, device, hex));
        var badVersion = blob.ToArray();
        BinaryPrimitives.WriteUInt32LittleEndian(badVersion.AsSpan(4), 2);
        Assert.False(PipelineCacheHeader.Matches(badVersion, vendor, device, hex));
    }
}
