using System.Buffers.Binary;

namespace Sharplight.AspNetCore;

/// <summary>
/// Decodes little-endian mono PCM that arrives in messages of any length (WebSocket audio input): a sample split across two messages is carried over to the next one.
/// </summary>
/// <param name="format">The sample format.</param>
internal sealed class PcmDecoder(AudioConversationApi.PcmFormat format)
{
    // Bytes of a sample split across two messages.
    private readonly byte[] _partial = new byte[4];
    private int _partialCount;

    /// <summary>The samples of <paramref name="data"/> after any carried bytes (possibly none; a trailing partial sample is kept for the next call).</summary>
    public float[] Decode(ReadOnlySpan<byte> data)
    {
        int width = format == AudioConversationApi.PcmFormat.Pcm16 ? 2 : 4;
        var samples = new List<float>((data.Length + _partialCount) / width);
        if (_partialCount > 0)
        {
            int take = Math.Min(width - _partialCount, data.Length);
            data[..take].CopyTo(_partial.AsSpan(_partialCount));
            _partialCount += take;
            data = data[take..];
            if (_partialCount == width)
            {
                samples.Add(Sample(_partial));
                _partialCount = 0;
            }
        }

        int whole = data.Length / width * width;
        for (int i = 0; i < whole; i += width)
        {
            samples.Add(Sample(data[i..]));
        }

        data[whole..].CopyTo(_partial.AsSpan(_partialCount));
        _partialCount += data.Length - whole;
        return [.. samples];
    }

    private float Sample(ReadOnlySpan<byte> bytes)
        => format == AudioConversationApi.PcmFormat.Pcm16 ? BinaryPrimitives.ReadInt16LittleEndian(bytes) / 32768f : BinaryPrimitives.ReadSingleLittleEndian(bytes);
}
