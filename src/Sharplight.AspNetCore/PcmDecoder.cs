using System.Buffers.Binary;

namespace Sharplight.AspNetCore;

/// <summary>
/// Decodes little-endian mono PCM (or G.711 mu-law / A-law bytes) that arrives in messages of any length (WebSocket audio input): a sample split across two messages is
/// carried over to the next one.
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
        int width = format switch
        {
            AudioConversationApi.PcmFormat.Pcm16 => 2,
            AudioConversationApi.PcmFormat.Mulaw or AudioConversationApi.PcmFormat.Alaw => 1,
            _ => 4,
        };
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

    private float Sample(ReadOnlySpan<byte> bytes) => format switch
    {
        AudioConversationApi.PcmFormat.Pcm16 => BinaryPrimitives.ReadInt16LittleEndian(bytes) / 32768f,
        AudioConversationApi.PcmFormat.Mulaw => Mulaw(bytes[0]) / 32768f,
        AudioConversationApi.PcmFormat.Alaw => Alaw(bytes[0]) / 32768f,
        _ => BinaryPrimitives.ReadSingleLittleEndian(bytes),
    };

    /// <summary>The 16-bit linear value of a G.711 mu-law byte.</summary>
    internal static int Mulaw(byte value)
    {
        int u = ~value & 0xFF;
        int magnitude = ((((u & 0x0F) << 3) + 0x84) << ((u & 0x70) >> 4)) - 0x84;
        return (u & 0x80) != 0 ? -magnitude : magnitude;
    }

    /// <summary>The 16-bit linear value of a G.711 A-law byte.</summary>
    internal static int Alaw(byte value)
    {
        int a = value ^ 0x55;
        int exponent = (a & 0x70) >> 4;
        int magnitude = (a & 0x0F) << 4;
        magnitude = exponent switch
        {
            0 => magnitude + 8,
            1 => magnitude + 0x108,
            _ => (magnitude + 0x108) << (exponent - 1),
        };
        return (a & 0x80) != 0 ? magnitude : -magnitude;
    }
}
