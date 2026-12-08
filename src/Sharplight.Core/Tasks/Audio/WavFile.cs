using System.Buffers.Binary;
using System.Text;

namespace Sharplight.Audio;

/// <summary>
/// Reads and writes RIFF WAVE files: integer PCM (8, 16, 24, 32 bit) and IEEE float (32, 64 bit), plain or
/// <c>WAVE_FORMAT_EXTENSIBLE</c>, any channel count. Other encodings (A-law, ADPCM, compressed containers) are the host's job.
/// </summary>
internal static class WavFile
{
    private const ushort FormatPcm = 1;
    private const ushort FormatFloat = 3;
    private const ushort FormatExtensible = 0xFFFE;

    /// <summary>RIFF, fmt (16 bytes of PCM / float format) and data chunk headers.</summary>
    private const int HeaderSize = 44;

    /// <summary>Reads a WAVE file into an <see cref="AudioBuffer"/> whose samples are rented from <see cref="BufferPool.Shared"/>; the caller disposes it.</summary>
    /// <param name="path">The file.</param>
    /// <exception cref="InvalidDataException">The file is not a WAVE file or uses an unsupported encoding.</exception>
    public static AudioBuffer Read(string path) => Read(path, null);

    /// <summary>Reads a WAVE file into an <see cref="AudioBuffer"/> whose samples are rented from <paramref name="pool"/>; the caller disposes it.</summary>
    /// <param name="path">The file.</param>
    /// <param name="pool">The pool of the samples, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    /// <exception cref="InvalidDataException">The file is not a WAVE file or uses an unsupported encoding.</exception>
    public static AudioBuffer Read(string path, BufferPool? pool)
    {
        using var stream = File.OpenRead(path);
        return Read(stream, pool);
    }

    /// <summary>Reads a WAVE stream from its current position into an <see cref="AudioBuffer"/> rented from <see cref="BufferPool.Shared"/>; the caller disposes it.</summary>
    /// <param name="stream">The stream; read up to the end of the data chunk, not disposed.</param>
    /// <exception cref="InvalidDataException">The stream is not a WAVE file or uses an unsupported encoding.</exception>
    public static AudioBuffer Read(Stream stream) => Read(stream, null);

    /// <summary>Reads a WAVE stream from its current position into an <see cref="AudioBuffer"/> rented from <paramref name="pool"/>; the caller disposes it.</summary>
    /// <param name="stream">The stream; read up to the end of the data chunk, not disposed.</param>
    /// <param name="pool">The pool of the samples, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    /// <exception cref="InvalidDataException">The stream is not a WAVE file or uses an unsupported encoding.</exception>
    public static AudioBuffer Read(Stream stream, BufferPool? pool)
    {
        pool ??= BufferPool.Shared;
        using var reader = new BinaryReader(stream, Encoding.ASCII, leaveOpen: true);
        if (ReadTag(reader) != "RIFF")
        {
            throw new InvalidDataException("Not a RIFF file.");
        }

        reader.ReadUInt32();
        if (ReadTag(reader) != "WAVE")
        {
            throw new InvalidDataException("Not a WAVE file.");
        }

        ushort format = 0;
        int channels = 0;
        int sampleRate = 0;
        int bits = 0;
        while (true)
        {
            string tag;
            uint size;
            try
            {
                tag = ReadTag(reader);
                size = reader.ReadUInt32();
            }
            catch (EndOfStreamException)
            {
                throw new InvalidDataException("WAVE file has no data chunk.");
            }

            if (tag == "fmt ")
            {
                var chunk = reader.ReadBytes(checked((int)size));
                format = BinaryPrimitives.ReadUInt16LittleEndian(chunk);
                channels = BinaryPrimitives.ReadUInt16LittleEndian(chunk.AsSpan(2));
                sampleRate = BinaryPrimitives.ReadInt32LittleEndian(chunk.AsSpan(4));
                bits = BinaryPrimitives.ReadUInt16LittleEndian(chunk.AsSpan(14));
                if (format == FormatExtensible && chunk.Length >= 26)
                {
                    // The sub-format GUID starts with the plain format tag.
                    format = BinaryPrimitives.ReadUInt16LittleEndian(chunk.AsSpan(24));
                }
            }
            else if (tag == "data")
            {
                if (channels == 0)
                {
                    throw new InvalidDataException("WAVE data chunk before the fmt chunk.");
                }

                using var data = pool.Rent<byte>(checked((int)size));
                int read = stream.ReadAtLeast(data.Span, data.Length, throwOnEndOfStream: false);
                var samples = Decode(data.Span[..read], format, bits, channels, pool);
                return new AudioBuffer(samples, sampleRate, channels);
            }
            else
            {
                Skip(reader, size);
            }

            if ((size & 1) != 0)
            {
                Skip(reader, 1);
            }
        }
    }

    /// <summary>Whether <paramref name="format"/> is one of the WAV formats <see cref="Write(Stream, AudioBuffer, AudioEncodingFormat)"/> writes.</summary>
    /// <param name="format">The format.</param>
    public static bool Supports(AudioEncodingFormat format)
        => format is AudioEncodingFormat.WavPcm16 or AudioEncodingFormat.WavPcm24 or AudioEncodingFormat.WavPcm32 or AudioEncodingFormat.WavFloat32;

    /// <summary>Writes a WAVE file.</summary>
    /// <param name="path">The file (created or overwritten).</param>
    /// <param name="audio">The audio.</param>
    /// <param name="format">The sample encoding; integer formats clip samples to [-1, 1].</param>
    public static void Write(string path, AudioBuffer audio, AudioEncodingFormat format = AudioEncodingFormat.WavPcm16)
    {
        using var stream = File.Create(path);
        Write(stream, audio, format);
    }

    /// <summary>Writes a WAVE stream at the current position.</summary>
    /// <param name="stream">The stream; not disposed.</param>
    /// <param name="audio">The audio.</param>
    /// <param name="format">The sample encoding; integer formats clip samples to [-1, 1].</param>
    public static void Write(Stream stream, AudioBuffer audio, AudioEncodingFormat format = AudioEncodingFormat.WavPcm16)
    {
        using var file = BufferPool.Shared.Rent<byte>(EncodedLength(audio, format));
        Write(file.Span, audio, format);
        stream.Write(file.Span);
    }

    /// <summary>The size in bytes of the WAVE file <see cref="Write(Span{byte}, AudioBuffer, AudioEncodingFormat)"/> writes.</summary>
    /// <param name="audio">The audio.</param>
    /// <param name="format">The sample encoding.</param>
    /// <exception cref="NotSupportedException"><paramref name="format"/> is not a WAV format.</exception>
    public static int EncodedLength(AudioBuffer audio, AudioEncodingFormat format)
    {
        int dataSize = DataSize(audio, format);
        return checked(HeaderSize + dataSize + (dataSize & 1));
    }

    /// <summary>Writes a WAVE file into <paramref name="destination"/> (exactly <see cref="EncodedLength"/> bytes).</summary>
    /// <param name="destination">The file's bytes; at least <see cref="EncodedLength"/> long.</param>
    /// <param name="audio">The audio.</param>
    /// <param name="format">The sample encoding; integer formats clip samples to [-1, 1].</param>
    public static void Write(Span<byte> destination, AudioBuffer audio, AudioEncodingFormat format = AudioEncodingFormat.WavPcm16)
    {
        int dataSize = DataSize(audio, format);
        int bytesPerSample = BytesPerSample(format);
        int blockAlign = bytesPerSample * audio.Channels;
        var header = destination[..HeaderSize];
        "RIFF"u8.CopyTo(header);
        BinaryPrimitives.WriteInt32LittleEndian(header[4..], 36 + dataSize);
        "WAVE"u8.CopyTo(header[8..]);
        "fmt "u8.CopyTo(header[12..]);
        BinaryPrimitives.WriteInt32LittleEndian(header[16..], 16);
        BinaryPrimitives.WriteUInt16LittleEndian(header[20..], format == AudioEncodingFormat.WavFloat32 ? FormatFloat : FormatPcm);
        BinaryPrimitives.WriteUInt16LittleEndian(header[22..], (ushort)audio.Channels);
        BinaryPrimitives.WriteInt32LittleEndian(header[24..], audio.SampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(header[28..], audio.SampleRate * blockAlign);
        BinaryPrimitives.WriteUInt16LittleEndian(header[32..], (ushort)blockAlign);
        BinaryPrimitives.WriteUInt16LittleEndian(header[34..], (ushort)(bytesPerSample * 8));
        "data"u8.CopyTo(header[36..]);
        BinaryPrimitives.WriteInt32LittleEndian(header[40..], dataSize);
        Encode(audio.Samples.Span, format, destination.Slice(HeaderSize, dataSize));
        if ((dataSize & 1) != 0)
        {
            destination[HeaderSize + dataSize] = 0;
        }
    }

    private static int DataSize(AudioBuffer audio, AudioEncodingFormat format)
    {
        if (!Supports(format))
        {
            throw new NotSupportedException($"{format} is not a WAV format.");
        }

        return checked(audio.Samples.Length * BytesPerSample(format));
    }

    private static int BytesPerSample(AudioEncodingFormat format) => format switch
    {
        AudioEncodingFormat.WavPcm16 => 2,
        AudioEncodingFormat.WavPcm24 => 3,
        _ => 4,
    };

    private static PooledBuffer<float> Decode(ReadOnlySpan<byte> data, ushort format, int bits, int channels, BufferPool pool)
    {
        int bytesPerSample = bits / 8;
        if (bytesPerSample == 0 || bits % 8 != 0)
        {
            throw new InvalidDataException($"Unsupported WAVE sample width {bits} bits.");
        }

        int count = data.Length / bytesPerSample / channels * channels;
        var buffer = pool.Rent<float>(count);
        try
        {
            Decode(data, format, bits, buffer.Span);
        }
        catch
        {
            buffer.Dispose();
            throw;
        }

        return buffer;
    }

    private static void Decode(ReadOnlySpan<byte> span, ushort format, int bits, Span<float> samples)
    {
        int bytesPerSample = bits / 8;
        for (int i = 0; i < samples.Length; i++)
        {
            var bytes = span.Slice(i * bytesPerSample, bytesPerSample);
            samples[i] = (format, bits) switch
            {
                (FormatPcm, 8) => (bytes[0] - 128) / 128f,
                (FormatPcm, 16) => BinaryPrimitives.ReadInt16LittleEndian(bytes) / 32768f,
                (FormatPcm, 24) => (((bytes[2] << 24) | (bytes[1] << 16) | (bytes[0] << 8)) >> 8) / 8388608f,
                (FormatPcm, 32) => BinaryPrimitives.ReadInt32LittleEndian(bytes) / 2147483648f,
                (FormatFloat, 32) => BinaryPrimitives.ReadSingleLittleEndian(bytes),
                (FormatFloat, 64) => (float)BinaryPrimitives.ReadDoubleLittleEndian(bytes),
                _ => throw new InvalidDataException($"Unsupported WAVE encoding (format {format}, {bits} bits)."),
            };
        }
    }

    private static void Encode(ReadOnlySpan<float> samples, AudioEncodingFormat format, Span<byte> data)
    {
        for (int i = 0; i < samples.Length; i++)
        {
            float clipped = Math.Clamp(samples[i], -1f, 1f);
            switch (format)
            {
                case AudioEncodingFormat.WavPcm16:
                    BinaryPrimitives.WriteInt16LittleEndian(data[(i * 2)..], (short)Quantize(clipped, 32768.0));
                    break;
                case AudioEncodingFormat.WavPcm24:
                    WritePcm24(data[(i * 3)..], (int)Quantize(clipped, 8388608.0));
                    break;
                case AudioEncodingFormat.WavPcm32:
                    BinaryPrimitives.WriteInt32LittleEndian(data[(i * 4)..], (int)Quantize(clipped, 2147483648.0));
                    break;
                default:
                    BinaryPrimitives.WriteSingleLittleEndian(data[(i * 4)..], samples[i]);
                    break;
            }
        }
    }

    /// <summary>
    /// Scales a sample in [-1, 1] by <paramref name="scale"/> (2^(bits-1), the divisor reading uses, so a round trip only adds the
    /// rounding error) and clamps to the integer range, where +1 maps to the largest positive value.
    /// </summary>
    private static long Quantize(float sample, double scale) => (long)Math.Clamp(Math.Round(sample * scale), -scale, scale - 1);

    private static void WritePcm24(Span<byte> destination, int value)
    {
        destination[0] = (byte)value;
        destination[1] = (byte)(value >> 8);
        destination[2] = (byte)(value >> 16);
    }

    private static string ReadTag(BinaryReader reader)
    {
        var bytes = reader.ReadBytes(4);
        if (bytes.Length < 4)
        {
            throw new EndOfStreamException();
        }

        return Encoding.ASCII.GetString(bytes);
    }

    private static void Skip(BinaryReader reader, uint count)
    {
        if (reader.BaseStream.CanSeek)
        {
            reader.BaseStream.Seek(count, SeekOrigin.Current);
            return;
        }

        reader.ReadBytes(checked((int)count));
    }
}
