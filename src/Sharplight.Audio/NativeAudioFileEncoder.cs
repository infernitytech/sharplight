using System.Buffers;
using Sharplight.Audio.Native;

namespace Sharplight.Audio;

/// <summary>
/// <see cref="IAudioFileEncoder"/> over the native library: WAV (16/24/32-bit integer, 32-bit float; 32-bit integer written by the built-in WAV writer) and Ogg Opus. Opus supports 1 or 2 channels;
/// audio at another sample rate than 8, 12, 16, 24 or 48 kHz is resampled to 48 kHz first.
/// </summary>
/// <param name="pool">The pool of <see cref="Encode(AudioBuffer, AudioEncodeOptions?)"/>'s results, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
internal sealed unsafe class NativeAudioFileEncoder(BufferPool? pool = null) : IAudioFileEncoder
{
    private const int ChunkFrames = 65536;
    private readonly BufferPool _pool = pool ?? BufferPool.Shared;

    /// <inheritdoc />
    public bool SupportsFormat(AudioEncodingFormat format) => Enum.IsDefined(format);

    /// <inheritdoc />
    public PooledBuffer<byte> Encode(AudioBuffer audio, AudioEncodeOptions? options = null)
    {
        if (options?.Format == AudioEncodingFormat.WavPcm32)
        {
            return new WavAudioFileEncoder(_pool).Encode(audio, options);
        }

        using NativeEncoderHandle handle = Run(audio, options);
        using HandleLease lease = handle.Lease();
        return _pool.RentCopy(Data(lease.Value));
    }

    /// <inheritdoc />
    public void Encode(AudioBuffer audio, IBufferWriter<byte> destination, AudioEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(destination);
        if (options?.Format == AudioEncodingFormat.WavPcm32)
        {
            new WavAudioFileEncoder(_pool).Encode(audio, destination, options);
            return;
        }

        using NativeEncoderHandle handle = Run(audio, options);
        using HandleLease lease = handle.Lease();
        var data = Data(lease.Value);
        data.CopyTo(destination.GetSpan(data.Length));
        destination.Advance(data.Length);
    }

    /// <inheritdoc />
    public void Save(AudioBuffer audio, string path, AudioEncodeOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (options?.Format == AudioEncodingFormat.WavPcm32)
        {
            new WavAudioFileEncoder().Save(audio, path, options);
            return;
        }

        using NativeEncoderHandle handle = Run(audio, options);
        using HandleLease lease = handle.Lease();
        NativeException.ThrowIfFailed(NativeMethods.sla_encoder_save(lease.Value, Path.GetFullPath(path)), $"Writing '{path}'");
    }

    /// <summary>The encoded bytes held by the native encoder (valid while it is leased).</summary>
    private static ReadOnlySpan<byte> Data(nint encoder)
    {
        NativeException.ThrowIfFailed(NativeMethods.sla_encoder_data(encoder, out byte* data, out nuint size), "Reading the encoded audio");
        return new ReadOnlySpan<byte>(data, checked((int)size));
    }

    private static NativeEncoderHandle Run(AudioBuffer audio, AudioEncodeOptions? options)
    {
        NativeAudioLibrary.ThrowIfUnavailable();
        ArgumentNullException.ThrowIfNull(audio);
        if (options?.Format == AudioEncodingFormat.OggOpus && audio.Channels <= 2 && audio.SampleRate is not (8000 or 12000 or 16000 or 24000 or 48000))
        {
            using AudioBuffer resampled = audio.Resample(48000);
            return Open(resampled, options);
        }

        return Open(audio, options);
    }

    private static NativeEncoderHandle Open(AudioBuffer audio, AudioEncodeOptions? options)
    {
        AudioEncodingFormat format = options?.Format ?? AudioEncodingFormat.WavPcm16;
        if (!Enum.IsDefined(format))
        {
            throw new NotSupportedException($"Unknown audio format {format}.");
        }

        if (format == AudioEncodingFormat.OggOpus)
        {
            if (audio.Channels > 2)
            {
                throw new NotSupportedException("Opus encoding supports mono and stereo audio.");
            }
        }

        int nativeFormat = format switch
        {
            AudioEncodingFormat.WavPcm16 => 1,
            AudioEncodingFormat.WavPcm24 => 2,
            AudioEncodingFormat.WavFloat32 => 3,
            AudioEncodingFormat.OggOpus => 4,
            _ => throw new NotSupportedException($"The native encoder cannot write {format}."),
        };
        int bitrate = options?.BitrateKilobitsPerSecond is int kilobits and > 0 ? checked(kilobits * 1000) : 0;
        int result = NativeMethods.sla_encoder_open(nativeFormat, (uint)audio.SampleRate, (uint)audio.Channels, bitrate, out nint encoder);
        if (result == (int)NativeResult.Unsupported)
        {
            throw new NotSupportedException($"{format} does not support {audio.SampleRate} Hz with {audio.Channels} channel(s).");
        }

        NativeException.ThrowIfFailed(result, "Creating the encoder");
        var handle = new NativeEncoderHandle(encoder);
        try
        {
            using HandleLease lease = handle.Lease();
            int channels = audio.Channels;
            int frames = audio.FrameCount;
            for (int offset = 0; offset < frames; offset += ChunkFrames)
            {
                int count = Math.Min(ChunkFrames, frames - offset);
                fixed (float* pointer = audio.Samples.Span[(offset * channels)..])
                {
                    NativeException.ThrowIfFailed(NativeMethods.sla_encoder_write(lease.Value, pointer, (ulong)count), "Encoding audio");
                }
            }

            NativeException.ThrowIfFailed(NativeMethods.sla_encoder_finish(lease.Value), "Finishing the encoded audio");
            return handle;
        }
        catch
        {
            handle.Dispose();
            throw;
        }
    }
}
