using System.Buffers;
using System.Buffers.Binary;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;

namespace Sharplight.AspNetCore;

/// <summary>
/// The serving layer's per-request buffers (#1517, docs/api/buffers.md): rented from the container's <see cref="BufferPool"/> (hosting registers one,
/// <c>SharplightHostingOptions.ClearBuffersOnReturn</c>) or <see cref="BufferPool.Shared"/>, and binary answers written straight into
/// <see cref="HttpResponse.BodyWriter"/>.
/// </summary>
internal static class ServerBuffers
{
    /// <summary>The pool of the request's per-request buffers.</summary>
    /// <param name="http">The request (its services may hold a <see cref="BufferPool"/>).</param>
    public static BufferPool Pool(HttpContext http) => http.RequestServices?.GetService<BufferPool>() ?? BufferPool.Shared;

    /// <summary>Reads an uploaded file whole into a pooled buffer the caller disposes.</summary>
    /// <param name="http">The request.</param>
    /// <param name="file">The upload.</param>
    public static async Task<PooledBuffer<byte>> ReadAsync(HttpContext http, IFormFile file)
    {
        ArgumentNullException.ThrowIfNull(file);
        var buffer = Pool(http).Rent<byte>(checked((int)file.Length));
        try
        {
            await using var stream = file.OpenReadStream();
            await stream.ReadExactlyAsync(buffer.Memory, http.RequestAborted);
            return buffer;
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
    }

    /// <summary>Decodes an uploaded audio file with the container's decoder (<see cref="ServerAudioFiles.Decode"/>), reading it through a pooled buffer.</summary>
    /// <param name="http">The request.</param>
    /// <param name="file">The upload.</param>
    /// <exception cref="InvalidDataException">The file is corrupt or in an unsupported format.</exception>
    public static async Task<AudioBuffer> DecodeAudioAsync(HttpContext http, IFormFile file)
    {
        using var bytes = await ReadAsync(http, file);
        return ServerAudioFiles.Decode(http, bytes.Memory);
    }

    /// <summary>The byte length of <paramref name="samples"/> samples in <paramref name="format"/>.</summary>
    public static int PcmLength(int samples, AudioConversationApi.PcmFormat format) => checked(samples * (format == AudioConversationApi.PcmFormat.Float32 ? 4 : 2));

    /// <summary>Writes little-endian PCM of float samples (clamped to [-1, 1] for <see cref="AudioConversationApi.PcmFormat.Pcm16"/>) into <paramref name="destination"/>.</summary>
    /// <returns>The bytes written (<see cref="PcmLength"/>).</returns>
    public static int WritePcm(ReadOnlySpan<float> samples, AudioConversationApi.PcmFormat format, Span<byte> destination)
    {
        int length = PcmLength(samples.Length, format);
        ArgumentOutOfRangeException.ThrowIfLessThan(destination.Length, length, nameof(destination));
        if (format == AudioConversationApi.PcmFormat.Float32)
        {
            for (int i = 0; i < samples.Length; i++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(destination[(4 * i)..], samples[i]);
            }

            return length;
        }

        for (int i = 0; i < samples.Length; i++)
        {
            BinaryPrimitives.WriteInt16LittleEndian(destination[(2 * i)..], (short)Math.Clamp((int)MathF.Round(samples[i] * short.MaxValue), short.MinValue, short.MaxValue));
        }

        return length;
    }

    /// <summary>PCM of <paramref name="samples"/> in a pooled buffer the caller disposes.</summary>
    public static PooledBuffer<byte> Pcm(HttpContext http, ReadOnlySpan<float> samples, AudioConversationApi.PcmFormat format)
        => Pcm(Pool(http), samples, format);

    /// <summary>PCM of <paramref name="samples"/> in a buffer rented from <paramref name="pool"/>; the caller disposes it.</summary>
    public static PooledBuffer<byte> Pcm(BufferPool pool, ReadOnlySpan<float> samples, AudioConversationApi.PcmFormat format)
    {
        var buffer = pool.Rent<byte>(PcmLength(samples.Length, format));
        WritePcm(samples, format, buffer.Span);
        return buffer;
    }

    /// <summary>Base64 of the 16-bit PCM of <paramref name="samples"/> (JSON answers), encoded through a pooled buffer.</summary>
    public static string Pcm16Base64(HttpContext http, ReadOnlySpan<float> samples) => Pcm16Base64(Pool(http), samples);

    /// <summary>Base64 of the 16-bit PCM of <paramref name="samples"/>, encoded through a buffer rented from <paramref name="pool"/>.</summary>
    public static string Pcm16Base64(BufferPool pool, ReadOnlySpan<float> samples)
    {
        using var pcm = Pcm(pool, samples, AudioConversationApi.PcmFormat.Pcm16);
        return Convert.ToBase64String(pcm.Span);
    }

    /// <summary>
    /// Writes 16-bit PCM of <paramref name="samples"/> into the response's <see cref="HttpResponse.BodyWriter"/> and flushes it (one streamed chunk).
    /// </summary>
    public static async Task WritePcm16Async(HttpResponse response, ReadOnlyMemory<float> samples, CancellationToken cancellationToken)
    {
        var writer = response.BodyWriter;
        int length = PcmLength(samples.Length, AudioConversationApi.PcmFormat.Pcm16);
        if (length > 0)
        {
            WritePcm(samples.Span, AudioConversationApi.PcmFormat.Pcm16, writer.GetSpan(length));
            writer.Advance(length);
        }

        await writer.FlushAsync(cancellationToken);
    }

    /// <summary>
    /// Writes <paramref name="audio"/> as a 16-bit WAV answer straight into <see cref="HttpResponse.BodyWriter"/> through the encoder's
    /// <see cref="IAudioFileEncoder.Encode(AudioBuffer, IBufferWriter{byte}, AudioEncodeOptions)"/> overload. The built-in WAV encoder's length is known
    /// up front, so the answer keeps its <c>Content-Length</c>; other registered encoders (e.g. <c>AddSharplightAudio()</c>) answer chunked.
    /// </summary>
    public static async Task WriteWavAsync(HttpContext http, AudioBuffer audio)
    {
        var encoder = ServerAudioFiles.Encoder(http);
        http.Response.ContentType = "audio/wav";
        if (encoder is WavAudioFileEncoder)
        {
            http.Response.ContentLength = WavFile.EncodedLength(audio, AudioEncodingFormat.WavPcm16);
        }

        encoder.Encode(audio, http.Response.BodyWriter);
        await http.Response.BodyWriter.FlushAsync(http.RequestAborted);
    }
}
