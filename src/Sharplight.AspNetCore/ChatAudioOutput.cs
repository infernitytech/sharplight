using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Speech;

namespace Sharplight.AspNetCore;

/// <summary>
/// Spoken chat answers on <c>/v1/chat/completions</c> (#998), in OpenAI's shape: a request with <c>"modalities": ["text", "audio"]</c> and
/// <c>"audio": {"voice": ..., "format": "wav" | "pcm16"}</c> gets the answer as <c>message.audio</c> (<c>id</c>, base64 <c>data</c>, <c>transcript</c>,
/// <c>expires_at</c>, <c>format</c>, plus <c>sample_rate</c>) with <c>content</c> null; streamed, <c>delta.audio.transcript</c> carries the text and
/// <c>delta.audio.data</c> base64 16-bit PCM chunks; endpoints mapped with <see cref="SharplightEndpointOptions.Audio"/> off refuse audio output (400). A chat model
/// with its own voice (<see cref="ModelServiceOptions.SpeechOutput"/>, MiniCPM-o 4.5, #1058) speaks itself when the request names no <c>audio.model</c> (a saved
/// <c>audio.voice</c> from the request's own library when it has one, #1222, else the model's): the answer's hidden states drive its speech models, and the audio streams in chunks once the text is complete. Otherwise a speech synthesis model speaks it: <c>audio.model</c>
/// (extension), else the request context's <see cref="SharplightRequestContext.ChatSpeechModel"/>, else <see cref="SharplightServerOptions.ChatSpeechModel"/>, else the
/// registered default synthesizer. Streamed answers are then spoken sentence by sentence while the text is still generated (<see cref="SpeakableSentences"/>), so audio
/// starts after the first sentence; Markdown markup and code are not spoken.
/// </summary>
internal static class ChatAudioOutput
{
    /// <summary>How long the base64 audio of an answer stays valid in OpenAI's sense (<c>expires_at</c>); the server keeps nothing, so this is informational.</summary>
    private static readonly TimeSpan Expiry = TimeSpan.FromHours(1);

    /// <summary>The <c>modalities</c> / <c>audio</c> request: <see langword="null"/> when the client wants text only.</summary>
    public static Request? Parse(JsonElement body, bool stream, int n)
    {
        bool audio = false;
        if (body.Get("modalities") is { } modalities)
        {
            if (modalities.ValueKind != JsonValueKind.Array)
            {
                throw ApiException.BadRequest("'modalities' must be an array of \"text\" and \"audio\".", "modalities");
            }

            foreach (var modality in modalities.EnumerateArray())
            {
                switch (modality.ValueKind == JsonValueKind.String ? modality.GetString() : null)
                {
                    case "text":
                        break;
                    case "audio":
                        audio = true;
                        break;
                    default:
                        throw ApiException.BadRequest("'modalities' must be an array of \"text\" and \"audio\".", "modalities");
                }
            }
        }

        if (!audio)
        {
            return null;
        }

        if (n != 1)
        {
            throw ApiException.BadRequest("Audio output needs 'n' = 1.", "n");
        }

        var settings = body.Obj("audio");
        string format = settings?.Str("format") ?? (stream ? "pcm16" : "wav");
        if (format is not ("wav" or "pcm16"))
        {
            throw ApiException.BadRequest("'audio.format' must be wav or pcm16 (16-bit little-endian mono at the speech model's sample rate).", "audio.format");
        }

        if (stream && format != "pcm16")
        {
            throw ApiException.BadRequest("Streamed audio output needs 'audio.format' pcm16.", "audio.format");
        }

        return new Request(settings?.Str("model"), settings?.Str("voice") is { Length: > 0 } voice ? voice : null, format);
    }

    /// <summary>Refuses audio output on an endpoint mapped with <see cref="SharplightEndpointOptions.Audio"/> off (#1060), before any model is leased.</summary>
    /// <exception cref="ApiException">400: audio is off on the endpoint.</exception>
    public static void CheckAllowed(HttpContext http)
    {
        if (SharplightRequestFeature.Of(http) is { Endpoint.Audio: false })
        {
            throw ApiException.BadRequest("Audio output is turned off on this endpoint: leave \"audio\" out of 'modalities'.", "modalities");
        }
    }

    /// <summary>
    /// What speaks the answers of <paramref name="request"/>: the chat model's own voice when it has one and the request names no <c>audio.model</c> (attach
    /// <see cref="Speaker.Answer"/> to the chat request, <see cref="Attach"/>), else a leased synthesizer; dispose it after the response.
    /// </summary>
    /// <exception cref="ApiException">
    /// Audio is off on the endpoint or no synthesizer is named or registered (400), the named one does not exist (404), or the model's own voice has no voice <c>audio.voice</c> (400).
    /// </exception>
    public static async Task<Speaker> AcquireAsync(HttpContext http, SharplightServerContext ctx, Request request, ModelService chat)
    {
        CheckAllowed(http);
        if (request.Model is null && chat.Options.SpeechOutput is { } own)
        {
            ChatSpokenAnswer answer;
            try
            {
                answer = await own.BeginAnswerAsync(request.Voice, VoiceApi.OwnVoiceLibrary(http), http.RequestAborted);
            }
            catch (ArgumentException e)
            {
                throw ApiException.BadRequest(e.Message, "audio.voice");
            }

            return new Speaker(null, null, new SpeechSynthesisOptions { Voice = answer.Voice }, request.Format, ServerAudioFiles.Encoder(http), answer)
            {
                Pool = ServerBuffers.Pool(http),
                Usage = SharplightRequestFeature.Of(http),
            };
        }

        var models = http.RequestServices.GetService<AudioApiOptions>() ?? new AudioApiOptions();
        var usage = SharplightRequestFeature.Of(http);
        string? name = request.Model ?? usage?.Context.ChatSpeechModel ?? ctx.Options.ChatSpeechModel;
        if (name is null && models.Synthesizers.Count == 0)
        {
            throw ApiException.BadRequest("Audio output needs a speech synthesis model: name one in 'audio.model' (or configure ChatSpeechModel on the server).", "audio.model");
        }

        var (synthesizer, lease) = await AudioApi.AcquireSynthesizerAsync(http, models, name, "audio.model", admit: false);   // the request is admitted and metered for its chat model
        return new Speaker(synthesizer, lease, new SpeechSynthesisOptions { Voice = VoiceApi.Resolve(http, synthesizer, request.Voice) }, request.Format, ServerAudioFiles.Encoder(http))
        {
            Pool = ServerBuffers.Pool(http),
            Usage = usage,
        };
    }

    /// <summary>The chat request with the model's own voice attached (<see cref="ChatRequest.Speech"/>), unchanged for a synthesizer.</summary>
    public static ChatRequest Attach(ChatRequest request, Speaker? speaker) => speaker?.Answer is { } answer ? request with { Speech = answer } : request;

    /// <summary>Speaks a complete answer: the <c>message.audio</c> object, or <see langword="null"/> when the answer has nothing to speak (tool calls only).</summary>
    public static async Task<JsonObject?> SpeakAsync(Speaker speaker, string answer, CancellationToken cancellationToken)
    {
        AudioBuffer mono;
        // The own voice's chunks are gathered in a pooled writer (#1517); the answer only reads them while it encodes.
        using var samples = new PooledBufferWriter<float>(speaker.Pool);
        if (speaker.Answer is { } own)
        {
            int rate = own.SampleRate;
            await foreach (var chunk in own.ReadAudioAsync(cancellationToken))
            {
                using var received = chunk;
                using var part = chunk.ToMono();
                rate = part.SampleRate;
                var source = part.Samples.Span;
                source.CopyTo(samples.GetSpan(source.Length));
                samples.Advance(source.Length);
            }

            if (samples.WrittenCount == 0)
            {
                return null;
            }

            mono = new AudioBuffer(samples.WrittenMemory, rate);
        }
        else
        {
            string text = SpeakableText.From(answer);
            if (text.Length == 0)
            {
                return null;
            }

            using var result = await speaker.Synthesizer!.SynthesizeAsync(text, speaker.Options, cancellationToken);
            mono = result.Audio.ToMono();
        }

        using var owned = mono;
        speaker.Usage?.AddOutputAudio(mono.Duration);
        string data;
        if (speaker.Format == "wav")
        {
            using var wav = speaker.Encoder.Encode(mono);
            data = Convert.ToBase64String(wav.Span);
        }
        else
        {
            data = ServerBuffers.Pcm16Base64(speaker.Pool, mono.Samples.Span);
        }

        return new JsonObject
        {
            ["id"] = NewId(),
            ["data"] = data,
            ["expires_at"] = ExpiresAt(),
            ["transcript"] = answer,
            ["format"] = speaker.Format,
            ["sample_rate"] = mono.SampleRate,
        };
    }

    /// <summary>
    /// The chat events of a one-choice run with the spoken answer mixed in: <see cref="ChatEvent"/>s as they arrive, <see cref="AudioChunk"/>s as the synthesizer
    /// produces them (sentence by sentence, in order), and the finish event only after the last chunk. A failed, timed-out or cancelled generation stops the speech.
    /// </summary>
    public static async IAsyncEnumerable<object> InterleaveAsync(IAsyncEnumerable<ChatEvent> events, Speaker speaker, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var output = Channel.CreateUnbounded<object>(new UnboundedChannelOptions { SingleReader = true });
        var sentences = Channel.CreateUnbounded<string>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        // Set once every text event before the finish is in the output: the own voice's chunks follow the transcript.
        var textWritten = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var speech = speaker.Answer is { } own
            ? Task.Run(() => ForwardAsync(own, speaker, textWritten.Task, output.Writer, stop.Token), CancellationToken.None)
            : Task.Run(() => SpeakSentencesAsync(sentences.Reader, output.Writer, speaker, stop.Token), CancellationToken.None);
        var producer = Task.Run(async () =>
        {
            var splitter = new SpeakableSentences();
            try
            {
                await foreach (var e in events.WithCancellation(stop.Token))
                {
                    if (e.Text is { } content)
                    {
                        foreach (var sentence in splitter.Append(content))
                        {
                            sentences.Writer.TryWrite(sentence);
                        }
                    }

                    if (e.Finish is { } finish)
                    {
                        if (finish is FinishReason.Error or FinishReason.Timeout or FinishReason.Cancelled)
                        {
                            await stop.CancelAsync();
                        }
                        else
                        {
                            if (splitter.Flush() is { } rest)
                            {
                                sentences.Writer.TryWrite(rest);
                            }

                            sentences.Writer.TryComplete();
                            textWritten.TrySetResult();
                            await speech;
                        }
                    }

                    output.Writer.TryWrite(e);
                }

                output.Writer.TryComplete();
            }
            catch (Exception ex)
            {
                await stop.CancelAsync();
                output.Writer.TryComplete(ex);
            }
            finally
            {
                sentences.Writer.TryComplete();
                textWritten.TrySetResult();
            }
        }, CancellationToken.None);

        try
        {
            await foreach (var item in output.Reader.ReadAllAsync(cancellationToken))
            {
                yield return item;
            }
        }
        finally
        {
            await stop.CancelAsync();
            await Task.WhenAll(producer, speech).ContinueWith(_ => { }, TaskScheduler.Default);
        }
    }

    /// <summary>The model's own voice: its chunks as they are decoded, once the producer has written every text event before the finish.</summary>
    private static async Task ForwardAsync(ChatSpokenAnswer answer, Speaker speaker, Task textWritten, ChannelWriter<object> output, CancellationToken cancellationToken)
    {
        await textWritten.WaitAsync(cancellationToken);
        await foreach (var chunk in answer.ReadAudioAsync(cancellationToken))
        {
            using var owned = chunk;
            var mono = chunk.ToMono();
            speaker.Usage?.AddOutputAudio(mono.Duration);
            if (!output.TryWrite(new AudioChunk(mono)))
            {
                mono.Dispose();
            }
        }
    }

    private static async Task SpeakSentencesAsync(ChannelReader<string> sentences, ChannelWriter<object> output, Speaker speaker, CancellationToken cancellationToken)
    {
        await foreach (var sentence in sentences.ReadAllAsync(cancellationToken))
        {
            await foreach (var chunk in speaker.Synthesizer!.SynthesizeStreamingAsync(sentence, speaker.Options, cancellationToken))
            {
                using var owned = chunk;
                if (chunk.Samples.Length > 0)
                {
                    var mono = chunk.ToMono();
                    speaker.Usage?.AddOutputAudio(mono.Duration);
                    if (!output.TryWrite(new AudioChunk(mono)))
                    {
                        mono.Dispose();
                    }
                }
            }
        }
    }

    /// <summary>A new audio id (<c>audio_…</c>).</summary>
    public static string NewId() => "audio_" + Guid.NewGuid().ToString("N")[..24];

    /// <summary>Unix time at which the answer's audio expires (<c>expires_at</c>).</summary>
    public static long ExpiresAt() => DateTimeOffset.UtcNow.Add(Expiry).ToUnixTimeSeconds();

    /// <summary>The parsed audio-output request.</summary>
    /// <param name="Model">The speech synthesis model (<c>audio.model</c>), or <see langword="null"/> for the server's default.</param>
    /// <param name="Voice">The voice (<c>audio.voice</c>), or <see langword="null"/> for the model's default.</param>
    /// <param name="Format"><c>wav</c> or <c>pcm16</c>.</param>
    public sealed record Request(string? Model, string? Voice, string Format);

    /// <summary>A leased synthesizer with the request's settings, or the chat model's own voice (<see cref="Answer"/>, no synthesizer).</summary>
    public sealed record Speaker(ISpeechSynthesizer? Synthesizer, IDisposable? Lease, SpeechSynthesisOptions Options, string Format, IAudioFileEncoder Encoder,
        ChatSpokenAnswer? Answer = null) : IDisposable
    {
        /// <summary>The request's usage, which counts the spoken seconds as output audio, or <see langword="null"/> outside the server pipeline.</summary>
        internal SharplightRequestFeature? Usage { get; init; }

        /// <summary>The pool of the answer's PCM / sample buffers (the request's <see cref="ServerBuffers.Pool"/>).</summary>
        internal BufferPool Pool { get; init; } = BufferPool.Shared;

        public void Dispose()
        {
            Answer?.Dispose();
            Lease?.Dispose();
        }
    }

    /// <summary>A piece of the spoken answer (mono, at the synthesizer's rate).</summary>
    public sealed record AudioChunk(AudioBuffer Audio);
}
