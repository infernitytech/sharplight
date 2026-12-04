using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Speech;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Moshi (<c>kyutai/moshiko-pytorch-bf16</c>, or another release in <c>SHARPLIGHT_MOSHI</c> / <c>SHARPLIGHT_MOSHI_REF</c>, e.g. moshika) against the moshi package (CPU, f32; <c>tools/make_moshi_reference.py</c>: 60 frames of jfk.wav, greedy <c>LMGen</c>): the Mimi codes
/// of the clip and the decode of the codes, the 17 input tokens of every step, the text logits, the temporal transformer's output and the depformer's logits along the reference's
/// tokens (teacher forced), the greedy run, and the streamed conversation against the whole-recording one.
/// </summary>
public class MoshiTests
{
    private static JsonElement Meta(string? reference = null)
        => JsonDocument.Parse(File.ReadAllText(Path.Combine(reference ?? TtsModels.MoshiReference, "meta.json"))).RootElement;

    private static int[] Ints(string name, string? reference = null)
        => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(reference ?? TtsModels.MoshiReference, name))).ToArray();

    private static float[] Floats(string name, string? reference = null)
        => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(reference ?? TtsModels.MoshiReference, name))).ToArray();

    private static void RequireFiles(bool tiny = false)
        => TtsModels.Require(Path.Combine(tiny ? TtsModels.TinyMoshi : TtsModels.Moshi, "model.safetensors"),
            Path.Combine(tiny ? TtsModels.TinyMoshiReference : TtsModels.MoshiReference, "lm_depth_logits.f32"));

    private static double RelativeRms(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        double error = 0;
        double energy = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            error += d * d;
            energy += (double)expected[i] * expected[i];
        }

        return Math.Sqrt(error / energy);
    }

    // The reference's codes [8, frames] as per-frame rows.
    private static int[][] UserFrames(int frames, string? reference = null)
    {
        var codes = Ints("codes.i32", reference);
        return [.. Enumerable.Range(0, frames).Select(f => Enumerable.Range(0, 8).Select(q => codes[(q * frames) + f]).ToArray())];
    }

    private static (int Top, float Margin) Top2(ReadOnlySpan<float> logits)
    {
        int best = Sampler.ArgMax(logits);
        float second = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if (i != best && logits[i] > second)
            {
                second = logits[i];
            }
        }

        return (best, logits[best] - second);
    }

    /// <summary>
    /// Mimi's codes of the clip and the decode of the codes: the whole-window graphs against the package's whole encode / decode, the windowed frame-by-frame encode (up to
    /// <see cref="MoshiConversation.EncodeContextFrames"/> frames of context, packages from before #955), and the streaming graphs (#955, one frame per run, the package's
    /// <c>mimi.streaming()</c>) against its streaming encode (<c>stream_codes.i32</c>) and decode (<c>stream_decoded.f32</c>). The tiny model has the real Mimi.
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void Mimi_codes_and_decode_match_the_reference(bool gpu, bool tiny)
    {
        string reference = tiny ? TtsModels.TinyMoshiReference : TtsModels.MoshiReference;
        TtsModels.Require(Path.Combine(tiny ? TtsModels.TinyMoshi : TtsModels.Moshi, "model.safetensors"), Path.Combine(reference, "stream_decoded.f32"));
        using var model = TtsModels.Load(TtsModels.Open(gpu), tiny ? TtsModels.TinyMoshi : TtsModels.Moshi);
        using var conversation = (MoshiConversation)TtsModels.Conversation(model);
        int frames = Meta(reference).GetProperty("frames").GetInt32();
        var input = Floats("input.f32", reference);
        var codes = conversation.Encode(input, 0, frames, TestContext.Current.CancellationToken);
        var expected = UserFrames(frames, reference);
        int differing = Enumerable.Range(0, frames).Count(f => !codes[f].SequenceEqual(expected[f]));

        // The windowed form: one frame at a time with up to EncodeContextFrames frames of context.
        int windowDiffering = 0;
        for (int f = 0; f < frames; f++)
        {
            int context = Math.Min(MoshiConversation.EncodeContextFrames, f);
            var window = input.AsSpan((f - context) * conversation.FrameSamples, (context + 1) * conversation.FrameSamples).ToArray();
            windowDiffering += conversation.Encode(window, context, 1, TestContext.Current.CancellationToken)[0].SequenceEqual(expected[f]) ? 0 : 1;
        }

        // The streaming graphs against the package's streaming encode (equal to its whole encode).
        var streamExpected = Ints("stream_codes.i32", reference);
        var streamed = conversation.EncodeStream(input, frames, TestContext.Current.CancellationToken);
        int streamDiffering = Enumerable.Range(0, frames).Count(f => Enumerable.Range(0, 8).Any(q => streamed[f][q] != streamExpected[(q * frames) + f]));

        var audio = conversation.Decode(expected, 0, frames);
        double rms = RelativeRms(audio, Floats("decoded.f32", reference));
        var streamAudio = conversation.DecodeStream(expected);
        double streamRms = RelativeRms(streamAudio, Floats("stream_decoded.f32", reference));
        ParityReport.Write($"Moshi{(tiny ? " (tiny)" : "")} Mimi {(gpu ? "gpu" : "cpu")}: {differing} of {frames} frames with other codes (whole clip), {windowDiffering} windowed "
            + $"frame by frame, {streamDiffering} streamed; decode relative RMS {rms:E2}, streamed decode vs the package's streaming decode {streamRms:E2}");
        Assert.Equal(0, differing);
        Assert.Equal(0, windowDiffering);
        Assert.Equal(0, streamDiffering);
        Assert.True(rms < 2e-3, $"decode relative RMS {rms:E2}");
        Assert.True(streamRms < 2e-3, $"streamed decode relative RMS {streamRms:E2}");
    }

    /// <summary>
    /// The streaming Mimi graphs past the transformers' 250-row window and across a reset: the clip encoded three times in a row as one stream gives the whole-window graph's codes
    /// of the same three clips, and a second stream after <see cref="MoshiConversation.EncodeStream"/>'s reset starts again from the reference codes.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Mimi_stream_runs_past_the_window(bool gpu)
    {
        string reference = TtsModels.TinyMoshiReference;
        TtsModels.Require(Path.Combine(TtsModels.TinyMoshi, "model.safetensors"), Path.Combine(reference, "stream_codes.i32"));
        using var model = TtsModels.Load(TtsModels.Open(gpu), TtsModels.TinyMoshi);
        using var conversation = (MoshiConversation)TtsModels.Conversation(model);
        int frames = Meta(reference).GetProperty("frames").GetInt32();
        var clip = Floats("input.f32", reference);
        var input = (float[])[.. clip, .. clip, .. clip, .. clip];
        int total = 4 * frames;
        var whole = conversation.Encode(input, 0, total, TestContext.Current.CancellationToken);
        var streamed = conversation.EncodeStream(input, total, TestContext.Current.CancellationToken);
        int differing = Enumerable.Range(0, total).Count(f => !streamed[f].SequenceEqual(whole[f]));
        var again = conversation.EncodeStream(clip, frames, TestContext.Current.CancellationToken);
        var expected = UserFrames(frames, reference);
        int restart = Enumerable.Range(0, frames).Count(f => !again[f].SequenceEqual(expected[f]));
        ParityReport.Write($"Moshi Mimi {(gpu ? "gpu" : "cpu")} stream of {total} frames ({2 * total} transformer rows): {differing} frames with other codes than the whole-window graph, "
            + $"{restart} after a reset");
        Assert.Equal(0, differing);
        Assert.Equal(0, restart);
    }

    /// <summary>Along the reference's tokens, the inputs are the reference's, and the text and depformer choices agree with its unless its own margin is small.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void Lm_matches_the_reference_teacher_forced(bool gpu, bool tiny)
    {
        RequireFiles(tiny);
        string reference = tiny ? TtsModels.TinyMoshiReference : TtsModels.MoshiReference;
        using var model = TtsModels.Load(TtsModels.Open(gpu), tiny ? TtsModels.TinyMoshi : TtsModels.Moshi);
        using var client = (MoshiConversation)TtsModels.Conversation(model);
        var meta = Meta(reference);
        int steps = meta.GetProperty("steps").GetInt32();
        int textCard = meta.GetProperty("text_card").GetInt32();
        int card = meta.GetProperty("card").GetInt32();
        var user = UserFrames(meta.GetProperty("frames").GetInt32(), reference);
        var inputs = Ints("lm_inputs.i32", reference);
        var textTokens = Ints("lm_text_tokens.i32", reference);
        var audioTokens = Ints("lm_audio_tokens.i32", reference);
        var textLogits = Floats("lm_text_logits.f32", reference);
        var hiddens = Floats("lm_hidden.f32", reference);
        var depthLogits = Floats("lm_depth_logits.f32", reference);
        int step = 0;
        int textHard = 0;
        int depthHard = 0;
        double worstText = 0;
        double worstDepth = 0;
        double hiddenError = 0;
        var conversation = client.Start(new SpeechConversationOptions { AudioSampling = SamplingOptions.Greedy, TextSampling = SamplingOptions.Greedy }, (logits, hidden, depth) =>
        {
            var expected = textLogits.AsSpan(step * textCard, textCard);
            var (top, margin) = Top2(expected);
            if (Sampler.ArgMax(logits) != top && margin > 0.05f)
            {
                textHard++;
            }

            worstText = Math.Max(worstText, Math.Abs(logits[top] - expected[top]));
            hiddenError = Math.Max(hiddenError, RelativeRms(hidden, hiddens.AsSpan(step * hidden.Length, hidden.Length)));
            for (int k = 0; k < depth.Count; k++)
            {
                var reference = depthLogits.AsSpan(((step * 8) + k) * card, card);
                var (best, gap) = Top2(reference);
                if (Sampler.ArgMax(depth[k]) != best && gap > 0.05f)
                {
                    depthHard++;
                }

                worstDepth = Math.Max(worstDepth, Math.Abs(depth[k][best] - reference[best]));
            }
        });
        int inputMismatches = 0;
        for (; step < steps; step++)
        {
            conversation.Force = (textTokens[step], audioTokens.AsSpan(step * 8, 8).ToArray());
            conversation.Step(user[step]);
            inputMismatches += conversation.LastInput!.SequenceEqual(inputs.AsSpan(step * 17, 17).ToArray()) ? 0 : 1;
        }

        ParityReport.Write($"Moshi{(tiny ? " (tiny)" : "")} LM {(gpu ? "gpu" : "cpu")}: teacher forced over {steps} steps, input mismatches {inputMismatches}, text disagreements {textHard}, "
            + $"depformer {depthHard}, worst top text logit error {worstText:E2}, depformer {worstDepth:E2}, temporal output relative RMS {hiddenError:E2}");
        Assert.Equal(0, inputMismatches);
        Assert.Equal(0, textHard);
        Assert.Equal(0, depthHard);
        Assert.True(worstText < 0.25 && worstDepth < 0.25, $"worst top logit error {worstText:E2} / {worstDepth:E2}");

        // The undelayed frames are the reference's LMGen outputs (text token and 8 codes, from the second step on).
        var outputs = Ints("lm_outputs.i32", reference);
        for (int f = 0; f < conversation.Frames.Count; f++)
        {
            Assert.Equal(outputs.AsSpan((f + 1) * 9, 9).ToArray(), (int[])[conversation.TextTokens[f], .. conversation.Frames[f]]);
        }
    }

    /// <summary>
    /// Past the temporal transformer's 3000-frame context (#872): along the tokens of the package's greedy LMGen run on the tiny model (its RingKVCache attends to keys with
    /// <c>0 &lt;= pos_q - pos_k &lt; 3000</c>), the temporal transformer's output and the text and depformer choices stay the reference's over 9600 frames; the session's cache
    /// positions move back by a ring twice on the way (<see cref="InferenceSession.WrapsCachePositions"/>).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Conversation_runs_past_the_context_like_the_ring_cache(bool gpu)
    {
        string reference = TtsModels.TinyMoshiLongReference;
        TtsModels.Require(Path.Combine(TtsModels.TinyMoshi, "model.safetensors"), Path.Combine(reference, "lm_hidden.f32"), Path.Combine(TtsModels.TinyMoshiReference, "codes.i32"));
        using var model = TtsModels.Load(TtsModels.Open(gpu), TtsModels.TinyMoshi);
        using var client = (MoshiConversation)TtsModels.Conversation(model);
        var meta = Meta(reference);
        int steps = meta.GetProperty("steps").GetInt32();
        int width = meta.GetProperty("hidden").GetInt32();
        int context = meta.GetProperty("context").GetInt32();
        var user = UserFrames(meta.GetProperty("code_frames").GetInt32(), TtsModels.TinyMoshiReference);
        var textTokens = Ints("lm_text_tokens.i32", reference);
        var audioTokens = Ints("lm_audio_tokens.i32", reference);
        var hiddens = Floats("lm_hidden.f32", reference);
        var textMargins = Floats("lm_text_margins.f32", reference);
        var depthMargins = Floats("lm_depth_margins.f32", reference);
        int step = 0;
        int textHard = 0;
        int depthHard = 0;
        double worstBefore = 0;
        double worstAfter = 0;
        var conversation = client.Start(new SpeechConversationOptions { AudioSampling = SamplingOptions.Greedy, TextSampling = SamplingOptions.Greedy }, (logits, hidden, depth) =>
        {
            textHard += Sampler.ArgMax(logits) != textTokens[step] && textMargins[step] > 0.05f ? 1 : 0;
            for (int k = 0; k < depth.Count; k++)
            {
                depthHard += Sampler.ArgMax(depth[k]) != audioTokens[(step * 8) + k] && depthMargins[(step * 8) + k] > 0.05f ? 1 : 0;
            }

            double rms = RelativeRms(hidden, hiddens.AsSpan(step * width, width));
            if (step < context)
            {
                worstBefore = Math.Max(worstBefore, rms);
            }
            else
            {
                worstAfter = Math.Max(worstAfter, rms);
            }
        });
        var watch = System.Diagnostics.Stopwatch.StartNew();
        for (; step < steps; step++)
        {
            conversation.Force = (textTokens[step], audioTokens.AsSpan(step * 8, 8).ToArray());
            conversation.Step(user[step % user.Length]);
        }

        ParityReport.Write($"Moshi (tiny) {(gpu ? "gpu" : "cpu")} past the {context}-frame context: {steps} steps teacher forced ({watch.Elapsed.TotalMilliseconds / steps:F2} ms per step), "
            + $"text disagreements {textHard}, depformer {depthHard}, temporal output relative RMS {worstBefore:E2} up to frame {context}, {worstAfter:E2} after");
        Assert.Equal(steps - 1, conversation.Frames.Count);
        Assert.Equal(0, textHard);
        Assert.Equal(0, depthHard);
        Assert.True(worstAfter < Math.Max(2 * worstBefore, 1e-3), $"temporal output relative RMS {worstAfter:E2} past the context ({worstBefore:E2} before)");
    }

    /// <summary>The greedy run follows the reference's tokens up to its first near tie, and its text is the reference's when no tie came first.</summary>
    [Fact]
    public async Task Greedy_conversation_follows_the_reference()
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu: true), TtsModels.Moshi);
        using var client = (MoshiConversation)TtsModels.Conversation(model);
        var meta = Meta();
        int frames = meta.GetProperty("frames").GetInt32();
        var greedy = new SpeechConversationOptions { AudioSampling = SamplingOptions.Greedy, TextSampling = SamplingOptions.Greedy, ListenAfter = TimeSpan.Zero };
        var input = new AudioBuffer(Floats("input.f32"), 24000);
        await client.RespondAsync(input, greedy, TestContext.Current.CancellationToken);   // compiles the graphs
        var watch = System.Diagnostics.Stopwatch.StartNew();
        var result = await client.RespondAsync(input, greedy, TestContext.Current.CancellationToken);
        double perFrame = watch.Elapsed.TotalMilliseconds / frames;
        Assert.Equal(frames * client.FrameSamples, result.Audio.Samples.Length);

        // Streamed one frame per chunk (#955: the streaming codec encodes and decodes one frame per chunk; the windowed one up to 129 and 33).
        async IAsyncEnumerable<AudioBuffer> Microphone()
        {
            for (int start = 0; start < input.Samples.Length; start += client.FrameSamples)
            {
                await Task.Yield();
                yield return new AudioBuffer(input.Samples.Slice(start, Math.Min(client.FrameSamples, input.Samples.Length - start)), 24000);
            }
        }

        watch.Restart();
        var streamedText = new System.Text.StringBuilder();
        await foreach (var update in client.RespondStreamingAsync(Microphone(), greedy with { ChunkFrames = 1 }, TestContext.Current.CancellationToken))
        {
            streamedText.AppendJoin("", update.Words.Select(w => w.Text));
        }

        double streamedPerFrame = watch.Elapsed.TotalMilliseconds / frames;

        var outputs = Ints("lm_outputs.i32");
        var conversation = client.Start(greedy);
        var user = UserFrames(frames);
        int same = 0;
        for (int f = 0; f < frames; f++)
        {
            conversation.Step(user[f]);
            if (f > 0 && same == f - 1 && outputs.AsSpan(f * 9, 9).SequenceEqual((int[])[conversation.TextTokens[f - 1], .. conversation.Frames[f - 1]]))
            {
                same++;
            }
        }

        ParityReport.Write($"Moshi greedy: {same} of {frames - 1} frames equal to the reference's, text '{result.Text}' (reference '{meta.GetProperty("text").GetString()}'), "
            + $"{perFrame:F1} ms per 80 ms frame (encode, step, decode), {streamedPerFrame:F1} ms streamed one frame per chunk{(DiagnosticSwitches.MoshiWindowedCodec ? " (windowed codec)" : "")}");
        Assert.True(same >= 10, $"only {same} frames follow the reference");
        Assert.Equal(result.Text, streamedText.ToString().Trim());
    }

    /// <summary>A conversation streamed in small input buffers gives the whole-recording result: the same text and nearly the same audio.</summary>
    [Fact]
    public async Task Streamed_conversation_equals_the_whole_recording()
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu: true), TtsModels.Moshi);
        using var client = TtsModels.Conversation(model);
        var options = new SpeechConversationOptions
        {
            AudioSampling = new SamplingOptions { Seed = 7 }, ListenAfter = TimeSpan.FromSeconds(2), ChunkFrames = 3,
        };
        var input = new AudioBuffer(Floats("input.f32"), 24000);
        var whole = await client.RespondAsync(input, options, TestContext.Current.CancellationToken);

        async IAsyncEnumerable<AudioBuffer> Microphone()
        {
            var samples = input.Samples;
            for (int start = 0; start < samples.Length; start += 1000)
            {
                await Task.Yield();
                yield return new AudioBuffer(samples.Slice(start, Math.Min(1000, samples.Length - start)), 24000);
            }
        }

        var audio = new List<float>();
        var text = new List<string>();
        long samplesSoFar = 0;
        await foreach (var update in client.RespondStreamingAsync(Microphone(), options, TestContext.Current.CancellationToken))
        {
            Assert.Equal(TimeSpan.FromTicks(samplesSoFar * TimeSpan.TicksPerSecond / 24000), update.Time);
            audio.AddRange(update.Audio.Samples.Span);
            text.AddRange(update.Words.Select(w => w.Text));
            samplesSoFar += update.Audio.Samples.Length;
        }

        Assert.Equal(whole.Words.Select(w => w.Text), text);
        int length = Math.Min(audio.Count, whole.Audio.Samples.Length);
        Assert.True(length >= whole.Audio.Samples.Length - client.FrameSamples, $"{audio.Count} streamed samples, {whole.Audio.Samples.Length} whole");
        double rms = RelativeRms(audio.ToArray().AsSpan(0, length), whole.Audio.Samples.Span[..length]);
        ParityReport.Write($"Moshi streamed vs whole: text '{whole.Text}', audio relative RMS {rms:E2}");
        Assert.True(rms < 0.05, $"streamed audio relative RMS {rms:E2}");
    }

    /// <summary>
    /// The cost of the codec per streamed frame (#955), on the tiny model (the real Mimi, a tiny LM): a conversation streamed one frame per chunk (<c>ChunkFrames</c> 1) with the
    /// windowed codec runs (<c>SHARPLIGHT_MOSHI_WINDOWED_CODEC=1</c>: up to 129 frames encoded and 33 decoded per frame) and with the streaming graphs (one frame each). Greedy, both
    /// give the same text (the codes of both encoders are the whole clip's); the streamed audio is the whole-window decode of the conversation's frames. The windowed decode is
    /// not: 32 frames of context are too few for the tiny LM's random codes (the package's own windowed decode of random codes is 8.9e-2 off its whole decode).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Streamed_conversation_codec_cost_per_frame(bool gpu)
    {
        string reference = TtsModels.TinyMoshiReference;
        TtsModels.Require(Path.Combine(TtsModels.TinyMoshi, "model.safetensors"), Path.Combine(reference, "input.f32"));
        using var model = TtsModels.Load(TtsModels.Open(gpu), TtsModels.TinyMoshi);
        using var client = TtsModels.Conversation(model);
        var options = new SpeechConversationOptions
        {
            AudioSampling = SamplingOptions.Greedy, TextSampling = SamplingOptions.Greedy, ListenAfter = TimeSpan.FromSeconds(1.6), ChunkFrames = 1,
        };
        var input = new AudioBuffer(Floats("input.f32", reference), 24000);

        async Task<(double PerFrame, float[] Audio, string Text)> Run(bool windowed)
        {
            FeatureToggles.Set("SHARPLIGHT_MOSHI_WINDOWED_CODEC", windowed ? "1" : null);
            try
            {
                async IAsyncEnumerable<AudioBuffer> Microphone()
                {
                    for (int start = 0; start < input.Samples.Length; start += client.FrameSamples)
                    {
                        await Task.Yield();
                        yield return new AudioBuffer(input.Samples.Slice(start, Math.Min(client.FrameSamples, input.Samples.Length - start)), 24000);
                    }
                }

                await foreach (var _ in client.RespondStreamingAsync(Microphone(), options, TestContext.Current.CancellationToken))
                {
                    // Compiles the graphs.
                }

                var audio = new List<float>();
                var text = new System.Text.StringBuilder();
                var watch = System.Diagnostics.Stopwatch.StartNew();
                await foreach (var update in client.RespondStreamingAsync(Microphone(), options, TestContext.Current.CancellationToken))
                {
                    audio.AddRange(update.Audio.Samples.Span);
                    text.AppendJoin("", update.Words.Select(w => w.Text));
                }

                // The clip's frames and the 1.6 s (20 frames) of listening after it.
                int frames = ((input.Samples.Length + client.FrameSamples - 1) / client.FrameSamples) + 20;
                return (watch.Elapsed.TotalMilliseconds / frames, [.. audio], text.ToString());
            }
            finally
            {
                FeatureToggles.Set("SHARPLIGHT_MOSHI_WINDOWED_CODEC", null);
            }
        }

        var windowed = await Run(windowed: true);
        var streamed = await Run(windowed: false);

        // The same conversation stepped by hand, its frames decoded as a whole.
        var moshi = (MoshiConversation)client;
        var samples = input.Samples.ToArray();
        int frames = (samples.Length / client.FrameSamples) + 20;
        Array.Resize(ref samples, frames * client.FrameSamples);
        var codes = moshi.EncodeStream(samples, frames, TestContext.Current.CancellationToken);
        var conversation = moshi.Start(options);
        foreach (var frame in codes)
        {
            conversation.Step(frame);
        }

        var whole = moshi.Decode(conversation.Frames, 0, conversation.Frames.Count);
        Assert.Equal(whole.Length, streamed.Audio.Length);
        double rms = RelativeRms(streamed.Audio, whole);
        double windowedRms = RelativeRms(windowed.Audio, whole);
        ParityReport.Write($"Moshi (tiny) {(gpu ? "gpu" : "cpu")} streamed one frame per chunk: windowed codec {windowed.PerFrame:F1} ms per frame, streaming codec {streamed.PerFrame:F1} ms "
            + $"(LM included); audio vs the whole decode of the frames, relative RMS: streaming {rms:E2}, windowed {windowedRms:E2}");
        Assert.Equal(windowed.Text, streamed.Text);
        Assert.True(rms < 2e-3, $"streamed audio relative RMS {rms:E2} against the whole decode");
    }

    /// <summary>The tiny model converted to a <c>.slm</c> package and loaded again gives the same conversation (codes, text and audio).</summary>
    [Fact]
    public async Task Package_round_trip_gives_the_same_conversation()
    {
        RequireFiles(tiny: true);
        string folder = Path.Combine(Path.GetTempPath(), "tts-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"moshi-{Guid.NewGuid():N}.slm");
        try
        {
            TtsModels.Services.GetRequiredService<PackageTools>().Convert(TtsModels.TinyMoshi, path, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(ModelKinds.SpeechToSpeech, ModelPackage.Inspect(path).Definition.Description.Kind);
            var options = new SpeechConversationOptions { AudioSampling = new SamplingOptions { Seed = 3 }, ListenAfter = TimeSpan.FromSeconds(0.5) };
            var input = new AudioBuffer(Floats("input.f32", TtsModels.TinyMoshiReference), 24000);
            using var original = TtsModels.Load(TtsModels.Open(false), TtsModels.TinyMoshi);
            using var packaged = TtsModels.Load(TtsModels.Open(false), path);
            using var a = TtsModels.Conversation(original);
            using var b = TtsModels.Conversation(packaged);
            var expected = await a.RespondAsync(input, options, TestContext.Current.CancellationToken);
            var actual = await b.RespondAsync(input, options, TestContext.Current.CancellationToken);
            Assert.Equal(expected.Text, actual.Text);
            Assert.Equal(expected.Audio.Samples.ToArray(), actual.Audio.Samples.ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }
}
