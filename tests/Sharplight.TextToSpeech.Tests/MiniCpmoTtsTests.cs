using System.Runtime.InteropServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Import.Gguf;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// MiniCPM-o 4.5's TTS (openbmb's <c>tts/MiniCPM-o-4_5-tts-F16.gguf</c>) against <c>MiniCPMTTS</c> of the release's remote code (float32 on the CPU, on the GGUF's
/// weights; <c>tools/make_minicpmo_tts_reference.py</c>) for a fixed input (the LLM tokens of a sentence and seeded hidden states): the condition rows, the first
/// step's logits and the greedy tokens (the reference's draw replaced by the arg max, after its repetition penalty). End to end, the MiniCPM-o LLM's hidden states
/// for a teacher-forced spoken answer go through the generator and token2wav, and whisper.cpp base.en hears the sentence.
/// </summary>
public class MiniCpmoTtsTests
{
    private static readonly string s_root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "MiniCPM-o-4_5");

    private static string Model => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_TTS") is { Length: > 0 } path ? path : Path.Combine(s_root, "tts", "MiniCPM-o-4_5-tts-F16.gguf");

    private static string Projector => Path.Combine(Path.GetDirectoryName(Model)!, "MiniCPM-o-4_5-projector-F16.gguf");

    private static string Reference => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_TTS_REF") is { Length: > 0 } path ? path : Path.Combine(s_root, "tts-ref");

    private static string StreamReference => Path.Combine(Path.GetDirectoryName(Reference)!, "tts-stream-ref");

    private static string Llm => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_LLM") is { Length: > 0 } path ? path : Path.Combine(s_root, "MiniCPM-o-4_5-Q4_K_M.gguf");

    private static string Token2Wav => Path.Combine(s_root, "token2wav-gguf");

    private static string Whisper => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "whisper.cpp", "ggml-base.en.bin");

    private static float[] Floats(string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(Reference, name + ".bin"))).ToArray();

    private static int[] Ints(string name) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(Reference, name + ".bin"))).ToArray();

    private static void RequireReference() => TtsModels.Require(Model, Path.Combine(Reference, "speech_tokens.bin"));

    private static MiniCpmoTts Generator(TaskModel model)
        => Assert.IsType<MiniCpmoTts>(TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<MiniCpmoTts>(model));

    [Fact]
    public void Importer_maps_the_tts_gguf()
    {
        TtsModels.Require(Model);
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var tts = Generator(model);
        Assert.Equal(MiniCpmoTtsAdapter.Architecture, model.Definition.Architecture);
        Assert.Equal(ModelKinds.SpeechSynthesis, model.Description.Kind);
        Assert.Equal(6561, tts.EndToken);
        Assert.Equal(4096, tts.LlmHiddenSize);
        Assert.Equal(768, tts.Width);
        Assert.Equal(new[] { 4218, 4218, 4218, 7 }, tts.WithSilence([7]));
        var head = model.Definition.Weights["lm_head.weight"];
        Assert.Equal(6562, head.Shape[0].Fixed);
        Assert.Equal(768, head.Shape[1].Fixed);
        Assert.DoesNotContain(model.Definition.Weights.Keys, k => k.StartsWith("projector_spk", StringComparison.Ordinal));
        Assert.Throws<NotSupportedException>(() => TtsModels.Synthesizer(model));
        if (File.Exists(Projector))
        {
            // The separate projector GGUF holds projector_semantic, bit for bit.
            using var projector = GgufFile.Open(Projector);
            using var file = File.OpenRead(Projector);
            foreach (var tensor in projector.Tensors)
            {
                var imported = model.Definition.Weights[MiniCpmoTtsAdapter.ProjectorPrefix + tensor.Name];
                var stored = new byte[tensor.ByteSize];
                file.Position = tensor.Offset;
                file.ReadExactly(stored);
                Assert.Equal(stored, imported.ReadArray());
            }
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Condition_and_first_logits_match_the_reference(bool gpu)
    {
        RequireReference();
        using var model = TtsModels.Load(TtsModels.Open(gpu), Model);
        using var tts = Generator(model);
        var condition = tts.Condition(Ints("text_tokens"), Floats("hidden"));
        double conditionError = RelativeError(Floats("condition"), condition);
        float[]? first = null;
        tts.SpeechTokens(condition, new SamplingOptions { Temperature = 0f }, maxTokens: 2, cancellationToken: TestContext.Current.CancellationToken, observe: l => first ??= l);
        double logitsError = RelativeError(Floats("logits0"), first!);
        ParityReport.Write($"MiniCPM-o TTS {(gpu ? "gpu" : "cpu")}: condition relative RMS error {conditionError:E2}, first logits {logitsError:E2}");
        Assert.True(conditionError < 1e-5, $"condition relative RMS error {conditionError:E2}");
        Assert.True(logitsError < 1e-2, $"first logits relative RMS error {logitsError:E2}");
    }

    /// <summary>Greedy tokens: equal to the reference's, or, after a near tie, every teacher-forced step's choice equal where the reference's margin is clear.</summary>
    [Fact]
    public void Greedy_tokens_match_the_reference()
    {
        RequireReference();
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var tts = Generator(model);
        var reference = Ints("speech_tokens");
        var greedy = new SamplingOptions { Temperature = 0f, RepetitionPenalty = tts.DefaultSampling.RepetitionPenalty, RepetitionWindow = tts.DefaultSampling.RepetitionWindow };
        int maxTokens = reference.Length + 1;
        var condition = tts.Condition(Ints("text_tokens"), Floats("hidden"));
        var tokens = tts.SpeechTokens(condition, greedy, maxTokens, TestContext.Current.CancellationToken);
        int same = 0;
        while (same < Math.Min(tokens.Length, reference.Length) && tokens[same] == reference[same])
        {
            same++;
        }

        // Teacher forcing: the engine's choice at every step of the reference's sequence (penalty over the reference's previous tokens).
        var steps = new List<float[]>();
        tts.SpeechTokens(condition, greedy, maxTokens, TestContext.Current.CancellationToken, observe: steps.Add, forced: reference);
        int agree = 0;
        double widestMargin = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            var sampler = new MiniCpmoTtsSampler(greedy, steps[i].Length);
            var logits = (float[])steps[i].Clone();
            int choice = sampler.Next(logits, reference[..i], tts.EndToken, maskEnd: i < 50);
            if (choice == reference[i])
            {
                agree++;
            }
            else
            {
                widestMargin = Math.Max(widestMargin, Math.Abs(logits[choice] - logits[reference[i]]));
            }
        }

        ParityReport.Write($"MiniCPM-o TTS cpu: greedy tokens equal for {same} of {reference.Length}; teacher-forced choices {agree} of {reference.Length}"
            + (agree < reference.Length ? $" (largest disagreement margin {widestMargin:E2})" : ""));
        Assert.True(same == reference.Length && tokens.Length == reference.Length || agree >= reference.Length - 2,
            $"greedy tokens equal for {same} of {reference.Length}, teacher-forced choices {agree}");
    }

    /// <summary>
    /// The streaming mode (#1158) against <c>TTSStreamingGenerator.generate_with_buffer</c> (<c>tools/make_minicpmo_tts_reference.py --streaming 10</c>: a 25-token
    /// sentence in text chunks of 10, 10 and 5, the last with the text end row, each chunk's speech tokens until its end token, greedy after the repetition
    /// penalty, at most 120 tokens per chunk): each chunk's first logits under teacher forcing, the per-chunk token counts and the greedy tokens (equal, or after
    /// a near tie every teacher-forced choice equal but two).
    /// </summary>
    [Fact]
    public void Streaming_tokens_match_the_reference()
    {
        TtsModels.Require(Model, Path.Combine(StreamReference, "stream_tokens.bin"));
        int[] Load(string name) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(StreamReference, name + ".bin"))).ToArray();
        var text = Load("text_tokens");
        var hidden = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(StreamReference, "hidden.bin"))).ToArray();
        var firstLogits = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(StreamReference, "stream_logits.bin"))).ToArray();
        var counts = Load("stream_chunks");
        var reference = Load("stream_tokens");
        int chunkCount = counts.Length / 2;
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var tts = Generator(model);
        int llmWidth = tts.LlmHiddenSize;
        var chunks = new List<(int[] Tokens, float[] Hidden, bool Last)>();
        var forced = new List<IReadOnlyList<int>>();
        for (int c = 0, begin = 0, produced = 0; c < chunkCount; c++)
        {
            int n = counts[2 * c];
            chunks.Add((text[begin..(begin + n)], hidden[(begin * llmWidth)..((begin + n) * llmWidth)], c == chunkCount - 1));
            forced.Add(reference[produced..(produced + counts[2 * c + 1])]);
            begin += n;
            produced += counts[2 * c + 1];
        }

        var greedy = new SamplingOptions { Temperature = 0f, RepetitionPenalty = tts.DefaultSampling.RepetitionPenalty, RepetitionWindow = tts.DefaultSampling.RepetitionWindow };
        var ct = TestContext.Current.CancellationToken;
        var tokens = tts.StreamSpeechTokens(chunks, greedy, chunkMaxTokens: 120, cancellationToken: ct);
        int same = 0;
        while (same < Math.Min(tokens.Length, reference.Length) && tokens[same] == reference[same])
        {
            same++;
        }

        // Teacher forcing: every step's logits along the reference's tokens (each chunk: its tokens, then the step that chose the end token).
        var steps = new List<float[]>();
        var forcedTokens = tts.StreamSpeechTokens(chunks, greedy, chunkMaxTokens: 120, cancellationToken: ct, observe: steps.Add, forced: forced);
        Assert.Equal(reference, forcedTokens);
        Assert.Equal(reference.Length + chunkCount, steps.Count);
        double worst = 0;
        int agree = 0;
        int decisions = 0;
        double widestMargin = 0;
        var previous = new List<int>();
        for (int c = 0, step = 0; c < chunkCount; c++)
        {
            worst = Math.Max(worst, RelativeError(firstLogits.AsSpan(c * steps[0].Length, steps[0].Length).ToArray(), steps[step]));
            foreach (int expected in (int[])[.. forced[c], tts.EndToken])
            {
                var sampler = new MiniCpmoTtsSampler(greedy, steps[step].Length);
                var logits = (float[])steps[step].Clone();
                int choice = sampler.Next(logits, previous, tts.EndToken, maskEnd: false);
                decisions++;
                if (choice == expected)
                {
                    agree++;
                }
                else
                {
                    widestMargin = Math.Max(widestMargin, Math.Abs(logits[choice] - logits[expected]));
                }

                if (expected != tts.EndToken)
                {
                    previous.Add(expected);
                }

                step++;
            }
        }

        ParityReport.Write($"MiniCPM-o TTS streaming cpu: chunk first logits worst relative RMS error {worst:E2}; greedy tokens equal for {same} of {reference.Length}"
            + $" ({tokens.Length} generated); teacher-forced choices {agree} of {decisions}" + (agree < decisions ? $" (largest disagreement margin {widestMargin:E2})" : ""));
        Assert.True(worst < 1e-2, $"chunk first logits relative RMS error {worst:E2}");
        Assert.True(same == reference.Length && tokens.Length == reference.Length || agree >= decisions - 2,
            $"greedy tokens equal for {same} of {reference.Length}, teacher-forced choices {agree} of {decisions}");
    }

    /// <summary>
    /// A streaming chunk whose speech does not end (#1577): teacher-forced past the default bound, a chunk stops after <see cref="MiniCpmoTts.StreamingChunkLimit"/>
    /// tokens of its text (the reference's only bound is its 500 steps); an explicit <c>chunkMaxTokens</c> still takes them all.
    /// </summary>
    [Fact]
    public void Streaming_chunk_stops_at_the_text_bound()
    {
        Assert.Equal(MiniCpmoTts.StreamingChunkAllowance, MiniCpmoTts.StreamingChunkLimit(0));
        Assert.Equal(260, MiniCpmoTts.StreamingChunkLimit(MiniCpmoTts.StreamingTextChunk));
        Assert.Equal(MiniCpmoTts.StreamingChunkMaxTokens, MiniCpmoTts.StreamingChunkLimit(1000));
        TtsModels.Require(Model, Path.Combine(StreamReference, "stream_tokens.bin"));
        var text = MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(StreamReference, "text_tokens.bin"))).ToArray();
        var hidden = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(StreamReference, "hidden.bin"))).ToArray();
        var reference = MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(StreamReference, "stream_tokens.bin"))).ToArray();
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var tts = Generator(model);
        int n = Math.Min(MiniCpmoTts.StreamingTextChunk, text.Length);
        (int[] Tokens, float[] Hidden, bool Last)[] chunk = [(text[..n], hidden[..(n * tts.LlmHiddenSize)], false)];
        int[] babble = [.. Enumerable.Range(0, 400).Select(i => reference[i % reference.Length])];
        var ct = TestContext.Current.CancellationToken;
        var bounded = tts.StreamSpeechTokens(chunk, cancellationToken: ct, forced: [babble]);
        Assert.Equal(babble[..MiniCpmoTts.StreamingChunkLimit(n)], bounded);
        var explicitBound = tts.StreamSpeechTokens(chunk, chunkMaxTokens: MiniCpmoTts.StreamingChunkMaxTokens, cancellationToken: ct, forced: [babble]);
        Assert.Equal(babble, explicitBound);
    }

    /// <summary>
    /// Text → tokens → audio: the MiniCPM-o LLM (Q4_K_M) reads a teacher-forced answer (<c>&lt;|tts_bos|&gt;</c> sentence <c>&lt;|tts_eos|&gt;</c>, as
    /// <c>MiniCPMO.chat(teacher_forcing=True)</c> builds it); its final hidden states at the sentence's tokens condition the generator (seeded sampling with the
    /// release's settings); token2wav decodes the tokens after the silence prefix, and whisper.cpp base.en hears the sentence.
    /// </summary>
    [Fact]
    public async Task Speaks_a_sentence_end_to_end()
    {
        TtsModels.Require(Model, Llm, Path.Combine(Token2Wav, "prompt_cache.gguf"), Whisper);
        const string Sentence = "The quick brown fox jumps over the lazy dog.";
        var slot = TtsModels.Open(false);
        int[] spoken;
        float[] hidden;
        using (var llmModel = TtsModels.Load(slot, Llm))
        {
            using var llm = new LlmModel(llmModel, leaveOpen: true);
            string prefix = "<|im_start|>user\nSay this sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>";
            int[] head = llm.Tokenizer.Encode(prefix, addSpecial: false, parseSpecial: true);
            spoken = llm.Tokenizer.Encode(Sentence, addSpecial: false, parseSpecial: false);
            int[] tail = llm.Tokenizer.Encode("<|tts_eos|>", addSpecial: false, parseSpecial: true);
            Assert.Single(tail);
            using var session = llm.CreateSession();
            session.CaptureHidden = true;
            int[] prompt = [.. head, .. spoken, .. tail];
            Assert.True(prompt.Length <= session.MaxBatchTokens, "the prompt must run in one pass");
            session.Process(prompt);
            int width = session.LastHidden.Length / prompt.Length;
            hidden = session.LastHidden.Slice(head.Length * width, spoken.Length * width).ToArray();
        }

        int[] tokens;
        using (var model = TtsModels.Load(slot, Model))
        using (var tts = Generator(model))
        {
            Assert.Equal(spoken, tts.TextTokens(Sentence));
            tokens = tts.SpeechTokens(spoken, hidden, tts.DefaultSampling with { Seed = 992 }, cancellationToken: TestContext.Current.CancellationToken);
            tokens = tts.WithSilence(tokens);
        }

        using var t2wModel = TtsModels.Load(slot, Token2Wav);
        using var codec = TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(t2wModel);
        var audio = await codec.DecodeAsync(new CodecCodes(1, tokens.Length, tokens), TestContext.Current.CancellationToken);
        using var whisper = TtsModels.Load(slot, Whisper);
        using var recognizer = TtsModels.Recognizer(whisper);
        var text = (await recognizer.TranscribeAsync(audio, null, TestContext.Current.CancellationToken)).Text;
        ParityReport.Write($"MiniCPM-o TTS end to end cpu: {tokens.Length} tokens, {audio.Samples.Length / (double)audio.SampleRate:F2} s; whisper base.en hears \"{text.Trim()}\"");
        Assert.Contains("quick brown fox", text, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("lazy dog", text, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// The model's own voice through the chat service (#1058): MiniCPM-o (Q4_K_M) answers a chat request with <see cref="ChatRequest.Speech"/> (the TTS template,
    /// the answer's hidden states kept by the engine), the TTS model and token2wav speak it in streamed chunks, and whisper.cpp base.en hears most of the
    /// text answer's words. Spoken in the streaming mode (#1158: text chunks reach the TTS model while the answer is generated) and after the whole text; the
    /// report has each one's time to the first audio chunk, measured from the submit after a short warm-up answer.
    /// </summary>
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public async Task Chat_answer_is_spoken_in_the_models_own_voice(bool streaming, bool gpu)
    {
        TtsModels.Require(Model, Llm, Path.Combine(Token2Wav, "prompt_cache.gguf"), Whisper);
        var ct = TestContext.Current.CancellationToken;
        // Hosting finds both speech models beside the text GGUF (the Hub repo's layout).
        var paired = TtsModels.Services.GetRequiredService<ModelLoader>().Importers.FindPairedModels(Llm);
        Assert.Equal(Path.GetFullPath(Model), Path.GetFullPath(paired[Vision.AuxiliaryRoles.SpeechGenerator]));
        Assert.Equal(Path.GetFullPath(Token2Wav), Path.GetFullPath(paired[Vision.AuxiliaryRoles.SpeechDecoder]));
        var slot = TtsModels.Open(gpu);
        using var llmModel = TtsModels.Load(slot, Llm);
        using var llm = new LlmModel(llmModel, leaveOpen: true);
        // Text only and a small KV cache: on a 16 GB Mac the language and speech models together leave little room, and the speech models page (#1207).
        using var engine = llm.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 1, KvCacheTokens = 2048, RgbImage = false, AudioInput = false });
        using var speech = new MiniCpmoChatSpeech(_ => (TtsModels.Load(slot, Model), TtsModels.Load(slot, Token2Wav)), CancellationToken.None, streaming: streaming);
        var service = new ModelService(engine, new ModelServiceOptions { SpeechOutput = speech });
        Assert.Contains(MiniCpmoToken2Wav.DefaultVoice, await speech.GetVoicesAsync(cancellationToken: ct));
        // A short first answer compiles the speech models' graphs, so the measured one shows the steady time to the first audio. It is long enough for a full
        // token2wav chunk (25 tokens + lookahead) before the last one: a shorter one would leave that chunk's compilation to the measured answer.
        using (var warmup = await speech.BeginAnswerAsync(cancellationToken: ct))
        {
            var warm = new ChatRequest
            {
                Messages = [new ChatTurn("user", "Repeat exactly this sentence and nothing else: Good morning, how are you today?")],
                MaxTokens = 16, Sampling = SamplingOptions.Greedy, Speech = warmup,
            };
            await service.Submit(warm, ct).CompleteAsync(ct);
            await foreach (var _ in warmup.ReadAudioAsync(ct))
            {
            }
        }

        using var answer = await speech.BeginAnswerAsync(cancellationToken: ct);
        var request = new ChatRequest
        {
            Messages = [new ChatTurn("user", "Repeat exactly this text and nothing else: " + LongAnswer)],
            MaxTokens = 128, Sampling = SamplingOptions.Greedy, Speech = answer,
        };
        var samples = new List<float>();
        int chunks = 0;
        int rate = answer.SampleRate;
        TimeSpan firstAudio = default;
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var completion = service.Submit(request, ct).CompleteAsync(ct);
        var textDone = completion.ContinueWith(_ => clock.Elapsed, ct, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
        await foreach (var chunk in answer.ReadAudioAsync(ct))
        {
            if (chunks++ == 0)
            {
                firstAudio = clock.Elapsed;
            }

            rate = chunk.SampleRate;
            samples.AddRange(chunk.ToMono().Samples.Span);
        }

        var allAudio = clock.Elapsed;
        var result = await completion;
        var textTime = await textDone;
        string text = result.Choices[0].Text;

        var audio = new AudioBuffer(samples.ToArray(), rate);
        // The check's recognizer on the CPU: beside the language and speech models the GPU's budget has no room for it on a 16 GB Mac.
        using var whisper = TtsModels.LoadChecker(Whisper);
        using var recognizer = TtsModels.Recognizer(whisper);
        string heard = (await recognizer.TranscribeAsync(audio, null, ct)).Text;
        var said = Words(text);
        var heardWords = Words(heard).ToHashSet();
        int matched = said.Count(heardWords.Contains);
        ParityReport.Write($"MiniCPM-o own voice {(gpu ? "gpu" : "cpu")} ({(streaming ? "streaming" : "after the text")}): answer \"{text.Trim()}\" ({result.Choices[0].Usage.CompletionTokens} tokens, first after {result.Choices[0].Timings?.TimeToFirstToken.TotalSeconds ?? 0:F2} s) in {textTime.TotalSeconds:F2} s, first audio after"
            + $" {firstAudio.TotalSeconds:F2} s, all audio after {allAudio.TotalSeconds:F2} s ({chunks} chunks, {samples.Count / (double)rate:F2} s); whisper base.en hears \"{heard.Trim()}\""
            + $" ({matched} of {said.Length} words)");
        Assert.NotEmpty(said);
        Assert.True(chunks >= 1);
        Assert.True(matched >= 0.7 * said.Length, $"whisper heard {matched} of {said.Length} words");
    }

    /// <summary>
    /// A streaming spoken answer beside another user's text-only request on one engine (#1495): the other request never holds, so the engine keeps stepping
    /// while the voice works on its first audio; with <c>SHARPLIGHT_SPOKEN_FIRST_AUDIO_SHARE</c> (default 0.7) it yields the device for a share of each step.
    /// The report has the spoken answer's first audio and both texts' times, measured from the submit (both at once) after a short warm-up answer; whisper
    /// base.en must hear most of the spoken answer.
    /// </summary>
    [Theory]
    [InlineData(true)]
    public async Task Spoken_answer_beside_a_text_request(bool gpu)
    {
        TtsModels.Require(Model, Llm, Path.Combine(Token2Wav, "prompt_cache.gguf"), Whisper);
        var ct = TestContext.Current.CancellationToken;
        var slot = TtsModels.Open(gpu);
        using var llmModel = TtsModels.Load(slot, Llm);
        using var llm = new LlmModel(llmModel, leaveOpen: true);
        // Text only and a small KV cache (16 GB Mac, #1207); two slots for the two users.
        using var engine = llm.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 2, KvCacheTokens = 2048, RgbImage = false, AudioInput = false });
        using var speech = new MiniCpmoChatSpeech(_ => (TtsModels.Load(slot, Model), TtsModels.Load(slot, Token2Wav)), CancellationToken.None, streaming: true);
        var service = new ModelService(engine, new ModelServiceOptions { SpeechOutput = speech });
        using (var warmup = await speech.BeginAnswerAsync(cancellationToken: ct))
        {
            var warm = new ChatRequest
            {
                Messages = [new ChatTurn("user", "Repeat exactly this sentence and nothing else: Good morning, how are you today?")],
                MaxTokens = 16, Sampling = SamplingOptions.Greedy, Speech = warmup,
            };
            await service.Submit(warm, ct).CompleteAsync(ct);
            await foreach (var _ in warmup.ReadAudioAsync(ct))
            {
            }
        }

        using var answer = await speech.BeginAnswerAsync(cancellationToken: ct);
        var spoken = new ChatRequest
        {
            Messages = [new ChatTurn("user", "Repeat exactly this text and nothing else: " + LongAnswer)],
            MaxTokens = 128, Sampling = SamplingOptions.Greedy, Speech = answer,
        };
        var other = new ChatRequest
        {
            Messages = [new ChatTurn("user", "Write a short story about a lighthouse keeper and a storm.")],
            MaxTokens = 160, Sampling = SamplingOptions.Greedy,
        };
        var samples = new List<float>();
        int chunks = 0;
        int rate = answer.SampleRate;
        TimeSpan firstAudio = default;
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var otherCompletion = service.Submit(other, ct).CompleteAsync(ct);
        var otherDone = otherCompletion.ContinueWith(_ => clock.Elapsed, ct, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
        var completion = service.Submit(spoken, ct).CompleteAsync(ct);
        var textDone = completion.ContinueWith(_ => clock.Elapsed, ct, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
        await foreach (var chunk in answer.ReadAudioAsync(ct))
        {
            if (chunks++ == 0)
            {
                firstAudio = clock.Elapsed;
            }

            rate = chunk.SampleRate;
            samples.AddRange(chunk.ToMono().Samples.Span);
        }

        var allAudio = clock.Elapsed;
        var result = await completion;
        var otherResult = await otherCompletion;
        var textTime = await textDone;
        var otherTime = await otherDone;
        string text = result.Choices[0].Text;

        var audio = new AudioBuffer(samples.ToArray(), rate);
        using var whisper = TtsModels.LoadChecker(Whisper);
        using var recognizer = TtsModels.Recognizer(whisper);
        string heard = (await recognizer.TranscribeAsync(audio, null, ct)).Text;
        var said = Words(text);
        var heardWords = Words(heard).ToHashSet();
        int matched = said.Count(heardWords.Contains);
        ParityReport.Write($"MiniCPM-o own voice beside a text request {(gpu ? "gpu" : "cpu")} (share {Environment.GetEnvironmentVariable("SHARPLIGHT_SPOKEN_FIRST_AUDIO_SHARE") ?? "default"}):"
            + $" first audio after {firstAudio.TotalSeconds:F2} s, spoken text ({result.Choices[0].Usage.CompletionTokens} tokens) in {textTime.TotalSeconds:F2} s,"
            + $" other text ({otherResult.Choices[0].Usage.CompletionTokens} tokens) in {otherTime.TotalSeconds:F2} s, all audio after {allAudio.TotalSeconds:F2} s"
            + $" ({chunks} chunks, {samples.Count / (double)rate:F2} s); whisper base.en hears {matched} of {said.Length} words");
        Assert.NotEmpty(said);
        Assert.True(chunks >= 1);
        Assert.True(matched >= 0.7 * said.Length, $"whisper heard {matched} of {said.Length} words");
    }

    /// <summary>
    /// Where the time to the first audio goes (#1207), without the language model's own generation: the LLM's hidden states for <see cref="LongAnswer"/>
    /// (teacher-forced, as in <see cref="Speaks_a_sentence_end_to_end"/>), then, after a warm-up pass of each part, the streaming TTS's first text chunk
    /// (<see cref="MiniCpmoTts.StreamingTextChunk"/> tokens: condition rows + prefill + the first token, then one step per token) up to the tokens token2wav's
    /// first chunk needs (<see cref="MiniCpmoToken2Wav.ChunkTokens"/> + lookahead, the silence prefix included), and token2wav's first chunk split into the flow
    /// (encoder + <see cref="MiniCpmoToken2Wav.FlowSteps"/> steps, each a conditional and an unconditional estimator pass) and HiFT. The flow and the vocoder are
    /// also timed for smaller first chunks (the reference's s3 stream options allow other chunk sizes), the audio each one covers in the report.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void First_audio_chunk_breakdown(bool gpu)
    {
        TtsModels.Require(Model, Llm, Path.Combine(Token2Wav, "prompt_cache.gguf"));
        var ct = TestContext.Current.CancellationToken;
        var slot = TtsModels.Open(gpu);
        var (spoken, hidden) = AnswerRows(slot, LongAnswer);

        using var model = TtsModels.Load(slot, Model);
        using var tts = Generator(model);
        using var t2wModel = TtsModels.Load(slot, Token2Wav);
        using var t2w = Assert.IsType<MiniCpmoToken2Wav>(TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(t2wModel));
        int chunkWidth = tts.LlmHiddenSize;
        int textChunk = MiniCpmoTts.StreamingTextChunk;
        int silence = tts.WithSilence([]).Length;
        int needed = MiniCpmoToken2Wav.ChunkTokens + t2w.LookaheadTokens - silence;
        var sampling = tts.DefaultSampling with { Seed = 1207 };

        // The streaming TTS's first text chunk: the time of each produced token from the start (the first one includes the condition rows and the prefill).
        (int[] Tokens, double[] Times) FirstChunk()
        {
            var chunk = (spoken[..textChunk], hidden[..(textChunk * chunkWidth)], false);
            var times = new List<double>();
            var clock = System.Diagnostics.Stopwatch.StartNew();
            var tokens = tts.StreamSpeechTokens([chunk], sampling, cancellationToken: ct, produced: _ => times.Add(clock.Elapsed.TotalMilliseconds));
            return (tokens, [.. times]);
        }

        FirstChunk();   // compiles the TTS graphs
        var (speech, at) = FirstChunk();
        Assert.True(speech.Length >= needed, $"the first text chunk gave {speech.Length} speech tokens, token2wav's first chunk needs {needed}");
        double prefill = at[0];
        double perStep = (at[needed - 1] - at[0]) / (needed - 1);
        double ttsFirst = at[needed - 1];
        int[] codes = tts.WithSilence(speech);

        // token2wav's first chunk of a fresh stream: flow (encoder + estimator steps) and HiFT, timed separately; the first call per size compiles.
        (double Flow, double Vocoder, int Samples) DecodeFirst(int fresh)
        {
            var chunk = codes[..(fresh + t2w.LookaheadTokens)];
            var stream = t2w.OpenStream();
            var clock = System.Diagnostics.Stopwatch.StartNew();
            var mel = t2w.MelChunk(stream, chunk, false, cancellationToken: ct);
            double flow = clock.Elapsed.TotalMilliseconds;
            var audio = t2w.VocodeChunk(stream, mel, false, cancellationToken: ct);
            return (flow, clock.Elapsed.TotalMilliseconds - flow, audio.Length);
        }

        var lines = new List<string>();
        foreach (int fresh in (int[])[MiniCpmoToken2Wav.ChunkTokens, 15, 10])
        {
            DecodeFirst(fresh);
            var (flow, vocoder, samples) = DecodeFirst(fresh);
            int ttsTokens = fresh + t2w.LookaheadTokens - silence;
            double tts1 = ttsTokens <= 0 ? 0 : at[ttsTokens - 1];
            lines.Add($"first chunk {fresh}+{t2w.LookaheadTokens} tokens ({ttsTokens} from the TTS): TTS {tts1:F0} ms + flow {flow:F0} ms + HiFT {vocoder:F0} ms"
                + $" = {tts1 + flow + vocoder:F0} ms for {samples / (double)t2w.SampleRate:F2} s of audio");
        }

        // A whole answer's stream (chunks of ChunkTokens + lookahead, the cache growing), then the next answer's first chunk: what a spoken chat answer sees.
        (double Flow, double Vocoder) Timed(MiniCpmoToken2WavStream stream, int[] chunk, bool last)
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            var mel = t2w.MelChunk(stream, chunk, last, cancellationToken: ct);
            double flow = clock.Elapsed.TotalMilliseconds;
            t2w.VocodeChunk(stream, mel, last, cancellationToken: ct);
            return (flow, clock.Elapsed.TotalMilliseconds - flow);
        }

        int[] answer = [.. codes, .. speech, .. speech, .. speech];
        var whole = t2w.OpenStream();
        var steady = new List<string>();
        int at0 = 0;
        for (; at0 + MiniCpmoToken2Wav.ChunkTokens + t2w.LookaheadTokens <= answer.Length; at0 += MiniCpmoToken2Wav.ChunkTokens)
        {
            var (flow, vocoder) = Timed(whole, answer[at0..(at0 + MiniCpmoToken2Wav.ChunkTokens + t2w.LookaheadTokens)], false);
            steady.Add($"{flow:F0}+{vocoder:F0}");
        }

        var (lastFlow, lastVocoder) = Timed(whole, answer[at0..], true);
        steady.Add($"last {lastFlow:F0}+{lastVocoder:F0}");
        var (nextFlow, nextVocoder) = Timed(t2w.OpenStream(), codes[..(MiniCpmoToken2Wav.ChunkTokens + t2w.LookaheadTokens)], false);
        lines.Add($"a {answer.Length}-token stream, flow+HiFT ms per chunk: {string.Join(", ", steady)}; then a new stream's first chunk {nextFlow:F0}+{nextVocoder:F0}");

        ParityReport.Write($"MiniCPM-o first audio chunk {(gpu ? "gpu" : "cpu")}: TTS first text chunk ({textChunk} tokens) prefill + first token {prefill:F0} ms,"
            + $" {perStep:F1} ms per step, {needed} tokens after {ttsFirst:F0} ms ({speech.Length} tokens in the chunk); token2wav {t2w.FlowSteps} flow steps; "
            + string.Join("; ", lines));
    }

    /// <summary>
    /// The streaming TTS's speech length over many seeds (#1577): the LLM's hidden states for <see cref="LongAnswer"/> (teacher-forced), streamed in
    /// <see cref="MiniCpmoTts.StreamingTextChunk"/>-token chunks with the release's sampling, one seed per run (<c>SHARPLIGHT_MINICPMO_TTS_SEEDS</c>, default 4).
    /// Reports the speech tokens per chunk.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Streaming_speech_length_over_seeds(bool gpu)
    {
        TtsModels.Require(Model, Llm);
        var ct = TestContext.Current.CancellationToken;
        var slot = TtsModels.Open(gpu);
        var (spoken, hidden) = AnswerRows(slot, LongAnswer);
        using var model = TtsModels.Load(slot, Model);
        using var tts = Generator(model);
        int width = tts.LlmHiddenSize;
        int textChunk = MiniCpmoTts.StreamingTextChunk;
        int seeds = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_TTS_SEEDS"), out int n) ? n : 4;
        var lines = new List<string>();
        for (int seed = 0; seed < seeds; seed++)
        {
            var perChunk = new List<int>();
            int produced = 0;
            int before = 0;
            IEnumerable<(int[] Tokens, float[] Hidden, bool Last)> Chunks()
            {
                for (int begin = 0; begin < spoken.Length; begin += textChunk)
                {
                    int end = Math.Min(begin + textChunk, spoken.Length);
                    if (begin > 0)
                    {
                        perChunk.Add(produced - before);
                        before = produced;
                    }

                    yield return (spoken[begin..end], hidden[(begin * width)..(end * width)], end == spoken.Length);
                }
            }

            var tokens = tts.StreamSpeechTokens(Chunks(), tts.DefaultSampling with { Seed = seed }, cancellationToken: ct, produced: _ => produced++);
            perChunk.Add(produced - before);
            lines.Add($"seed {seed}: {tokens.Length} tokens [{string.Join(' ', perChunk)}]");
            TestContext.Current.SendDiagnosticMessage(lines[^1]);
        }

        ParityReport.Write($"MiniCPM-o streaming speech length {(gpu ? "gpu" : "cpu")} ({spoken.Length} text tokens): " + string.Join("; ", lines));
    }

    /// <summary>The LLM's final hidden states at a teacher-forced spoken answer's tokens (after <c>&lt;|tts_bos|&gt;</c>).</summary>
    private static (int[] Tokens, float[] Hidden) AnswerRows(DeviceSlot slot, string answer)
    {
        using var llmModel = TtsModels.Load(slot, Llm);
        using var llm = new LlmModel(llmModel, leaveOpen: true);
        string prefix = "<|im_start|>user\nSay this text.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>";
        int[] head = llm.Tokenizer.Encode(prefix, addSpecial: false, parseSpecial: true);
        int[] spoken = llm.Tokenizer.Encode(answer, addSpecial: false, parseSpecial: false);
        using var session = llm.CreateSession();
        session.CaptureHidden = true;
        int[] prompt = [.. head, .. spoken];
        Assert.True(prompt.Length <= session.MaxBatchTokens, "the prompt must run in one pass");
        session.Process(prompt);
        int width = session.LastHidden.Length / prompt.Length;
        return (spoken, session.LastHidden.Slice(head.Length * width, spoken.Length * width).ToArray());
    }

    /// <summary>A spoken answer of about 70 LLM tokens, long enough for the streaming mode's head start to show (#1207).</summary>
    private const string LongAnswer = "The quick brown fox jumps over the lazy dog, then it runs back into the quiet green forest to sleep. "
        + "In the morning the sun rises over the hills, the birds begin to sing, and the fox wakes up hungry. It walks down to the river, "
        + "drinks the cold clear water, and watches the fish swim slowly past the old wooden bridge.";

    private static string[] Words(string text)
        => [.. text.ToLowerInvariant().Split((char[])[' ', '\n', '\t', '.', ',', '!', '?', ';', ':', '"'], StringSplitOptions.RemoveEmptyEntries)];

    private static double RelativeError(float[] reference, float[] actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        double error = 0;
        double energy = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            double d = actual[i] - reference[i];
            error += d * d;
            energy += (double)reference[i] * reference[i];
        }

        return Math.Sqrt(error / energy);
    }
}
