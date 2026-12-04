using System.Runtime.InteropServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Import.Gguf;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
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
                Assert.Equal(stored, imported.ReadAll());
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
    [InlineData(true)]
    [InlineData(false)]
    public async Task Chat_answer_is_spoken_in_the_models_own_voice(bool streaming)
    {
        TtsModels.Require(Model, Llm, Path.Combine(Token2Wav, "prompt_cache.gguf"), Whisper);
        var ct = TestContext.Current.CancellationToken;
        // Hosting finds both speech models beside the text GGUF (the Hub repo's layout).
        var paired = TtsModels.Services.GetRequiredService<ModelLoader>().Importers.FindPairedModels(Llm);
        Assert.Equal(Path.GetFullPath(Model), Path.GetFullPath(paired[Vision.AuxiliaryRoles.SpeechGenerator]));
        Assert.Equal(Path.GetFullPath(Token2Wav), Path.GetFullPath(paired[Vision.AuxiliaryRoles.SpeechDecoder]));
        var slot = TtsModels.Open(false);
        using var llmModel = TtsModels.Load(slot, Llm);
        using var llm = new LlmModel(llmModel, leaveOpen: true);
        using var engine = llm.CreateEngine(new ChatModelOptions { Slots = 1 });
        using var speech = new MiniCpmoChatSpeech(_ => (TtsModels.Load(slot, Model), TtsModels.Load(slot, Token2Wav)), CancellationToken.None, streaming: streaming);
        var service = new ModelService(engine, new ModelServiceOptions { SpeechOutput = speech });
        Assert.Contains(MiniCpmoToken2Wav.DefaultVoice, await speech.GetVoicesAsync(cancellationToken: ct));
        // A short first answer compiles the speech models' graphs, so the measured one shows the steady time to the first audio.
        using (var warmup = await speech.BeginAnswerAsync(cancellationToken: ct))
        {
            var warm = new ChatRequest { Messages = [new ChatTurn("user", "Say yes.")], MaxTokens = 4, Sampling = SamplingOptions.Greedy, Speech = warmup };
            await service.Submit(warm, ct).CompleteAsync(ct);
            await foreach (var _ in warmup.ReadAudioAsync(ct))
            {
            }
        }

        using var answer = await speech.BeginAnswerAsync(cancellationToken: ct);
        var request = new ChatRequest
        {
            Messages = [new ChatTurn("user", "Repeat exactly this sentence and nothing else: The quick brown fox jumps over the lazy dog, then it runs back into the quiet green forest to sleep.")],
            MaxTokens = 64, Sampling = SamplingOptions.Greedy, Speech = answer,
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
        using var whisper = TtsModels.Load(slot, Whisper);
        using var recognizer = TtsModels.Recognizer(whisper);
        string heard = (await recognizer.TranscribeAsync(audio, null, ct)).Text;
        var said = Words(text);
        var heardWords = Words(heard).ToHashSet();
        int matched = said.Count(heardWords.Contains);
        ParityReport.Write($"MiniCPM-o own voice cpu ({(streaming ? "streaming" : "after the text")}): answer \"{text.Trim()}\" in {textTime.TotalSeconds:F2} s, first audio after"
            + $" {firstAudio.TotalSeconds:F2} s, all audio after {allAudio.TotalSeconds:F2} s ({chunks} chunks, {samples.Count / (double)rate:F2} s); whisper base.en hears \"{heard.Trim()}\""
            + $" ({matched} of {said.Length} words)");
        Assert.NotEmpty(said);
        Assert.True(chunks >= 1);
        Assert.True(matched >= 0.7 * said.Length, $"whisper heard {matched} of {said.Length} words");
    }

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
