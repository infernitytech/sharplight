using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Qwen2.5-Omni speaking its answers (#1029): the thinker as a chat model with its own voice (<see cref="Qwen25OmniChatSpeech"/>: the engine hands over the hidden
/// states of the whole turn, the talker's codes stream into token2wav) and as a spoken conversation (<see cref="Qwen25OmniConversation"/>). The talker's input built
/// from the chat path is compared with what transformers' <c>generate</c> hands the talker (<c>talker-reference/</c> of <see cref="Qwen25OmniTalkerTests"/>); the
/// streamed token2wav mel with the single-pass mel; on Qwen2.5-Omni-3B (<c>SHARPLIGHT_QWEN25_OMNI_DIR</c> or <c>~/models/hf/Qwen2.5-Omni-3B</c>) whisper.cpp
/// base.en hears the spoken answers.
/// </summary>
public class Qwen25OmniSpeechConversationTests
{
    private static readonly string s_home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string s_hf = Path.Combine(s_home, "models", "hf");

    public static TheoryData<string, string> Cases => new() { { "tiny", "text" }, { "tiny", "jfk" }, { "3b", "text" }, { "3b", "jfk" } };

    private static string Whisper => Path.Combine(s_home, "models", "whisper.cpp", "ggml-base.en.bin");

    private static string Jfk => Path.Combine(s_home, "models", "audio", "jfk.wav");

    private static string Folder(string model) => model == "tiny" ? Path.Combine(s_hf, "tiny-random-qwen2_5-omni-speech")
        : Environment.GetEnvironmentVariable("SHARPLIGHT_QWEN25_OMNI_DIR") is { Length: > 0 } dir ? dir : Path.Combine(s_hf, "Qwen2.5-Omni-3B");

    private static string Reference(string model, string name) => Path.Combine(Folder(model), "talker-reference", name);

    private static float[] Floats(string path) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(path)).ToArray();

    private static int[] Ints(JsonElement e) => [.. e.EnumerateArray().Select(v => v.GetInt32())];

    private static TaskModel LoadThinker(DeviceSlot slot, string model)
        => TaskModel.Load(TtsModels.Services.GetRequiredService<ModelLoader>(), new TaskLoadOptions { ModelPath = Folder(model), Devices = [slot], ContextLength = 2048 });

    /// <summary>The importer pairs the release folder's talker and token2wav with the thinker, and marks the thinker as one that speaks.</summary>
    [Theory]
    [InlineData("tiny")]
    [InlineData("3b")]
    public void Release_folder_pairs_the_talker_and_token2wav(string model)
    {
        TtsModels.Require(Path.Combine(Folder(model), "config.json"), Path.Combine(Folder(model), "spk_dict.pt"));
        var paired = TtsModels.Services.GetRequiredService<ModelLoader>().Importers.FindPairedModels(Folder(model));
        Assert.Equal(Path.Combine(Path.GetFullPath(Folder(model)), "talker"), paired[Vision.AuxiliaryRoles.SpeechGenerator]);
        Assert.Equal(Path.Combine(Path.GetFullPath(Folder(model)), "spk_dict.pt"), paired[Vision.AuxiliaryRoles.SpeechDecoder]);
    }

    /// <summary>
    /// The talker's input from the chat path: the thinker answers the reference's question (greedy, as many tokens as the reference) through
    /// <see cref="ModelService"/> with a spoken answer attached, the engine hands over the hidden states of the prompt and the fed answer tokens, and
    /// <see cref="Qwen25OmniChatSpeech.TalkerInput"/> lays them out with the input embeddings and positions. The prompt (with the speech system prompt), the
    /// answer, the rows and the M-RoPE positions are those transformers' generate gives the talker.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task Talker_input_from_the_chat_path_matches_the_reference(string model, string name)
    {
        TtsModels.Require(Path.Combine(Folder(model), "config.json"), Reference(model, name + ".json"), Jfk);
        var ct = TestContext.Current.CancellationToken;
        var meta = JsonDocument.Parse(File.ReadAllText(Reference(model, name + ".json"))).RootElement.Clone();
        var generated = Ints(meta.GetProperty("generated_ids"));
        var slot = TtsModels.Open(false);
        using var thinker = LoadThinker(slot, model);
        Assert.True(Qwen25OmniChatSpeech.Speaks(thinker.Definition));
        using var llm = new LlmModel(thinker, leaveOpen: true);
        using var engine = llm.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 1 });
        var service = new ModelService(engine);
        var captured = new TaskCompletionSource<ChatAnswerRows>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var answer = new ChatSpokenAnswer("Chelsie", 24000, new Dictionary<string, object?>(), [], (rows, _) =>
        {
            captured.TrySetResult(rows);
            return AsyncEnumerable.Empty<AudioBuffer>();
        }, includesPrompt: true, systemPrompt: Qwen25OmniChatSpeech.SystemPrompt);
        var parts = new List<ChatPart> { ChatPart.FromText(meta.GetProperty("question").GetString()!) };
        if (meta.GetProperty("wav").ValueKind == JsonValueKind.String)
        {
            parts.Add(ChatPart.FromAudio(new AudioData(File.ReadAllBytes(Jfk), "wav")));
        }

        var request = new ChatRequest
        {
            Messages = [new ChatTurn("user", Parts: parts)], MaxTokens = generated.Length, Sampling = SamplingOptions.Greedy, Speech = answer,
        };
        Assert.Equal(meta.GetProperty("prompt_text").GetString(), service.BuildPrompt(request).Text);
        var result = await service.Submit(request, ct).CompleteAsync(ct);
        var rows = await captured.Task.WaitAsync(TimeSpan.FromMinutes(5), ct);
        var promptIds = Ints(meta.GetProperty("prompt_ids"));
        Assert.Equal(promptIds.Length, rows.PromptRows);
        Assert.Equal(promptIds, rows.Tokens[..rows.PromptRows]);
        var fed = rows.Tokens[rows.PromptRows..];
        int same = 0;
        while (same < fed.Length && same < generated.Length && fed[same] == generated[same])
        {
            same++;
        }

        using var talkerModel = TtsModels.Load(slot, Path.Combine(Folder(model), "talker"));
        using var talker = Assert.IsType<Qwen25OmniTalker>(TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<Qwen25OmniTalker>(talkerModel));
        using var speech = new Qwen25OmniChatSpeech(thinker.Definition, _ => throw new InvalidOperationException("not loaded"), CancellationToken.None);
        var (input, positions, axes) = speech.TalkerInput(talker, rows, "Chelsie");
        var prompt = Floats(Reference(model, name + ".prompt.f32"));
        var reply = Floats(Reference(model, name + ".reply.f32"));
        double promptError = RelativeError(prompt, input.Prompt);
        double replyError = input.Reply.Length == reply.Length ? RelativeError(reply, input.Reply) : double.NaN;
        var expected = meta.GetProperty("positions").EnumerateArray().Select(Ints).ToArray();
        int positionErrors = 0;
        for (int r = 0; r < expected[0].Length; r++)
        {
            for (int a = 0; a < 3; a++)
            {
                positionErrors += positions[(r * axes) + (axes == 1 ? 0 : a)] != expected[a][r] ? 1 : 0;
            }
        }

        ParityReport.Write($"Qwen2.5-Omni chat speech {model} {name} cpu: answer \"{result.Choices[0].Text.Trim()}\", fed {fed.Length} tokens ({same} as the reference's "
            + $"{generated.Length - 1}), talker prompt rows error {promptError:E2}, reply rows error {replyError:E2}, {positionErrors} position mismatches ({axes} axes)");
        Assert.Equal(generated.Length - 1, fed.Length);
        Assert.Equal(0, positionErrors);
        Assert.Equal(prompt.Length, input.Prompt.Length);
        double tolerance = model == "tiny" ? 1e-3 : 1e-2;   // f32 sums in another order; the 3B reference runs bf16 weights with per-call upcasts
        Assert.True(promptError < tolerance, $"prompt rows error {promptError:E2}");
        if (same == generated.Length - 1)
        {
            Assert.Equal(reply.Length, input.Reply.Length);
            Assert.True(replyError < tolerance, $"reply rows error {replyError:E2}");
        }
        else
        {
            Assert.True(model != "tiny", $"the tiny thinker's greedy answer differs at token {same}");
        }
    }

    /// <summary>
    /// The streamed token2wav (<see cref="Qwen25OmniToken2WavStream"/>) gives a single pass's mel for codes that fit one window, and a close one (window edges)
    /// over several windows, with the same frame count; the streamed audio has the single pass's length.
    /// </summary>
    [Theory]
    [InlineData("tiny", 40)]
    [InlineData("tiny", 150)]
    [InlineData("3b", 250)]
    public async Task Streamed_mel_matches_the_single_pass(string size, int count)
    {
        string speakers = Path.Combine(Folder(size), "spk_dict.pt");
        TtsModels.Require(speakers);
        var ct = TestContext.Current.CancellationToken;
        using var model = TtsModels.Load(TtsModels.Open(false), speakers);
        using var codec = Assert.IsType<Qwen25OmniToken2Wav>(TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(model));
        var random = new Random(1029);
        var codes = Enumerable.Range(0, count).Select(_ => random.Next(0, codec.CodebookSize - 1)).ToArray();
        var single = codec.Mel(codes, cancellationToken: ct);
        var streamed = codec.StreamedMel(codes, cancellationToken: ct);
        Assert.Equal(single.Length, streamed.Length);
        double error = RelativeError(single, streamed);
        int chunks = 0;
        long samples = 0;
        await foreach (var chunk in codec.DecodeStreamingAsync(Codes(codes), cancellationToken: ct))
        {
            chunks++;
            samples += chunk.Samples.Length;
        }

        ParityReport.Write($"Qwen2.5-Omni token2wav {size} streamed vs single pass, {count} codes: mel error {error:E2}, {chunks} audio chunks");
        Assert.Equal(count * codec.SamplesPerFrame, samples);
        if (count * codec.FramesPerCode <= (Qwen25OmniToken2WavStream.ChunkBlocks + Qwen25OmniToken2WavStream.AheadBlocks) * codec.BlockSize)
        {
            Assert.Equal(single, streamed);
        }
        else
        {
            Assert.True(chunks > 1);
            Assert.True(error < 1e-2, $"streamed mel error {error:E2}");
        }
    }

    /// <summary>
    /// Qwen2.5-Omni-3B answers a chat question in its own voice through the hosting pieces (the paired talker and token2wav found by the importer and loaded on the
    /// first answer); the answer streams in several chunks and whisper.cpp base.en hears most of its words. The mel of the same codes in one pass is compared with
    /// the streamed one.
    /// </summary>
    [Fact]
    public async Task Chat_answer_is_spoken_in_the_models_own_voice()
    {
        TtsModels.Require(Path.Combine(Folder("3b"), "spk_dict.pt"), Whisper);
        var ct = TestContext.Current.CancellationToken;
        var slot = TtsModels.Open(false);
        var loader = TtsModels.Services.GetRequiredService<ModelLoader>();
        var paired = loader.Importers.FindPairedModels(Folder("3b"));
        using var thinker = LoadThinker(slot, "3b");
        using var llm = new LlmModel(thinker, leaveOpen: true);
        using var engine = llm.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 1 });
        using var speech = new Qwen25OmniChatSpeech(thinker.Definition, token => (TtsModels.Load(slot, paired[Vision.AuxiliaryRoles.SpeechGenerator]),
            TtsModels.Load(slot, paired[Vision.AuxiliaryRoles.SpeechDecoder])), CancellationToken.None)
        {
            TalkerSampling = new SamplingOptions { Temperature = 0.9f, TopK = 40, TopP = 0.8f, MinP = 0f, RepetitionPenalty = 1.05f, Seed = 7 },
        };
        var service = new ModelService(engine, new ModelServiceOptions { SpeechOutput = speech });
        Assert.Equal(["Chelsie", "Ethan"], await speech.GetVoicesAsync(cancellationToken: ct));
        using var answer = await speech.BeginAnswerAsync("ethan", cancellationToken: ct);
        Assert.Equal("Ethan", answer.Voice);
        var request = new ChatRequest
        {
            Messages = [new ChatTurn("user", "What is the capital of France? Answer in one short sentence.")],
            MaxTokens = 64, Sampling = SamplingOptions.Greedy, Speech = answer,
        };
        var result = await service.Submit(request, ct).CompleteAsync(ct);
        string text = result.Choices[0].Text;
        var (audio, chunks) = await Gather(answer.ReadAudioAsync(ct));
        string heard = await Hear(slot, audio, ct);
        var (said, matched) = Match(text, heard);
        ParityReport.Write($"Qwen2.5-Omni-3B own voice (Ethan) cpu: answer \"{text.Trim()}\", {chunks} chunks, {audio.Duration.TotalSeconds:F2} s; "
            + $"whisper base.en hears \"{heard.Trim()}\" ({matched} of {said} words)");
        Assert.Contains("Paris", text, StringComparison.Ordinal);
        Assert.True(chunks > 1, $"{chunks} chunks");
        Assert.Contains("paris", heard, StringComparison.OrdinalIgnoreCase);
        Assert.True(matched >= 0.7 * said, $"whisper heard {matched} of {said} words");
    }

    /// <summary>
    /// Qwen2.5-Omni-3B as a spoken conversation (<see cref="ISpeechConversation"/> of the chat model, from the task client provider): jfk.wav in, the spoken reply
    /// out (after the input's silence in <see cref="ISpeechConversation.RespondAsync"/>); whisper.cpp base.en hears most of the reply's words.
    /// </summary>
    [Fact]
    public async Task Conversation_answers_a_recording_with_speech()
    {
        TtsModels.Require(Path.Combine(Folder("3b"), "spk_dict.pt"), Whisper, Jfk);
        var ct = TestContext.Current.CancellationToken;
        var slot = TtsModels.Open(false);
        using var thinker = LoadThinker(slot, "3b");
        var provider = TtsModels.Services.GetRequiredService<TaskClientProvider>();
        Assert.True(provider.CanCreate<ISpeechConversation>(thinker));
        using var conversation = provider.Create<ISpeechConversation>(thinker);
        var input = WavAudio(Jfk);
        var options = new SpeechConversationOptions { AudioSampling = new SamplingOptions { Seed = 11 } };
        var result = await conversation.RespondAsync(input, options, ct);
        int lead = (int)Math.Round(input.Duration.TotalSeconds * conversation.SampleRate);
        Assert.True(result.Audio.Samples.Span[..lead].ToArray().All(s => s == 0));
        var reply = new AudioBuffer(result.Audio.Samples[lead..], result.Audio.SampleRate);
        string heard = await Hear(slot, reply, ct);
        var (said, matched) = Match(result.Text, heard);
        ParityReport.Write($"Qwen2.5-Omni-3B conversation cpu: jfk.wav ({input.Duration.TotalSeconds:F1} s) → \"{result.Text}\", {reply.Duration.TotalSeconds:F2} s of speech; "
            + $"whisper base.en hears \"{heard.Trim()}\" ({matched} of {said} words)");
        Assert.NotEmpty(result.Text);
        Assert.All(result.Words, w => Assert.Equal(input.Duration, w.Time));
        Assert.True(matched >= 0.7 * said, $"whisper heard {matched} of {said} words");
    }

    private static AudioBuffer WavAudio(string path)
    {
        var bytes = File.ReadAllBytes(path);
        int rate = BitConverter.ToInt32(bytes, 24);
        int channels = BitConverter.ToInt16(bytes, 22);
        int data = 12;
        while (data + 8 <= bytes.Length && System.Text.Encoding.ASCII.GetString(bytes, data, 4) != "data")
        {
            data += 8 + BitConverter.ToInt32(bytes, data + 4);
        }

        var pcm = MemoryMarshal.Cast<byte, short>(bytes.AsSpan(data + 8, BitConverter.ToInt32(bytes, data + 4)));
        var samples = new float[pcm.Length];
        for (int i = 0; i < pcm.Length; i++)
        {
            samples[i] = pcm[i] / 32768f;
        }

        return new AudioBuffer(samples, rate, channels).ToMono();
    }

    private static async Task<(AudioBuffer Audio, int Chunks)> Gather(IAsyncEnumerable<AudioBuffer> chunks)
    {
        var samples = new List<float>();
        int count = 0;
        int rate = 24000;
        await foreach (var chunk in chunks)
        {
            count++;
            rate = chunk.SampleRate;
            samples.AddRange(chunk.ToMono().Samples.Span);
        }

        return (new AudioBuffer(samples.ToArray(), rate), count);
    }

    private static async Task<string> Hear(DeviceSlot slot, AudioBuffer audio, CancellationToken ct)
    {
        using var whisper = TtsModels.Load(slot, Whisper);
        using var recognizer = TtsModels.Recognizer(whisper);
        return (await recognizer.TranscribeAsync(audio, null, ct)).Text;
    }

    private static (int Said, int Matched) Match(string text, string heard)
    {
        var said = Words(text);
        var heardWords = Words(heard).ToHashSet();
        return (said.Length, said.Count(heardWords.Contains));
    }

    private static string[] Words(string text)
        => [.. text.ToLowerInvariant().Split((char[])[' ', '\n', '\t', '.', ',', '!', '?', ';', ':', '"'], StringSplitOptions.RemoveEmptyEntries)];

    private static async IAsyncEnumerable<int> Codes(int[] codes)
    {
        foreach (int code in codes)
        {
            await Task.Yield();
            yield return code;
        }
    }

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
