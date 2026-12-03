using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// MiniCPM-o 4.5's token2wav voices as voice profiles (#1163): a voice in <c>prompt_cache.gguf</c>'s tensor names and layout, saved in a
/// <see cref="VoiceLibrary"/> and added back without the prompt pass (the estimator cache streamed from the library's file) or from the profile in memory,
/// decodes exactly as the voice it came from. CPU, the token2wav GGUF set only (no ONNX encoders, no references).
/// </summary>
public sealed class MiniCpmoToken2WavSavedVoiceTests : IDisposable
{
    private static readonly string s_root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "MiniCPM-o-4_5");
    private readonly string _folder = Directory.CreateTempSubdirectory("t2w-voices-").FullName;

    private static string Model => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_T2W") is { Length: > 0 } path ? path : Path.Combine(s_root, "token2wav-gguf");

    private static string Tts => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_TTS") is { Length: > 0 } path ? path : Path.Combine(s_root, "tts", "MiniCPM-o-4_5-tts-F16.gguf");

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private static MiniCpmoToken2Wav Codec(TaskModel model)
        => Assert.IsType<MiniCpmoToken2Wav>(TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(model));

    private static float[] Noise(int count, int seed)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ => (float)((random.NextDouble() * 2) - 1))];
    }

    private static int[] Tokens(int count, int seed)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ => random.Next(6561))];
    }

    [Fact]
    public void Built_in_voice_round_trips_through_a_profile_and_the_library()
    {
        TtsModels.Require(Path.Combine(Model, "prompt_cache.gguf"));
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var codec = Codec(model);
        var profile = codec.ProfileOf(MiniCpmoToken2Wav.DefaultVoice);
        Assert.Equal(MiniCpmoToken2Wav.VoiceFamily, profile.Architecture);
        var frames = profile.Tensors["conformer_att_cache"].Shape[2];
        Assert.Equal([192], profile.Tensors["spk_cb"].Shape);
        Assert.Equal([6, 512], profile.Tensors["conformer_cnn_cache"].Shape);
        Assert.Equal([10, 8, frames, 128], profile.Tensors["conformer_att_cache"].Shape);
        Assert.Equal([2, codec.FlowSteps * 16, 2, 1024], profile.Tensors["estimator_cnn_cache"].Shape);
        Assert.Equal([2, codec.FlowSteps * 16 * 8, frames, 128], profile.Tensors["estimator_att_cache"].Shape);

        // The profile's caches are prompt_cache.gguf's bytes.
        var component = model.Description.Component(MiniCpmoToken2WavAdapter.VocoderRole);
        foreach (var (tensor, part) in MiniCpmoToken2WavVoice.ProfileTensors)
        {
            var source = model.Definition.Attachments[component.Attachments[$"voices/default/{part}"]];
            var stored = new byte[source.ByteLength];
            source.Read(0, stored);
            Assert.True(stored.AsSpan().SequenceEqual(profile.Tensors[tensor].Data.Span), tensor);
        }

        var library = new VoiceLibrary(_folder);
        library.Save(profile.Renamed("saved"));
        codec.AddVoice(library, "saved");
        codec.AddVoice(profile.Renamed("profile"));
        Assert.Contains("saved", codec.Voices);
        Assert.Contains("profile", codec.Voices);
        Assert.Throws<ArgumentException>(() => codec.AddVoice(profile));

        var tokens = Tokens(40, 7);
        var noise = Noise(2 * tokens.Length * 80, 8);
        var expected = codec.MelChunk(codec.OpenStream(MiniCpmoToken2Wav.DefaultVoice), tokens, true, noise, TestContext.Current.CancellationToken);
        Assert.Equal(expected, codec.MelChunk(codec.OpenStream("saved"), tokens, true, noise, TestContext.Current.CancellationToken));
        Assert.Equal(expected, codec.MelChunk(codec.OpenStream("profile"), tokens, true, noise, TestContext.Current.CancellationToken));

        Assert.True(codec.RemoveVoice("saved"));
        Assert.False(codec.RemoveVoice(MiniCpmoToken2Wav.DefaultVoice));
        Assert.DoesNotContain("saved", codec.Voices);
    }

    [Fact]
    public async Task Decodes_in_a_saved_voice_through_the_public_voiced_codec()
    {
        // #1205: Studio's Audio page decodes token2wav in a chosen voice through IVoicedAudioCodec (the codec is internal); a saved voice joins from the library.
        TtsModels.Require(Path.Combine(Model, "prompt_cache.gguf"));
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var client = TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(model);
        var voiced = Assert.IsAssignableFrom<IVoicedAudioCodec>(client.GetService(typeof(IVoicedAudioCodec)));
        var codec = (MiniCpmoToken2Wav)voiced;
        codec.NoiseSource = (count, stream) => Noise(count, 11 + stream);
        Assert.Equal(MiniCpmoToken2Wav.DefaultVoice, voiced.DefaultVoice);
        Assert.Equal(MiniCpmoToken2Wav.VoiceFamily, voiced.VoiceArchitecture);
        Assert.Contains(MiniCpmoToken2Wav.DefaultVoice, voiced.BuiltInVoices);

        var library = new VoiceLibrary(_folder);
        library.Save(codec.ProfileOf(MiniCpmoToken2Wav.DefaultVoice).Renamed("saved"));
        voiced.AddVoice(library, "saved");
        Assert.Contains("saved", voiced.Voices);

        var tokens = Tokens(30, 5);
        var codes = new CodecCodes(1, tokens.Length, tokens);
        var expected = await client.DecodeAsync(codes, TestContext.Current.CancellationToken);
        var saved = await voiced.DecodeAsync(codes, "saved", TestContext.Current.CancellationToken);
        Assert.True(expected.Samples.Length > 0);
        Assert.Equal(expected.Samples.ToArray(), saved.Samples.ToArray());
        await Assert.ThrowsAsync<ArgumentException>(() => voiced.DecodeAsync(codes, "missing", TestContext.Current.CancellationToken));

        Assert.True(voiced.RemoveVoice("saved"));
        Assert.DoesNotContain("saved", voiced.Voices);
    }

    [Fact]
    public void Voice_from_a_prompt_round_trips_through_the_library()
    {
        TtsModels.Require(Path.Combine(Model, "prompt_cache.gguf"));
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var codec = Codec(model);
        var prompt = Tokens(30, 1);
        var mel = Noise(2 * prompt.Length * 80, 2).Select(v => (v * 3) - 6).ToArray();
        codec.CreateVoice("prompt", prompt, Noise(192, 3), mel, Noise(2 * prompt.Length * 80, 4), TestContext.Current.CancellationToken);
        var profile = codec.ProfileOf("prompt", "words");
        Assert.Equal([10, 8, 2 * prompt.Length, 128], profile.Tensors["conformer_att_cache"].Shape);
        var library = new VoiceLibrary(_folder);
        library.Save(profile.Renamed("saved prompt"));
        Assert.Equal(["saved prompt"], library.List(MiniCpmoToken2Wav.VoiceFamily));
        codec.AddVoice(library, "saved prompt");

        var tokens = Tokens(40, 5);
        var noise = Noise(2 * tokens.Length * 80, 6);
        var expected = codec.MelChunk(codec.OpenStream("prompt"), tokens, true, noise, TestContext.Current.CancellationToken);
        Assert.Equal(expected, codec.MelChunk(codec.OpenStream("saved prompt"), tokens, true, noise, TestContext.Current.CancellationToken));

        // Opened per answer without registering (#1222): the same caches, and the voice table is untouched.
        codec.RemoveVoice("saved prompt");
        var opened = codec.OpenVoice(library, "saved prompt");
        Assert.DoesNotContain("saved prompt", codec.Voices);
        Assert.Equal(expected, codec.MelChunk(codec.OpenStream(opened), tokens, true, noise, TestContext.Current.CancellationToken));

        // A saved voice of another family is refused.
        library.Save(new VoiceProfile { Name = "other", Architecture = "xtts", Tensors = new Dictionary<string, VoiceTensor>() });
        Assert.Throws<ArgumentException>(() => codec.AddVoice(library, "other"));
    }

    /// <summary>The chat model's own voice with a voice library: saved token2wav voices are listed and speak by name; one deleted from the library is gone.</summary>
    [Fact]
    public async Task Chat_speech_speaks_with_saved_voices()
    {
        TtsModels.Require(Path.Combine(Model, "prompt_cache.gguf"), Tts);
        var ct = TestContext.Current.CancellationToken;
        var slot = TtsModels.Open(false);
        var library = new VoiceLibrary(_folder);
        using (var model = TtsModels.Load(slot, Model))
        {
            using var codec = Codec(model);
            library.Save(codec.ProfileOf(MiniCpmoToken2Wav.DefaultVoice).Renamed("kept"));
        }

        using var speech = new MiniCpmoChatSpeech(_ => (TtsModels.Load(slot, Tts), TtsModels.Load(slot, Model)), CancellationToken.None, library);
        Assert.Equal(MiniCpmoToken2Wav.VoiceFamily, ((Llm.Serving.Chat.IChatSpeechOutput)speech).VoiceArchitecture);
        Assert.Contains("kept", await speech.GetVoicesAsync(cancellationToken: ct));
        using (var answer = await speech.BeginAnswerAsync("kept", cancellationToken: ct))
        {
            Assert.Equal("kept", answer.Voice);
        }

        // A caller's own library (a tenant's, #1222) replaces the model's: its voices only, built-in voices still there.
        var tenant = new VoiceLibrary(Path.Combine(_folder, "tenant"));
        Assert.DoesNotContain("kept", await speech.GetVoicesAsync(tenant, ct));
        Assert.Contains(MiniCpmoToken2Wav.DefaultVoice, await speech.GetVoicesAsync(tenant, ct));
        await Assert.ThrowsAsync<ArgumentException>(async () => await speech.BeginAnswerAsync("kept", tenant, ct));
        tenant.Save(library.Load("kept"));
        using (var answer = await speech.BeginAnswerAsync("kept", tenant, ct))
        {
            Assert.Equal("kept", answer.Voice);
        }

        library.Delete("kept");
        Assert.DoesNotContain("kept", await speech.GetVoicesAsync(cancellationToken: ct));
        await Assert.ThrowsAsync<ArgumentException>(async () => await speech.BeginAnswerAsync("kept", cancellationToken: ct));
        Assert.Contains("kept", await speech.GetVoicesAsync(tenant, ct));
    }
}
