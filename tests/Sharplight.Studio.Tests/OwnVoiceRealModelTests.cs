using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;

namespace Sharplight.Studio.Tests;

/// <summary>
/// MiniCPM-o 4.5's own voice through Studio's engine runtime (#1180), skipped when its GGUF and speech companions (<c>tts/</c>, <c>token2wav-gguf/</c>) are
/// not on disk: the loaded model has <see cref="ModelCapabilities.SpeechOutput"/>, and a chat request with a <see cref="ChatVoice"/> gets the answer's
/// audio after its text. Runs on the CPU unless <c>SHARPLIGHT_TEST_PROVIDER</c> names a GPU provider.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class OwnVoiceRealModelTests
{
    private static readonly string s_dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/MiniCPM-o-4_5");
    private static readonly string s_gguf = Path.Combine(s_dir, "MiniCPM-o-4_5-Q4_K_M.gguf");

    [Fact]
    public async Task MiniCpmo_SpeaksItsAnswer_FromTheChatRequest()
    {
        Assert.SkipUnless(File.Exists(s_gguf) && Directory.Exists(Path.Combine(s_dir, "tts")) && Directory.Exists(Path.Combine(s_dir, "token2wav-gguf")),
            "MiniCPM-o 4.5 with its speech companions not found");
        var ct = TestContext.Current.CancellationToken;
        using var runtime = new EngineModelRuntime(EngineServices.From(TestHost.Services), () => new ResidencySettings());
        string provider = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER") ?? "cpu";
        var device = runtime.Devices.FirstOrDefault(option => string.Equals(option.Provider, provider, StringComparison.OrdinalIgnoreCase));
        Assert.SkipWhen(device is null, $"no {provider} device");
        var load = new LoadSettings { DeviceId = device!.Id, ContextLength = 1024, BatchTokens = 128, Slots = 1 };
        ILoadedModel model;
        try
        {
            model = await runtime.LoadAsync(new ModelLoadRequest("minicpm-o", s_gguf, load, []), null, ct);
        }
        catch (Sharplight.Llm.Serving.Hosting.ModelDoesNotFitException tight)
        {
            Assert.Skip($"not enough free memory on this machine now: {tight.Message}");
            return;
        }
        Assert.True(model.Capabilities.HasFlag(ModelCapabilities.SpeechOutput));

        using var voice = new ChatVoice();
        var input = new ChatInput([ChatInputMessage.FromText(ChatRole.User, "Say hello in one short sentence.")], new SamplingSettings { Temperature = 0, MaxTokens = 16 }, false)
        {
            Voice = voice,
        };
        string text = "";
        string? error = null;
        await foreach (var update in model.StreamChatAsync(input, ct))
        {
            text += update.Kind == ChatStreamKind.Content ? update.Text : "";
            error ??= update.Error;
        }

        Assert.Null(error);
        Assert.False(string.IsNullOrWhiteSpace(text));
        var audio = await voice.Audio.WaitAsync(ct);
        Assert.NotNull(audio);
        long samples = 0;
        int rate = 0;
        await foreach (var chunk in audio.WithCancellation(ct))
        {
            samples += chunk.FrameCount;
            rate = chunk.SampleRate;
        }

        Assert.Equal(24000, rate);
        Assert.True(samples > rate / 4, $"{samples} samples for \"{text}\"");
        Assert.Equal(1, model.ActiveRequests);   // the voice holds the lease until it is disposed
        voice.Dispose();
        Assert.Equal(0, model.ActiveRequests);

        // #1205: the voices to pick from (token2wav's built-in ones), and a voice the model does not have (deleted from the library) falls back to the default.
        var own = await model.GetOwnVoicesAsync(ct);
        Assert.Equal("default", own.DefaultVoice);
        Assert.Contains("default", own.Voices);
        Assert.Equal("minicpmo-token2wav", own.Architecture);
        using var missing = new ChatVoice("no-such-voice");
        input = input with { Voice = missing };
        await foreach (var update in model.StreamChatAsync(input, ct))
        {
            error ??= update.Error;
        }

        Assert.Null(error);
        var fallback = await missing.Audio.WaitAsync(ct);
        Assert.NotNull(fallback);
        Assert.Null(missing.Failure);
        long fallbackSamples = 0;
        await foreach (var chunk in fallback.WithCancellation(ct))
        {
            fallbackSamples += chunk.FrameCount;
        }

        Assert.True(fallbackSamples > 0);
    }
}
