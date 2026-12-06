using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Tasks;
using Sharplight.Video;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Video files end to end (#1067) on the tiny Qwen2.5-Omni (<c>~/models/hf/tiny-random-qwen2_5-omni</c>, artifact
/// <c>models/tiny-random-qwen2_5-omni-issue-964.tar.gz</c>): <c>Fixtures/clip-with-sound.mp4</c> (2.5 s, 64x48 at 10 fps, a 16-kHz tone; written by the
/// system ffmpeg) as file bytes through <see cref="ModelServiceOptions.VideoDecoder"/> = <see cref="ChatVideoDecoder"/> gives the prompt and the answer of
/// the same video given as decoded frames (the path #964 checked against transformers), sampled as qwen-omni-utils does (25 frames at 10 fps: 4 frames,
/// at 4 / 25 · 10 = 1.6 per second, upscaled to 392x280), and <see cref="VideoData.UseAudio"/> = false leaves the track out.
/// </summary>
public class Qwen25OmniVideoFileTests
{
    private static readonly string TinyDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/tiny-random-qwen2_5-omni");

    [Fact]
    public async Task Video_file_parts_decode_like_decoded_frames()
    {
        Assert.SkipUnless(File.Exists(Path.Combine(TinyDir, "config.json")), "Qwen2.5-Omni tiny checkpoint not available");
        Assert.SkipUnless(BundledFfmpeg.IsAvailable, "bundled FFmpeg not available");
        var ct = TestContext.Current.CancellationToken;
        var catalog = TestHost.Services.GetRequiredService<VideoDecoderCatalog>();
        Assert.True(catalog.TryFind(out IVideoDecoder? fileDecoder));
        var decoder = new ChatVideoDecoder(fileDecoder);
        string clip = Path.Combine(AppContext.BaseDirectory, "Fixtures", "clip-with-sound.mp4");
        byte[] bytes = await File.ReadAllBytesAsync(clip, ct);

        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = TinyDir, Devices = [Env.Cpu()], ContextLength = 2048 }, ct));
        using var audio = model.CreateAudioPrompts();
        using var images = new ImagePrompts(model.CreateVisionEncoder(), model.Tokenizer, ownsEncoder: true);
        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "qwen2.5-omni", VideoDecoder = decoder.Decode }, images, audio);
        Assert.True(service.SupportsAudioInVideo);

        ChatRequest Ask(VideoData video) => new()
        {
            Messages = [new ChatTurn("user", Parts: [ChatPart.FromVideo(video), ChatPart.FromText("What happens in this video?")])],
            Sampling = SamplingOptions.Greedy, MaxTokens = 8,
        };

        var fromFile = Ask(new VideoData(bytes, "video/mp4"));
        var decoded = await decoder.DecodeAsync(clip, cancellationToken: ct);
        var fromFrames = Ask(VideoData.FromFrames(decoded));
        var muted = Ask(new VideoData(bytes, "video/mp4") { UseAudio = false });

        var prompt = service.BuildPrompt(fromFile);
        var video = Assert.Single(prompt.Videos);
        Assert.Equal((4, 392, 280), (video.Frames.Count, video.Width, video.Height));
        Assert.Equal(4 / 25.0 * 10, video.FramesPerSecond, 9);
        Assert.NotNull(video.Audio);
        Assert.Equal((16_000, 1), (video.Audio.SampleRate, video.Audio.Channels));
        Assert.InRange(video.Audio.Duration.TotalSeconds, 2.4, 2.6);
        Assert.Equal(service.BuildPrompt(fromFrames).Text, prompt.Text);
        Assert.Null(Assert.Single(service.BuildPrompt(muted).Videos).Audio);

        int withTrack = service.CountTokens(fromFile);
        int withoutTrack = service.CountTokens(muted);
        Assert.Equal(service.CountTokens(fromFrames), withTrack);
        Assert.True(withTrack - withoutTrack >= audio.RowsFor(video.Audio), $"{withTrack} tokens with the track, {withoutTrack} without");

        var answerFromFile = await service.Submit(fromFile, ct).CompleteAsync(ct);
        var answerFromFrames = await service.Submit(fromFrames, ct).CompleteAsync(ct);
        Assert.Null(answerFromFile.Choices[0].Failure);
        Assert.Equal(answerFromFrames.Choices[0].Text, answerFromFile.Choices[0].Text);
        Assert.Equal(withTrack, answerFromFile.Usage.PromptTokens);
        Console.Error.WriteLine($"Qwen2.5-Omni tiny video file: {withTrack} prompt tokens ({withoutTrack} without the track), answer '{answerFromFile.Choices[0].Text}'");
    }
}
