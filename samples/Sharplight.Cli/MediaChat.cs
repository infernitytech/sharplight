using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Samples;
using Sharplight.Video;

namespace Sharplight.Cli;

/// <summary>
/// One-shot chat with images (<c>--image</c>), recordings (<c>--audio</c>) or videos (<c>--video</c>): the prompt, the images, the videos and the
/// recordings go as one user message through a one-request <see cref="IGenerationEngine"/> and a <see cref="ModelService"/> (chat template, image /
/// audio placeholder rows, reasoning parsing), as in <c>/v1/chat/completions</c> with <c>image_url</c> / <c>input_audio</c> parts.
/// </summary>
internal static class MediaChat
{
    private const int SamplingSeed = 42;

    // The built-in WAV decoder (services.AddWavAudioCodecs()); the CLI reads its recordings before any model container exists.
    private static readonly IAudioFileDecoder s_decoder = new ServiceCollection().AddWavAudioCodecs().BuildServiceProvider().GetRequiredService<IAudioFileDecoder>();

    /// <summary>Reads the recordings, so that a bad file fails before the model load.</summary>
    /// <exception cref="SampleException">A file does not exist or is not a readable WAV file.</exception>
    public static List<AudioBuffer> LoadRecordings(IEnumerable<string> paths)
    {
        var recordings = new List<AudioBuffer>();
        foreach (var path in paths)
        {
            if (!File.Exists(path))
            {
                throw new SampleException($"Recording '{path}' does not exist.");
            }

            try
            {
                recordings.Add(s_decoder.Decode(path));
            }
            catch (Exception error) when (error is InvalidDataException or NotSupportedException or EndOfStreamException)
            {
                throw new SampleException($"Cannot read recording '{path}' (WAV expected): {error.Message}", error);
            }
        }

        return recordings;
    }

    /// <summary>
    /// The user message: images and videos first (Qwen's order: media, then the question), then the prompt text, then the recordings (MiniCPM-o's
    /// order: question, then audio).
    /// </summary>
    internal static ChatTurn UserTurn(string prompt, IEnumerable<string> imagePaths, IEnumerable<AudioBuffer> recordings, IEnumerable<VideoClip>? videos = null)
    {
        var parts = imagePaths.Select(path => ChatPart.FromImage(new ImageData(File.ReadAllBytes(path), null, null)))
            .Concat((videos ?? []).Select(video => ChatPart.FromVideo(VideoData.FromFrames(video))))
            .Append(ChatPart.FromText(prompt))
            .Concat(recordings.Select(recording => ChatPart.FromAudio(AudioData.FromSamples(recording))))
            .ToList();
        return new ChatTurn("user", Parts: parts);
    }

    /// <exception cref="SampleException">The model takes no image, audio or video input, or generation failed.</exception>
    public static void Run(LoadedModel loaded, GenerationSettings settings, IReadOnlyList<string> imagePaths,
        IReadOnlyList<AudioBuffer> recordings, IReadOnlyList<VideoClip> videos, TextWriter output, TextWriter log, CancellationToken cancellationToken)
    {
        var model = loaded.Model;
        if (videos.Count > 0 && !model.SupportsImages)
        {
            throw new SampleException("The model takes no video input.");
        }

        if (recordings.Count > 0 && !model.SupportsAudio)
        {
            throw new SampleException("The model takes no audio input (for MiniCPM-o GGUFs put the audio GGUF in audio/ beside the text GGUF or pass --audio-tower).");
        }

        if (imagePaths.Count > 0 && !model.SupportsImages)
        {
            throw new SampleException("The model has no vision tower; --image needs --mmproj for GGUF models.");
        }

        // One session with the vision encoder only when the turn has images or video and the audio tower only when it has recordings; the engine
        // carries the chat template.
        using var engine = model.CreateEngine(new ChatModelOptions
        {
            MaxConcurrentRequests = 1,
            RgbImage = imagePaths.Count > 0 || videos.Count > 0,
            AudioInput = recordings.Count > 0,
        });
        var service = new ModelService(engine);
        if (!service.HasChatTemplate)
        {
            throw new SampleException("The model has no chat template.");
        }

        if (videos.Count > 0 && !service.SupportsVideo)
        {
            throw new SampleException("The model takes no video input.");
        }

        float temperature = settings.Temperature;
        var request = new ChatRequest
        {
            Messages = [UserTurn(settings.Prompt, imagePaths, recordings, videos)],
            MaxTokens = settings.MaxNewTokens,
            Sampling = temperature <= 0 ? SamplingOptions.Greedy : new SamplingOptions { Temperature = temperature, Seed = SamplingSeed },
            Reasoning = !settings.EnableThinking ? ChatReasoning.Off : settings.ReasoningEffort is { } effort ? ChatReasoning.WithEffort(effort) : ChatReasoning.On,
        };

        var stopwatch = Stopwatch.StartNew();
        TimeSpan? firstToken = null;
        GenerationUsage? usage = null;
        foreach (var chunk in service.Submit(request, cancellationToken).ReadAllAsync(cancellationToken).ToBlockingEnumerable(cancellationToken))
        {
            if (chunk.Reasoning is { } thought)
            {
                firstToken ??= stopwatch.Elapsed;
                log.Write(thought);
            }

            if (chunk.Text is { } text)
            {
                firstToken ??= stopwatch.Elapsed;
                output.Write(text);
            }

            usage = chunk.Usage ?? usage;
            if (chunk.Failure is { } failure)
            {
                throw new SampleException(failure.Message);
            }
        }

        output.WriteLine();
        var total = stopwatch.Elapsed;
        var prefill = firstToken ?? total;
        if (usage is { } counts)
        {
            double decodeSeconds = (total - prefill).TotalSeconds;
            log.WriteLine(
                $"prompt: {counts.PromptTokens} tok in {prefill.TotalMilliseconds:F0} ms (media encoded and prefilled)"
                + $" | generated: {counts.CompletionTokens} tok, {Math.Max(0, counts.CompletionTokens - 1) / Math.Max(1e-9, decodeSeconds):F2} tok/s"
                + (imagePaths.Count > 0 ? $" | images: {imagePaths.Count}" : "")
                + (recordings.Count > 0 ? $" | recordings: {recordings.Count} ({recordings.Sum(r => r.Duration.TotalSeconds):F1} s)" : "")
                + (videos.Count > 0 ? $" | videos: {string.Join("; ", videos.Select(VideoFiles.Describe))}" : ""));
        }
    }
}
