using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Transcribe;

/// <summary>
/// Runs <c>sharplight-transcribe</c>: loads the model through the <see cref="SampleRuntime"/> container, creates its
/// <see cref="ISpeechRecognizer"/> with the container's <see cref="TaskClientProvider"/>, reads the WAV file, transcribes it and writes
/// the transcript.
/// </summary>
public static class TranscribeApplication
{
    /// <summary>Transcribes the file the settings name.</summary>
    /// <param name="settings">The parsed command line.</param>
    /// <param name="cancellationToken">Stops recognition between decoding steps.</param>
    /// <returns>The process exit code.</returns>
    public static async Task<int> RunAsync(TranscribeSettings settings, CancellationToken cancellationToken)
    {
        if (!File.Exists(settings.AudioPath))
        {
            throw new SampleException($"Audio file '{settings.AudioPath}' not found.", ExitCodes.InvalidInput);
        }

        // The CUDA provider is registered after Vulkan, as in the CLI: Vulkan stays the default GPU provider, CUDA runs with --provider cuda.
        using var runtime = new SampleRuntime(services => services.AddCudaProvider());
        using var audio = runtime.Services.GetRequiredService<IAudioFileDecoder>().Decode(settings.AudioPath);
        var provider = settings.UseCpu || settings.ProviderName is null
            ? runtime.SelectProvider(settings.UseCpu)
            : runtime.Providers.TryFind(settings.ProviderName, out var named)
                ? named
                : throw new SampleException($"The provider '{settings.ProviderName}' is not available: "
                    + string.Join("; ", runtime.Providers.Discover().Select(d => $"{d.Provider.Name}: {d.Availability.Reason}")), ExitCodes.InvalidInput);
        var loading = Stopwatch.StartNew();
        using var device = provider.OpenDevice(SampleRuntime.GetDevice(provider, settings.DeviceIndex));
        using var model = await TaskModel.LoadAsync(runtime.Loader, new TaskLoadOptions
        {
            ModelPath = settings.ModelPath,
            Devices = [new DeviceSlot { Device = device }],
            AudioFeatureExtraction = settings.AudioFeatureExtraction,
            WarmUp = settings.WarmUp,
            Log = settings.Verbose ? message => Console.Error.WriteLine(message) : null,
        }, cancellationToken);
        var loaded = loading.Elapsed;
        using var recognizer = await runtime.Services.GetRequiredService<TaskClientProvider>().CreateAsync<ISpeechRecognizer>(model, cancellationToken);
        if (settings.Verbose || settings.Repeat > 1)
        {
            await Console.Error.WriteLineAsync($"Loaded in {loaded.TotalSeconds:F3} s, recognizer "
                + (settings.WarmUp ? "prepared" : "created") + $" in {(loading.Elapsed - loaded).TotalSeconds:F3} s.");
        }

        SpeechRecognitionResult transcription = null!;
        for (int run = 0; run < settings.Repeat; run++)
        {
            var stopwatch = Stopwatch.StartNew();
            transcription = await recognizer.TranscribeAsync(audio, settings.Recognition, cancellationToken);
            if (settings.Verbose || settings.Repeat > 1)
            {
                await Console.Error.WriteLineAsync($"Transcribed {audio.Duration.TotalSeconds:F1} s of audio in {stopwatch.Elapsed.TotalSeconds:F3} s "
                    + $"({recognizer.Metadata.ModelName}, language {transcription.Language ?? "unknown"}"
                    + (settings.Repeat > 1 ? $", run {run + 1} of {settings.Repeat})." : ")."));
            }
        }

        await TranscriptWriter.WriteAsync(transcription, settings.Format, Console.Out);
        return ExitCodes.Success;
    }
}
