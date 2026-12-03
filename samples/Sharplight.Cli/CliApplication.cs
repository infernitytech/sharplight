using Sharplight.Cli.Diagnostics;
using Sharplight.Samples;
using Sharplight.Samples.Hub;

namespace Sharplight.Cli;

/// <summary>Runs the steps a <see cref="CliSettings"/> asks for: list devices, load, save, then benchmark, dump logits or generate.</summary>
internal static class CliApplication
{
    public static async Task<int> RunAsync(SampleRuntime runtime, CliSettings settings, CancellationToken cancellationToken)
    {
        if (settings.ListDevices)
        {
            DeviceLister.Print(runtime.Providers, Console.Out);
        }

        if (settings.ModelPath is not { } model)
        {
            return ExitCodes.Success;
        }

        string modelPath;
        using (var hub = new HubContext(runtime, settings.StoreRoot))
        {
            modelPath = await new ModelResolver(hub, settings.Pull).ResolveAsync(model, cancellationToken);
        }

        // Image decoding happens before the (slow) model load so a bad path fails fast.
        var images = ImageLoader.Load(settings.ImagePaths);
        var recordings = MediaChat.LoadRecordings(settings.AudioPaths);
        var videos = VideoFiles.Load(settings.VideoPaths, cancellationToken);
        using var loaded = CliModelLoader.Load(runtime, settings, modelPath, cancellationToken);

        if (settings.SavePath is { } savePath)
        {
            await PackageSaver.SaveAsync(runtime.Providers, runtime.Packages, loaded.Model, savePath, Console.Error, cancellationToken);
        }

        if (settings.BenchmarkTokens is { } benchmarkTokens)
        {
            var summary = BenchmarkRunner.Run(loaded.Model, loaded.Graph, benchmarkTokens, Console.Error, cancellationToken);
            Console.WriteLine(summary);
        }
        else if (settings.LogitsPath is { } logitsPath)
        {
            LogitsDumper.Dump(loaded.Model, loaded.Graph, settings.Generation.Prompt, logitsPath, Console.Out);
        }
        else if (settings.TracePath is { } tracePath)
        {
            GreedyTracer.Run(loaded.Model, loaded.Graph, TextGenerator.TraceSettings(loaded, settings.Generation, images.Count), images, loaded.DeviceInfos, tracePath,
                Console.Out, Console.Error, cancellationToken);
        }
        else if (recordings.Count > 0 || videos.Count > 0 || images.Count > 0)
        {
            MediaChat.Run(loaded, settings.Generation, settings.ImagePaths, recordings, videos, Console.Out, Console.Error,
                cancellationToken);
        }
        else
        {
            new TextGenerator(loaded, settings.Generation).Run(Console.Out, Console.Error, cancellationToken);
        }

        RemoteStages.PrintStatistics(loaded.Devices, Console.Error);
        if (settings.BenchmarkTokens is null && loaded.Model.DiskExperts is { IsActive: true } disk)
        {
            Console.Error.WriteLine($"experts on disk ({disk.ReaderName}): {disk.Statistics}");
        }

        return ExitCodes.Success;
    }
}
