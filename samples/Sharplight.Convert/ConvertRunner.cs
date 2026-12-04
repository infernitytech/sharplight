using Sharplight.Import.Onnx;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Samples;

namespace Sharplight.Convert;

/// <summary>Runs <c>convert</c>: opens the source (ONNX with the given input shapes) and writes the package through <see cref="PackageTools"/>.</summary>
internal sealed class ConvertRunner(SampleRuntime runtime, TextWriter output)
{
    private const string OnnxExtension = ".onnx";

    public void Run(ConvertSettings settings)
    {
        // Some importers claim a path without a file of its own (a Qwen2.5-Omni folder's talker).
        if (!File.Exists(settings.SourcePath) && !Directory.Exists(settings.SourcePath) && !runtime.Loader.Importers.TryFind(settings.SourcePath, out _))
        {
            throw new SampleException($"Source '{settings.SourcePath}' does not exist.", ExitCodes.InvalidInput);
        }

        var options = new ConversionOptions
        {
            OptimizeGraphs = settings.Optimize,
            ContextLength = settings.ContextLength,
            KeepArtifacts = settings.KeepArtifacts,
            KvCacheType = settings.KvCacheType,
            PairedModels = settings.PairedModels,
        };

        try
        {
            var result = runtime.Packages.Convert(Open(settings), settings.DestinationPath, options, new PackageMessages(output.WriteLine));
            output.WriteLine($"Built {result.ModelName} ({result.SourceArchitecture ?? result.Architecture}) from {result.SourceFormat}: {result.GraphCount} graph(s), "
                + $"{result.WeightCount} weights [{result.BuildTime.TotalMilliseconds:F0} ms]");
            output.WriteLine($"Saved {result.PackagePath}: {ByteSize.Format(result.PackageBytes)}, {result.KeptArtifactSets} artifact set(s) "
                + $"[{result.SaveTime.TotalMilliseconds:F0} ms]");
            foreach (var (role, paired) in result.PairedPackages)
            {
                output.WriteLine($"Saved the {role} {paired.ModelName} ({paired.SourceArchitecture ?? paired.Architecture}) as {paired.PackagePath}: "
                    + $"{paired.GraphCount} graph(s), {paired.WeightCount} weights, {ByteSize.Format(paired.PackageBytes)}");
            }
        }
        catch (NotSupportedException error)
        {
            throw new SampleException(error.Message, error);
        }
    }

    /// <summary>
    /// Opens the source. <c>--shape</c> options are generic ONNX import options, so an <c>.onnx</c> source with them goes straight to
    /// <see cref="OnnxImporter"/>; every other source (an <c>.onnx</c> file without them too) goes through the registered importers, so a
    /// model family's own ONNX importer (e.g. Silero VAD, whose graph has a dynamic sequence dimension) takes precedence over the
    /// generic one.
    /// </summary>
    private ModelSourceSet Open(ConvertSettings settings)
    {
        if (settings.InputShapes.Count > 0)
        {
            if (!string.Equals(Path.GetExtension(settings.SourcePath), OnnxExtension, StringComparison.OrdinalIgnoreCase))
            {
                throw new SampleException("--shape applies to .onnx sources only.", ExitCodes.InvalidInput);
            }

            var onnxOptions = new OnnxImportOptions();
            foreach (var (name, shape) in settings.InputShapes)
            {
                onnxOptions.InputShapes[name] = shape;
            }

            return new ModelSourceSet { Primary = OnnxImporter.Open(settings.SourcePath, onnxOptions) };
        }

        KeyValuePair<string, string>[] auxiliary = settings.MmprojPath is { } mmproj ? [new(Vision.AuxiliaryRoles.Mmproj, mmproj)] : [];
        return runtime.Loader.Open(settings.SourcePath, auxiliary);
    }
}
