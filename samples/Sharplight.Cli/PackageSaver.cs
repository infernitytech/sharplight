using System.Diagnostics;
using Sharplight.Llm;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Samples;

namespace Sharplight.Cli;

/// <summary>
/// Stores the built model plus this device's precompiled code in one <c>.slm</c> package: the portable code its graphs compiled with,
/// completed by the provider's portable stage (<see cref="CompilationArtifacts.CompletePortableCodeAsync"/>: Metal metallibs where the
/// Metal toolchain is installed), and the device code the provider's device-specific stage produces from it (pipeline binaries or a pipeline cache for Vulkan).
/// </summary>
internal static class PackageSaver
{
    private const double BytesPerGigabyte = 1e9;

    /// <summary>
    /// Writes <paramref name="savePath"/>. When the model already is that package, the artifact sets are appended to it
    /// instead of rewriting the weights.
    /// </summary>
    public static async Task SaveAsync(ExecutionProviderCatalog providerCatalog, PackageTools packages, LlmModel model, string savePath, TextWriter log, CancellationToken cancellationToken)
    {
        var stopwatch = Stopwatch.StartNew();
        var providers = providerCatalog.Discover().Select(p => p.Provider).ToList();
        // The load recorded the kernels' portable code; the providers' portable stage may add more (Metal: metallibs with the toolchain),
        // which the device stage then compiles from too.
        await model.Artifacts.CompletePortableCodeAsync(providers, cancellationToken);
        var deviceCode = await model.Artifacts.CompileDeviceCodeAsync(providers, cancellationToken);
        var artifacts = model.Artifacts.Export().Concat(deviceCode.Select(set => set.ToArtifactSet())).ToList();
        if (IsSamePackage(model, savePath))
        {
            packages.AddArtifacts(savePath, artifacts, cancellationToken: cancellationToken);
        }
        else
        {
            ModelPackage.Save(savePath, model.Definition, artifacts, new PackageMessages(log.WriteLine), cancellationToken);
        }

        double sizeGigabytes = new FileInfo(savePath).Length / BytesPerGigabyte;
        var setSummary = string.Join("; ", artifacts.Select(set => $"{ArtifactDescriptor.Format(set.Descriptor)} ({set.Entries.Count} entries)"));
        log.WriteLine($"Saved {savePath}: {sizeGigabytes:F2} GB, artifact sets: {setSummary} [{stopwatch.ElapsedMilliseconds} ms]");
    }

    private static bool IsSamePackage(LlmModel model, string savePath)
    {
        return model.Source.Path is { } sourcePath
            && ModelPackage.IsPackage(sourcePath)
            && Path.GetFullPath(sourcePath) == Path.GetFullPath(savePath);
    }
}
