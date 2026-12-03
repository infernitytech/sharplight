using Sharplight.Import.Onnx;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Samples;

namespace Sharplight.Convert;

/// <summary>
/// Runs <c>precompile</c>: the two precompilation stages of the execution providers (portable code, then device code) through
/// <see cref="PackageTools.PrecompileAsync"/>, for one device, every device, or a device profile, and appends the artifact sets.
/// </summary>
internal sealed class PrecompileRunner(SampleRuntime runtime, TextWriter output)
{
    private const long DefaultOnnxBatch = 1;

    public async Task RunAsync(PrecompileSettings settings, CancellationToken cancellationToken)
    {
        // ONNX graphs run with the CPU as fallback for data-dependent ops, so they are compiled that way too.
        var devices = new DeviceOpener(runtime.Providers);
        using var cpu = settings.Profile is null && settings.Device is not { Provider: "cpu" } ? devices.OpenCpu() : null;
        var options = new PrecompileOptions
        {
            ContextLength = settings.ContextLength,
            BatchTokens = settings.BatchTokens,
            Slots = settings.Slots,
            KvCacheTokens = settings.KvCacheTokens,
            DraftTokens = settings.DraftTokens,
            SymbolBounds = settings.SymbolBounds,
            DefaultSymbolBounds = OnnxBatchBound,
            FallbackDevice = cpu,
            Tiers = settings.Tiers,
            DisabledFeatures = new HashSet<string>(settings.DisabledFeatures, StringComparer.OrdinalIgnoreCase),
            UseUserKernelCache = settings.UseUserKernelCache,
        };

        PackagePrecompileResult report;
        try
        {
            report = await PrecompileAsync(devices, settings, options, cancellationToken);
        }
        catch (NotSupportedException error)
        {
            throw new SampleException(error.Message, ExitCodes.InvalidInput);
        }
        catch (MissingSymbolBoundException error)
        {
            throw new SampleException($"{error.Message} Give it with --bound SYMBOL=VALUE.", ExitCodes.InvalidInput);
        }

        Print(report);
        var failures = report.Skipped.Where(s => s.Failed).ToList();
        if (failures.Count > 0)
        {
            // The messages above have each error with its stack.
            throw new SampleException($"Precompiling failed for {string.Join(", ", failures.Select(f => $"{f.Provider} {f.Device}"))}.", ExitCodes.RuntimeError);
        }
    }

    private Task<PackagePrecompileResult> PrecompileAsync(DeviceOpener devices, PrecompileSettings settings, PrecompileOptions options, CancellationToken cancellationToken)
    {
        var messages = new PackageMessages(output.WriteLine);
        if (settings.Profile is { } profile)
        {
            var generator = devices.ForProfile(profile);
            if (!generator.CanCompileFor(profile))
            {
                throw new NotSupportedException($"Provider '{generator.Name}' does not generate code for {profile}.");
            }

            return runtime.Packages.PrecompileAsync(settings.PackagePath, [PrecompileTarget.Profile(generator, profile)], options, messages, cancellationToken);
        }

        if (settings.Device is { } spec)
        {
            var (provider, device) = devices.Find(spec);
            return runtime.Packages.PrecompileAsync(settings.PackagePath, [PrecompileTarget.Device(provider, device)], options, messages, cancellationToken);
        }

        return runtime.Packages.PrecompileAsync(settings.PackagePath, [.. devices.All().Select(PrecompileTarget.AllDevices)], options, messages, cancellationToken);
    }

    private void Print(PackagePrecompileResult report)
    {
        foreach (var device in report.Devices)
        {
            output.WriteLine($"{device.Provider} {device.Device}:");
            output.WriteLine($"  portable: {Describe(device.Portable)}");
            output.WriteLine($"  device:   {Describe(device.DeviceCode)}");
            if (device.Note is { } note)
            {
                output.WriteLine($"  {note}");
            }
        }

        foreach (var skipped in report.Skipped)
        {
            output.WriteLine($"{(skipped.Failed ? "Failed" : "Skipped")} {skipped.Provider}{(skipped.Device.Length == 0 ? "" : " " + skipped.Device)}: {skipped.Reason}");
        }

        output.WriteLine($"slang {Shaders.SlangCompiler.Statistics}");
        output.WriteLine(report.StoredSets.Count == 0
            ? "Nothing new to store."
            : $"{report.PackagePath}: {ByteSize.Format(report.PackageBytes)} ({ByteSize.Format(report.StoredBytes)} of artifacts added) in {report.Elapsed.TotalSeconds:F1} s");
    }

    private static string Describe(ArtifactSetSummary? set)
    {
        if (set is null)
        {
            return "none";
        }

        var shared = set.SharedWith is null ? $"{set.Elapsed.TotalMilliseconds:F0} ms" : $"shared with {set.SharedWith}";
        return $"{set.Kind}, {set.Entries} entries, {ByteSize.Format(set.Bytes)} ({set.ReusedEntries} already stored; {shared})";
    }

    /// <summary>An ONNX model's batch dimension is bounded to 1 unless <c>--bound</c> gives the batch it will run with.</summary>
    private static IReadOnlyDictionary<string, long> OnnxBatchBound(ModelDefinition definition)
    {
        return definition.Properties.TryGetValue(OnnxGraphAdapter.BatchSymbolProperty, out var batch) && batch is string symbol
            ? new Dictionary<string, long> { [symbol] = DefaultOnnxBatch }
            : new Dictionary<string, long>();
    }
}
