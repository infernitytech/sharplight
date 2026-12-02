using System.CommandLine;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Samples;

namespace Sharplight.Convert;

/// <summary>
/// <c>artifacts &lt;model&gt; [--device provider:index]</c>: which stored artifact sets of a package (or, for any other model file, of the
/// artifact store) the devices would use, which are stale and why, and what a load would compile.
/// </summary>
internal sealed class ArtifactsCommand(SampleRuntime runtime)
{
    private readonly Argument<string> _model = new("model") { Description = "A model package (.slm); any other model file checks the artifact store only." };

    private readonly Option<string?> _device = new("--device")
    {
        Description = "Device to check, as provider:index (e.g. vulkan:0); default: every device of every available provider.",
        HelpName = "provider:index",
    };

    private readonly Option<bool> _noStore = new("--no-store") { Description = "Do not list the artifact store's sets." };

    public Command Build()
    {
        var command = new Command("artifacts", "Checks stored precompiled artifacts against the devices: per set usable / stale / other device with the "
            + "differing descriptor keys (driver or OS build, kernel ABI, compiler, GPU), and what a load would compile.");
        command.Arguments.Add(_model);
        command.Options.Add(_device);
        command.Options.Add(_noStore);
        command.SetAction(CommandRunner.Guard((parseResult, _) =>
        {
            string path = parseResult.GetValue(_model)!;
            if (!File.Exists(path) && !Directory.Exists(path))
            {
                throw new SampleException($"'{path}' does not exist.", ExitCodes.InvalidInput);
            }

            var modelSets = File.Exists(path) && ModelPackage.IsPackage(path)
                ? ModelPackageReader.Open(path).ArtifactSets.Select(s => s.Descriptor).ToList()
                : null;
            DeviceSpec? spec = ParseDevice(parseResult.GetValue(_device));
            var devices = new DeviceOpener(runtime.Providers).OpenForArtifacts(spec, new DeviceOptions());
            try
            {
                if (modelSets is null)
                {
                    Console.WriteLine($"{path} is not a package: checking the artifact store only.");
                }

                foreach (var device in devices)
                {
                    ArtifactReportWriter.Write(ArtifactCompatibility.Check(device, modelSets, includeStore: !parseResult.GetValue(_noStore)), Console.Out);
                }
            }
            finally
            {
                foreach (var device in devices)
                {
                    device.Dispose();
                }
            }

            return Task.FromResult(ExitCodes.Success);
        }));
        return command;
    }

    /// <summary>Parses an optional <c>--device</c> value.</summary>
    /// <exception cref="SampleException">The value is not provider[:index].</exception>
    public static DeviceSpec? ParseDevice(string? text)
    {
        if (text is null)
        {
            return null;
        }

        return DeviceSpec.TryParse(text, out var spec) ? spec : throw new SampleException("--device expects provider:index, e.g. vulkan:0.", ExitCodes.UsageError);
    }
}
