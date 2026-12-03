using System.CommandLine;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Samples;

namespace Sharplight.Convert;

/// <summary>
/// <c>prune &lt;slm&gt; [--device provider:index] [--dry-run] [--compact]</c>: removes the artifact sets that are stale on the devices checked
/// (built for that GPU and code target, but for another driver or OS build, kernel ABI or compiler) and usable on none of them.
/// </summary>
internal sealed class PruneCommand(SampleRuntime runtime)
{
    private readonly Argument<string> _package = PackageArgument.Create();

    private readonly Option<string?> _device = new("--device")
    {
        Description = "Device to check, as provider:index (e.g. vulkan:0); default: every device of every available provider.",
        HelpName = "provider:index",
    };

    private readonly Option<bool> _dryRun = new("--dry-run") { Description = "Only list the sets that would be removed." };

    private readonly Option<bool> _compact = new("--compact") { Description = "Also rewrite the file without the removed bytes (see compact)." };

    public Command Build()
    {
        var command = new Command("prune", "Removes artifact sets that no longer match the devices checked (stale: another driver or OS build, kernel ABI "
            + "or compiler for the same GPU and code target). Sets for other GPUs or providers are kept. Precompile first to replace them.");
        command.Arguments.Add(_package);
        command.Options.Add(_device);
        command.Options.Add(_dryRun);
        command.Options.Add(_compact);
        command.SetAction(CommandRunner.Guard((parseResult, _) =>
        {
            var path = PackageArgument.Require(parseResult.GetValue(_package)!);
            var modelSets = ModelPackage.Inspect(path).ArtifactSets.Select(s => s.Descriptor).ToList();
            var devices = new DeviceOpener(runtime.Providers).OpenForArtifacts(ArtifactsCommand.ParseDevice(parseResult.GetValue(_device)), new DeviceOptions());
            IReadOnlySet<string> stale;
            try
            {
                var reports = devices.Select(d => ArtifactCompatibility.Check(d, modelSets, includeStore: false)).ToList();
                stale = ArtifactCompatibility.StaleModelSets(reports);
                foreach (var set in reports.SelectMany(r => r.Sets).Where(s => stale.Contains(s.Id)).DistinctBy(s => s.Id))
                {
                    Console.WriteLine($"stale {set.Tier} {set.Kind} {set.Id}: {string.Join("; ", set.Mismatches)}");
                }
            }
            finally
            {
                foreach (var device in devices)
                {
                    device.Dispose();
                }
            }

            if (parseResult.GetValue(_dryRun))
            {
                Console.WriteLine($"{stale.Count} stale artifact set(s) would be removed from {path}.");
                return Task.FromResult(ExitCodes.Success);
            }

            int removed = stale.Count == 0 ? 0 : runtime.Packages.RemoveArtifactSets(path, (id, _) => stale.Contains(id));
            Console.WriteLine($"Removed {removed} stale artifact set(s) from {path}.");
            if (removed > 0 && parseResult.GetValue(_compact))
            {
                CompactCommand.Compact(runtime.Packages, path, Console.Out);
            }

            return Task.FromResult(ExitCodes.Success);
        }));
        return command;
    }
}
