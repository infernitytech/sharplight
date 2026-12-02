using Sharplight.Runtime;

namespace Sharplight.Convert;

/// <summary>Prints an <see cref="ArtifactCompatibilityReport"/> for <c>artifacts</c> and <c>prune</c>.</summary>
internal static class ArtifactReportWriter
{
    public static void Write(ArtifactCompatibilityReport report, TextWriter output)
    {
        output.WriteLine($"{report.Device.Provider}: {report.Device.Name} (driver {report.Device.Driver})");
        if (report.Targets.Count == 0)
        {
            output.WriteLine("  the device declares no artifact targets: nothing to precompile");
            return;
        }

        foreach (var set in report.Sets)
        {
            output.WriteLine($"  {set.Source.ToString().ToLowerInvariant(),-5} {StatusText(set.Status),-13} {set.Tier} {set.Kind} {set.Id}");
            foreach (var mismatch in set.Mismatches)
            {
                output.WriteLine($"        {mismatch}");
            }
        }

        output.WriteLine("  at load:");
        foreach (var target in report.Targets)
        {
            output.WriteLine($"    {target.Description}");
        }
    }

    private static string StatusText(ArtifactSetStatus status) => status switch
    {
        ArtifactSetStatus.Usable => "usable",
        ArtifactSetStatus.Stale => "stale",
        ArtifactSetStatus.OtherDevice => "other device",
        _ => "not used",
    };
}
