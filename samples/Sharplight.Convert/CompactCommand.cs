using System.CommandLine;
using System.Diagnostics;
using Sharplight.Package;
using Sharplight.Samples;

namespace Sharplight.Convert;

/// <summary><c>compact &lt;slm&gt;</c>: rewrites a package without dead space.</summary>
internal sealed class CompactCommand(SampleRuntime runtime)
{
    private readonly Argument<string> _package = PackageArgument.Create();

    public Command Build()
    {
        var command = new Command("compact", "Rewrites a package without the space of replaced or stripped artifact sets (weights are copied unchanged).");
        command.Arguments.Add(_package);
        command.SetAction(CommandRunner.Guard((parseResult, _) =>
        {
            Compact(runtime.Packages, PackageArgument.Require(parseResult.GetValue(_package)!), Console.Out);
            return Task.FromResult(ExitCodes.Success);
        }));
        return command;
    }

    public static void Compact(PackageTools packages, string path, TextWriter output)
    {
        var stopwatch = Stopwatch.StartNew();
        long saved = packages.Compact(path);
        output.WriteLine($"Compacted {path}: {ByteSize.Format(saved)} removed, now {ByteSize.Format(new FileInfo(path).Length)} [{stopwatch.ElapsedMilliseconds} ms]");
    }
}
