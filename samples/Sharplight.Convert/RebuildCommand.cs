using System.CommandLine;
using Sharplight.Package;
using Sharplight.Samples;
using Sharplight.Tensors;

namespace Sharplight.Convert;

/// <summary>
/// <c>rebuild &lt;slm&gt; [-o dst.slm] [--kv-type T] [--ctx N]</c>: rebuilds a package's graphs with this Sharplight's architecture adapters from
/// the stored weights and metadata, in place or into a new package.
/// </summary>
internal sealed class RebuildCommand(SampleRuntime runtime)
{
    private readonly Argument<string> _package = PackageArgument.Create();

    private readonly Option<string?> _output = new("-o", "--output")
    {
        Description = "Write the rebuilt package here instead of replacing the input in place.",
        HelpName = "dst.slm",
    };

    private readonly Option<string?> _kvType = new("--kv-type")
    {
        Description = "KV cache element type of the rebuilt graphs: f16, f32, q8_0 or q4_0 (default: the one the package was built with).",
        HelpName = "type",
    };

    private readonly Option<int> _context = OptionFactory.Integer("--ctx", "Context length the graphs are rebuilt for (0 = the one the package was built for).", 0,
        minimum: 0, helpName: "tokens");

    private readonly Option<bool> _noOptimize = new("--no-optimize")
    {
        Description = "Store the rebuilt graphs without the device-independent graph optimization.",
    };

    private readonly Option<bool> _dropArtifacts = new("--drop-artifacts")
    {
        Description = "Do not copy the package's precompiled artifact sets (by default they are kept; code entries are content addressed and stay valid).",
    };

    public Command Build()
    {
        _kvType.AcceptOnlyFromAmong("f16", "f32", "q8_0", "q4_0");
        var command = new Command("rebuild", "Rebuilds a package's graphs from its stored weights and metadata with this Sharplight's architecture "
            + "adapters (graph corrections of a newer version, another KV cache type or context) and rewrites it; weights and attachments are kept, "
            + "so the original GGUF / Hugging Face source is not needed. Packages translated from ONNX cannot be rebuilt.");
        command.Arguments.Add(_package);
        command.Options.Add(_output);
        command.Options.Add(_kvType);
        command.Options.Add(_context);
        command.Options.Add(_noOptimize);
        command.Options.Add(_dropArtifacts);
        command.SetAction(CommandRunner.Guard((parseResult, _) =>
        {
            Run(parseResult, Console.Out);
            return Task.FromResult(ExitCodes.Success);
        }));
        return command;
    }

    private void Run(ParseResult parseResult, TextWriter output)
    {
        var path = PackageArgument.Require(parseResult.GetValue(_package)!);
        var options = new PackageRebuildOptions
        {
            KvCacheType = parseResult.GetValue(_kvType) is { } kvType ? DataType.Get(kvType) : null,
            ContextLength = parseResult.GetValue(_context),
            OptimizeGraphs = !parseResult.GetValue(_noOptimize),
            KeepArtifacts = !parseResult.GetValue(_dropArtifacts),
            Log = output.WriteLine,
        };
        PackageRebuildResult result;
        try
        {
            result = PackageRebuilder.Rebuild(runtime.Loader, path, parseResult.GetValue(_output), options);
        }
        catch (NotSupportedException error)
        {
            throw new SampleException(error.Message, error);
        }

        string before = result.PreviousRecord is { } previous
            ? $"builder revision {previous.BuilderRevision} ({(previous.EngineVersion.Length > 0 ? previous.EngineVersion : "unknown engine")})"
            : "no build record";
        output.WriteLine($"Rebuilt {result.Graphs} graph(s): {before} -> builder revision {result.Record.BuilderRevision} ({result.Record.EngineVersion}), "
            + $"KV cache {result.Record.KvCacheType} [{result.RebuildTime.TotalMilliseconds:F0} ms]");
        output.WriteLine($"Saved {result.PackagePath}: {ByteSize.Format(result.PackageBytes)}, {result.ArtifactSets} artifact set(s) [{result.SaveTime.TotalMilliseconds:F0} ms]");
    }
}
