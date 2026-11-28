using System.CommandLine;
using System.Text.RegularExpressions;
using Sharplight.Cpu;
using Sharplight.Package;
using Sharplight.Samples;
using Sharplight.Tensors;

namespace Sharplight.Convert;

/// <summary>
/// <c>quantize &lt;slm&gt; --type &lt;type&gt; [-o dst.slm]</c>: re-quantizes a package's product weights and embedding tables
/// (<see cref="PackageQuantizer"/>), in place or into a new package.
/// </summary>
internal sealed class QuantizeCommand
{
    private const string Encodable = "f32, f16, bf16, q8_0, q6_k, q5_k, q5_1, q5_0, q4_k, q4_1, q4_0, f8e4m3_b32";

    private readonly Argument<string> _package = PackageArgument.Create();

    private readonly Option<string> _type = new("--type", "-t")
    {
        Description = $"Target weight type: {Encodable}.",
        HelpName = "type",
        Required = true,
    };

    private readonly Option<string?> _output = new("-o", "--output")
    {
        Description = "Write the result here instead of replacing the input in place.",
        HelpName = "dst.slm",
    };

    private readonly Option<string[]> _tensorType = new("--tensor-type")
    {
        Description = "Type for the weights whose name matches a regular expression, e.g. 'output\\.weight=q6_k' or '^token_embd=q8_0'. "
            + "Repeatable; the first match wins.",
        HelpName = "REGEX=TYPE",
        DefaultValueFactory = _ => [],
    };

    private readonly Option<string[]> _keep = new("--keep")
    {
        Description = "Keep the weights whose name matches this regular expression as they are (checked before --tensor-type). Repeatable.",
        HelpName = "REGEX",
        DefaultValueFactory = _ => [],
    };

    private readonly Option<bool> _noEmbeddings = new("--no-embeddings")
    {
        Description = "Keep weights that are only read as embedding tables (by default they are converted too).",
    };

    private readonly Option<bool> _allowUpcast = new("--allow-upcast")
    {
        Description = "Also convert weights already stored with as few or fewer bits per element than the target (by default they are kept).",
    };

    private readonly Option<bool> _keepArtifacts = new("--keep-artifacts")
    {
        Description = "Copy the package's precompiled artifact sets (by default they are dropped: the re-typed graphs need other kernels).",
    };

    private readonly Option<bool> _dryRun = new("--dry-run")
    {
        Description = "Only print what would be converted.",
    };

    private readonly Option<bool> _list = new("--list")
    {
        Description = "Print the decision for every weight.",
    };

    public Command Build()
    {
        var command = new Command("quantize", "Re-quantizes the weights of a package without going back to the model's source (e.g. f16 / bf16 / q8_0 "
            + "to q4_k): every weight the graphs read as a product weight (MatMul, MatMulId) or embedding table (Gather) is decoded and encoded "
            + "into the target type with ggml's reference quantizers; K-quant targets fall back to q5_0 / q5_1 / q8_0 for rows that are not "
            + "multiples of 256. Norms, biases and other weights keep their type. Graphs, description and attachments are kept.");
        command.Arguments.Add(_package);
        command.Options.Add(_type);
        command.Options.Add(_output);
        command.Options.Add(_tensorType);
        command.Options.Add(_keep);
        command.Options.Add(_noEmbeddings);
        command.Options.Add(_allowUpcast);
        command.Options.Add(_keepArtifacts);
        command.Options.Add(_dryRun);
        command.Options.Add(_list);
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
        var options = new PackageQuantizeOptions
        {
            Type = ParseType(parseResult.GetValue(_type)!),
            Requantizer = CpuWeightRequantizer.Instance,
            IncludeEmbeddings = !parseResult.GetValue(_noEmbeddings),
            AllowUpcast = parseResult.GetValue(_allowUpcast),
            KeepArtifacts = parseResult.GetValue(_keepArtifacts),
            DryRun = parseResult.GetValue(_dryRun),
            Log = output.WriteLine,
        };
        foreach (var pattern in parseResult.GetValue(_keep)!)
        {
            options.Overrides.Add((ParseRegex(pattern), null));
        }

        foreach (var rule in parseResult.GetValue(_tensorType)!)
        {
            int eq = rule.LastIndexOf('=');
            if (eq <= 0)
            {
                throw new SampleException($"--tensor-type expects REGEX=TYPE, got '{rule}'.", ExitCodes.UsageError);
            }

            options.Overrides.Add((ParseRegex(rule[..eq]), ParseType(rule[(eq + 1)..])));
        }

        var result = PackageQuantizer.Quantize(path, parseResult.GetValue(_output), options);
        if (parseResult.GetValue(_list))
        {
            foreach (var w in result.Weights)
            {
                output.WriteLine($"  {w.Name,-56} {w.From.Name,-8} -> {w.To.Name,-8} {w.Reason}");
            }
        }

        var converted = result.Converted.GroupBy(w => (w.From, w.To)).Select(g => $"{g.Count()} {g.Key.From.Name} -> {g.Key.To.Name}");
        var kept = result.Weights.Count(w => !w.Converted);
        output.WriteLine($"Converted {string.Join(", ", converted.DefaultIfEmpty("no weights"))}; kept {kept}. "
            + $"Weights {ByteSize.Format(result.BytesBefore)} -> {ByteSize.Format(result.BytesAfter)}.");
        if (!options.DryRun)
        {
            output.WriteLine($"Saved {result.PackagePath}: {ByteSize.Format(result.PackageBytes)}, {result.ArtifactSets} artifact set(s) [{result.Elapsed.TotalSeconds:F1} s]");
        }
    }

    private static DataType ParseType(string name)
    {
        var type = DataType.TryGet(name.Trim().ToLowerInvariant());
        if (type is null || !CpuWeightRequantizer.Instance.CanEncode(type))
        {
            throw new SampleException($"Cannot quantize to '{name}'; supported: {Encodable}.", ExitCodes.UsageError);
        }

        return type;
    }

    private static Regex ParseRegex(string pattern)
    {
        try
        {
            return new Regex(pattern, RegexOptions.CultureInvariant);
        }
        catch (ArgumentException error)
        {
            throw new SampleException($"Invalid regular expression '{pattern}': {error.Message}", ExitCodes.UsageError);
        }
    }
}
