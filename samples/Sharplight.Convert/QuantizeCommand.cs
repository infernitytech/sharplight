using System.CommandLine;
using System.Text.RegularExpressions;
using Sharplight.Cpu;
using Sharplight.Import.Gguf;
using Sharplight.Package;
using Sharplight.Samples;
using Sharplight.Tensors;

namespace Sharplight.Convert;

/// <summary>
/// <c>quantize &lt;slm&gt; --type &lt;type&gt; [-o dst.slm]</c>: re-quantizes a package's product weights and embedding tables
/// (<see cref="PackageQuantizer"/>), in place or into a new package; <c>--mix q4_k_m</c> picks per-weight types as llama-quantize's file
/// types do, <c>--imatrix</c> takes a llama.cpp importance matrix.
/// </summary>
internal sealed class QuantizeCommand
{
    private const string Encodable = "f32, f16, bf16, q8_0, q6_k, q5_k, q5_1, q5_0, q4_k, q4_1, q4_0, q3_k, q2_k, iq4_nl, iq4_xs, f8e4m3_b32";

    private readonly Argument<string> _package = PackageArgument.Create();

    private readonly Option<string> _type = new("--type", "-t")
    {
        Description = $"Target weight type: {Encodable}. Every converted weight gets it (as llama-quantize --pure); see --mix for llama.cpp's mixes.",
        HelpName = "type",
    };

    private readonly Option<string?> _mix = new("--mix", "-m")
    {
        Description = "A llama.cpp quantization mix instead of one type: "
            + string.Join(", ", QuantizationMix.All.Select(m => m.Name))
            + " (llama-quantize's file types: e.g. q4_k_m keeps the head and half the value / down projections at q6_k).",
        HelpName = "mix",
    };

    private readonly Option<string?> _imatrix = new("--imatrix")
    {
        Description = "A llama.cpp importance matrix (llama-imatrix output, GGUF or legacy .dat): covered weights are encoded with ggml's "
            + "importance-weighted quantizers, as llama-quantize --imatrix does.",
        HelpName = "file",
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
        command.Options.Add(_mix);
        command.Options.Add(_imatrix);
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
        var mixName = parseResult.GetValue(_mix);
        var typeName = parseResult.GetValue(_type);
        if ((mixName is null) == (typeName is null))
        {
            throw new SampleException("Give either --type or --mix.", ExitCodes.UsageError);
        }

        var mix = mixName is null ? null : QuantizationMix.TryGet(mixName)
            ?? throw new SampleException($"Unknown mix '{mixName}'; supported: {string.Join(", ", QuantizationMix.All.Select(m => m.Name))}.", ExitCodes.UsageError);
        var options = new PackageQuantizeOptions
        {
            Type = mix?.DefaultType ?? ParseType(typeName!),
            Mix = mix,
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

        if (parseResult.GetValue(_imatrix) is { } imatrixPath)
        {
            options.Importance = LoadImportance(imatrixPath, path, output);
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

    private static IReadOnlyDictionary<string, float[]> LoadImportance(string imatrixPath, string packagePath, TextWriter output)
    {
        if (!File.Exists(imatrixPath))
        {
            throw new SampleException($"Importance matrix '{imatrixPath}' not found.", ExitCodes.UsageError);
        }

        IReadOnlyDictionary<string, float[]> matrix;
        try
        {
            matrix = GgufImportanceMatrix.Load(imatrixPath);
        }
        catch (InvalidDataException error)
        {
            throw new SampleException(error.Message, ExitCodes.UsageError);
        }

        IReadOnlyList<string> names = [.. ModelPackageReader.Open(packagePath).Weights.Select(w => w.Name)];

        var (byWeight, unmatched) = GgufImportanceMatrix.ForWeights(matrix, names);
        output.WriteLine($"Importance matrix {Path.GetFileName(imatrixPath)}: {matrix.Count} entries, {byWeight.Count} weights covered"
            + (unmatched.Count > 0 ? $", {unmatched.Count} entries match no weight (e.g. {unmatched[0]})." : "."));
        return byWeight;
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
