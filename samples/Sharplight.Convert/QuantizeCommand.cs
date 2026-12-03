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
/// (<see cref="PackageTools.Quantize"/>), in place or into a new package.
/// </summary>
/// <param name="runtime">The providers and loader (for <c>--calibrate</c>).</param>
internal sealed class QuantizeCommand(SampleRuntime runtime)
{
    private const string Encodable = "f32, f16, bf16, q8_0, q6_k, q5_k, q5_1, q5_0, q4_k, q4_1, q4_0, q3_k, q2_k, iq4_nl, iq4_xs, iq3_s, iq3_xxs, iq2_s, iq2_xs, iq2_xxs, iq1_m, iq1_s (iq2_xxs, iq2_xs, iq1_s only with --imatrix), f8e4m3_b32";

    private static readonly string s_mixes = string.Join(", ", QuantizationMix.All.Select(m => m.Name));

    private readonly Argument<string> _package = PackageArgument.Create();

    private readonly Option<string> _type = new("--type", "-t")
    {
        Description = $"Target weight type ({Encodable}; every converted weight gets it, as llama-quantize --pure) or a llama.cpp mix "
            + $"({s_mixes}; per-weight rules as llama-quantize without --pure).",
        HelpName = "type",
        Required = true,
    };

    private readonly Option<bool> _mix = new("--mix")
    {
        Description = "With a plain type that is also a llama.cpp file type (q4_0, q5_1, q6_k, q8_0, ...): apply llama.cpp's mix rules of that "
            + "file type (e.g. the output head at q6_k) instead of giving every weight the type.",
    };

    private readonly Option<string?> _imatrix = new("--imatrix")
    {
        Description = "Importance matrix (llama-imatrix output, GGUF or legacy .dat) for ggml's importance-weighted quantizers.",
        HelpName = "file",
    };

    private readonly Option<string?> _calibrate = new("--calibrate")
    {
        Description = "Compute the importance matrix from this calibration text first (as the imatrix command, on the CPU) and quantize with it.",
        HelpName = "text.txt",
    };

    private readonly Option<int> _chunk = CalibrationOptions.Chunk();
    private readonly Option<int> _chunks = CalibrationOptions.Chunks();
    private readonly Option<bool> _processOutput = CalibrationOptions.ProcessOutput();
    private readonly Option<int> _threads = CalibrationOptions.Threads(shortAlias: false);
    private readonly Option<string> _device = CalibrationOptions.Device();

    private readonly Option<string?> _outputType = new("--output-tensor-type")
    {
        Description = "With a mix: the type of the output head (and of a tied embedding table).",
        HelpName = "type",
    };

    private readonly Option<string?> _embeddingType = new("--token-embedding-type")
    {
        Description = "With a mix: the type of an untied token embedding table.",
        HelpName = "type",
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

    private readonly Option<string?> _sourceArch = new("--source-arch")
    {
        Description = "The source architecture for llama.cpp's per-architecture rules (GGUF general.architecture or Hugging Face model_type, "
            + "e.g. glm5-next, raon1, muse-spark), replacing the package's own; packages converted before it was stored need it.",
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
            + "into the target type with ggml's quantizers (the reference ones, or the importance-weighted ones with --imatrix); a llama.cpp mix "
            + "such as Q4_K_M chooses per weight as llama-quantize does. K-quant targets fall back to q5_0 / q5_1 / q8_0 / q4_0 (iq types to iq4_nl) for rows that are "
            + "not multiples of 256. Weights converted to iq1 / iq2 / iq3_xxs need importance data, as in llama-quantize. MoE routers, "
            + "norms, biases and other weights keep their type. Graphs, description and attachments are kept.");
        command.Arguments.Add(_package);
        command.Options.Add(_type);
        command.Options.Add(_output);
        command.Options.Add(_mix);
        command.Options.Add(_imatrix);
        command.Options.Add(_calibrate);
        command.Options.Add(_chunk);
        command.Options.Add(_chunks);
        command.Options.Add(_processOutput);
        command.Options.Add(_threads);
        command.Options.Add(_device);
        command.Options.Add(_outputType);
        command.Options.Add(_embeddingType);
        command.Options.Add(_tensorType);
        command.Options.Add(_keep);
        command.Options.Add(_noEmbeddings);
        command.Options.Add(_allowUpcast);
        command.Options.Add(_sourceArch);
        command.Options.Add(_keepArtifacts);
        command.Options.Add(_dryRun);
        command.Options.Add(_list);
        command.SetAction(CommandRunner.Guard((parseResult, cancellationToken) =>
        {
            Run(parseResult, Console.Out, cancellationToken);
            return Task.FromResult(ExitCodes.Success);
        }));
        return command;
    }

    private void Run(ParseResult parseResult, TextWriter output, CancellationToken cancellationToken)
    {
        var path = PackageArgument.Require(parseResult.GetValue(_package)!);
        string typeName = parseResult.GetValue(_type)!;
        var mix = DataType.TryGet(typeName.Trim().ToLowerInvariant()) is null || parseResult.GetValue(_mix) ? QuantizationMix.TryGet(typeName) : null;
        if (mix is null && parseResult.GetValue(_mix))
        {
            throw new SampleException($"'{typeName}' is not a llama.cpp file type; mixes: {s_mixes}.", ExitCodes.UsageError);
        }

        var options = new PackageQuantizeOptions
        {
            Type = mix?.Type ?? ParseType(typeName),
            Mix = mix,
            OutputType = parseResult.GetValue(_outputType) is { } outputType ? ParseType(outputType) : null,
            TokenEmbeddingType = parseResult.GetValue(_embeddingType) is { } embeddingType ? ParseType(embeddingType) : null,
            Requantizer = CpuWeightRequantizer.Instance,
            IncludeEmbeddings = !parseResult.GetValue(_noEmbeddings),
            AllowUpcast = parseResult.GetValue(_allowUpcast),
            SourceArchitecture = parseResult.GetValue(_sourceArch),
            KeepArtifacts = parseResult.GetValue(_keepArtifacts),
            DryRun = parseResult.GetValue(_dryRun),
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

        if (parseResult.GetValue(_imatrix) is { } imatrix)
        {
            if (parseResult.GetValue(_calibrate) is not null)
            {
                throw new SampleException("--imatrix and --calibrate exclude each other.", ExitCodes.UsageError);
            }

            options.Importance = LoadImportance(imatrix, path, parseResult.GetValue(_sourceArch), output);
        }
        else if (parseResult.GetValue(_calibrate) is { } text)
        {
            var (statistics, _) = ImportanceCalibration.Collect(runtime, path, text, parseResult.GetValue(_chunk), parseResult.GetValue(_chunks),
                parseResult.GetValue(_processOutput), parseResult.GetValue(_threads), CalibrationOptions.DeviceOf(parseResult, _device), output, cancellationToken);
            options.Importance = statistics.Entries.Values.Where(e => e.Counts.Any(c => c > 0)).ToDictionary(e => e.Weight, e => e.Importance(), StringComparer.Ordinal);
            output.WriteLine($"Importance matrix: {options.Importance.Count} entries from the calibration pass.");
        }

        var result = runtime.Packages.Quantize(path, parseResult.GetValue(_output), options, new PackageMessages(output.WriteLine));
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

    /// <summary>The imatrix file's entries under the package's weight names.</summary>
    private static IReadOnlyDictionary<string, float[]> LoadImportance(string imatrix, string package, string? sourceArchitecture, TextWriter output)
    {
        if (!File.Exists(imatrix))
        {
            throw new SampleException($"Importance matrix '{imatrix}' not found.", ExitCodes.UsageError);
        }

        IReadOnlyDictionary<string, float[]> values;
        try
        {
            values = ImportanceMatrixFile.Load(imatrix);
        }
        catch (Exception error) when (error is InvalidDataException or EndOfStreamException)
        {
            throw new SampleException($"Cannot read the importance matrix '{imatrix}': {error.Message}", ExitCodes.UsageError);
        }

        var info = ModelPackage.Inspect(package);
        var mappedMapping = ImportanceMatrixFile.ToCanonical(values, info.Weights.Select(w => w.Name), sourceArchitecture ?? PackageArgument.SourceArchitecture(info), PackageArgument.SourceFusedTensors(info));
        var mapped = mappedMapping.Canonical;
        var unmapped = mappedMapping.Unmapped;
        output.WriteLine($"Importance matrix: {values.Count} entries.");
        if (unmapped.Count > 0)
        {
            output.WriteLine($"  {unmapped.Count} with no canonical name (ignored): {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}");
        }

        return mapped;
    }

    private static DataType ParseType(string name)
    {
        var type = DataType.TryGet(name.Trim().ToLowerInvariant());
        if (type is null || !CpuWeightRequantizer.Instance.CanEncode(type))
        {
            throw new SampleException($"Cannot quantize to '{name}'; supported: {Encodable}, or a mix: {s_mixes}.", ExitCodes.UsageError);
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
