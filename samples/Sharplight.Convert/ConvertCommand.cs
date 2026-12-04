using System.CommandLine;
using System.CommandLine.Parsing;
using Sharplight.Samples;
using Sharplight.Tensors;

namespace Sharplight.Convert;

/// <summary><c>convert &lt;src&gt; &lt;dst.slm&gt;</c>: builds a model from any supported source and writes it as a package.</summary>
internal sealed class ConvertCommand
{
    private readonly SampleRuntime _runtime;

    private readonly Argument<string> _source = new("src")
    {
        Description = "Source model: a .gguf file, a Hugging Face checkpoint directory, an .onnx file or an .slm package.",
    };

    private readonly Argument<string> _destination = new("dst") { Description = "The package to write (.slm); replaced atomically." };

    private readonly Option<bool> _noOptimize = new("--no-optimize")
    {
        Description = "Store the graphs as built, without the device-independent graph optimization.",
    };

    private readonly Option<string?> _kvType = new("--kv-type")
    {
        Description = "KV cache element type built into LLM graphs: f16 (default), f32, q8_0 or q4_0. A package source keeps its own type unless this "
            + "is given; its graphs are then rebuilt from its stored weights and metadata.",
        HelpName = "type",
    };

    private readonly Option<int> _context = OptionFactory.Integer("--ctx", "Context length LLM graphs are built for (0 = the model's own).", 0, minimum: 0, helpName: "tokens");

    private readonly Option<string?> _mmproj = new("--mmproj")
    {
        Description = "Vision projector (GGUF mmproj) to build into the package with a GGUF language model.",
        HelpName = "file",
    };

    private readonly Option<string[]> _shapes = new("--shape")
    {
        HelpName = "NAME=DIMxDIM...",
        Description = "ONNX sources: full shape of an input with dynamic dimensions, e.g. pixel_values=-1x3x224x224 (a negative dimension is the batch axis, 0 an empty axis); opens the file with the generic ONNX importer (without it, a model family's own ONNX importer such as Silero VAD is picked when it matches). Repeatable.",
        DefaultValueFactory = _ => [],
    };

    private readonly Option<bool> _dropArtifacts = new("--drop-artifacts")
    {
        Description = ".slm sources: do not copy the source's precompiled artifact sets (by default they are kept; code entries are content addressed and stay valid).",
    };

    private readonly Option<bool> _noPaired = new("--no-paired")
    {
        Description = "Write only the model itself: without this, the separate models that belong to it (the talker and token2wav of a Qwen2.5-Omni folder, "
            + "the TTS and token2wav set beside a MiniCPM-o GGUF) are written beside the package as <dst name>.speech-generator.slm / .speech-decoder.slm, "
            + "so the package keeps its own voice.",
    };

    public ConvertCommand(SampleRuntime runtime)
    {
        _runtime = runtime;
        _kvType.AcceptOnlyFromAmong("f16", "f32", "q8_0", "q4_0");
        _shapes.Validators.Add(ValidateShapes);
    }

    public Command Build()
    {
        var command = new Command("convert", "Builds a model (GGUF, Hugging Face, ONNX or package) and writes it as a package; the artifact sets of a package source are kept.");
        command.Arguments.Add(_source);
        command.Arguments.Add(_destination);
        command.Options.Add(_noOptimize);
        command.Options.Add(_kvType);
        command.Options.Add(_context);
        command.Options.Add(_mmproj);
        command.Options.Add(_shapes);
        command.Options.Add(_dropArtifacts);
        command.Options.Add(_noPaired);
        command.SetAction(CommandRunner.Guard((parseResult, _) =>
        {
            new ConvertRunner(_runtime, Console.Out).Run(Read(parseResult));
            return Task.FromResult(ExitCodes.Success);
        }));
        return command;
    }

    private void ValidateShapes(OptionResult result)
    {
        foreach (var text in result.GetValueOrDefault<string[]>() ?? [])
        {
            if (!InputShapeParser.TryParse(text, out _, out _, out var error))
            {
                result.AddError(error!);
            }
        }
    }

    private ConvertSettings Read(ParseResult parseResult)
    {
        var shapes = new Dictionary<string, long[]>(StringComparer.Ordinal);
        foreach (var text in parseResult.GetValue(_shapes) ?? [])
        {
            InputShapeParser.TryParse(text, out var name, out var dimensions, out _);
            shapes[name] = dimensions;
        }

        return new ConvertSettings(
            parseResult.GetValue(_source)!,
            parseResult.GetValue(_destination)!,
            !parseResult.GetValue(_noOptimize),
            parseResult.GetValue(_kvType) is { } kvType ? DataType.Get(kvType) : null,
            parseResult.GetValue(_context),
            parseResult.GetValue(_mmproj),
            shapes,
            !parseResult.GetValue(_dropArtifacts),
            !parseResult.GetValue(_noPaired));
    }
}
