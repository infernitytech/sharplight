using System.CommandLine;
using Sharplight.Import.Gguf;
using Sharplight.Package;
using Sharplight.Samples;

namespace Sharplight.Convert;

/// <summary>
/// <c>imatrix &lt;slm&gt; -f text.txt [-o imatrix.gguf] [--chunk 512] [--chunks N]</c>: llama-imatrix's importance matrix computed with the
/// engine on the CPU or a GPU (<see cref="ImportanceCalibration"/>), written in llama.cpp's GGUF imatrix format (<see cref="ImportanceMatrixFile.Save"/>),
/// which both <c>sharplight-convert quantize --imatrix</c> and llama-quantize read.
/// </summary>
/// <param name="runtime">The providers and loader.</param>
internal sealed class ImatrixCommand(SampleRuntime runtime)
{
    private readonly Argument<string> _package = PackageArgument.Create();

    private readonly Option<string> _file = new("-f", "--file")
    {
        Description = "Calibration text (plain UTF-8).",
        HelpName = "text.txt",
        Required = true,
    };

    private readonly Option<string> _output = new("-o", "--output")
    {
        Description = "The importance matrix to write (GGUF).",
        HelpName = "imatrix.gguf",
        DefaultValueFactory = _ => "imatrix.gguf",
    };

    private readonly Option<int> _chunk = CalibrationOptions.Chunk();
    private readonly Option<int> _chunks = CalibrationOptions.Chunks();
    private readonly Option<bool> _processOutput = CalibrationOptions.ProcessOutput();
    private readonly Option<int> _threads = CalibrationOptions.Threads(shortAlias: true);
    private readonly Option<string> _device = CalibrationOptions.Device();

    public Command Build()
    {
        var command = new Command("imatrix", "Computes an importance matrix as llama-imatrix does: the package's prompt pass runs on --device (default the CPU) over "
            + "chunks of the calibration text (each a fresh context, starting with BOS where the tokenizer adds one), and for every product weight "
            + "the squared activations of each input column are summed (per expert for expert banks). The output head and token embedding only "
            + "with --process-output. The result is a GGUF imatrix file for quantize --imatrix (or llama-quantize).");
        command.Arguments.Add(_package);
        command.Options.Add(_file);
        command.Options.Add(_output);
        command.Options.Add(_chunk);
        command.Options.Add(_chunks);
        command.Options.Add(_processOutput);
        command.Options.Add(_threads);
        command.Options.Add(_device);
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
        string text = parseResult.GetValue(_file)!;
        int chunk = parseResult.GetValue(_chunk);
        var (statistics, chunks) = ImportanceCalibration.Collect(runtime, path, text, chunk, parseResult.GetValue(_chunks),
            parseResult.GetValue(_processOutput), parseResult.GetValue(_threads), CalibrationOptions.DeviceOf(parseResult, _device), output, cancellationToken);
        string target = parseResult.GetValue(_output)!;
        var info = ModelPackageReader.Open(path);
        int written = ImportanceMatrixFile.Save(target, statistics.Entries.Values, [Path.GetFileName(text)], chunks, chunk, PackageArgument.SourceArchitecture(info),
            PackageArgument.SourceFusedTensors(info));
        output.WriteLine($"Saved {target}: {written} entries over {chunks} chunk(s).");
    }
}
