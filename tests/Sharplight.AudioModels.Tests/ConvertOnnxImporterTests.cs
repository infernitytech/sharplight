using Sharplight.Convert;
using Sharplight.Samples;

namespace Sharplight.AudioModels.Tests;

/// <summary>
/// <c>sharplight-convert convert</c> on an <c>.onnx</c> file without <c>--shape</c> picks the model family's own importer over the generic
/// ONNX importer (issue #1498: Silero VAD's dynamic sequence dimension failed the generic import).
/// </summary>
public class ConvertOnnxImporterTests
{
    private const string Model = "silero-vad/silero_vad_16k_op15.onnx";

    [Fact]
    public void Silero_vad_onnx_converts_through_its_own_importer()
    {
        string source = AudioModels.Model(Model);
        AudioModels.Require(source);
        string directory = Directory.CreateTempSubdirectory("sharplight-convert-silero-").FullName;
        try
        {
            string package = Path.Combine(directory, "silero.slm");
            var output = new StringWriter();
            using var runtime = new SampleRuntime();
            new ConvertRunner(runtime, output).Run(new ConvertSettings(source, package, Optimize: true, KvCacheType: null, ContextLength: 0,
                MmprojPath: null, InputShapes: new Dictionary<string, long[]>(), KeepArtifacts: true, PairedModels: false));

            Assert.True(File.Exists(package), output.ToString());
            Assert.Contains("from silero-vad", output.ToString(), StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void Shapes_on_a_non_onnx_source_are_rejected()
    {
        string directory = Directory.CreateTempSubdirectory("sharplight-convert-shape-").FullName;
        try
        {
            using var runtime = new SampleRuntime();
            var error = Assert.Throws<SampleException>(() => new ConvertRunner(runtime, TextWriter.Null).Run(new ConvertSettings(directory,
                Path.Combine(directory, "out.slm"), Optimize: true, KvCacheType: null, ContextLength: 0, MmprojPath: null,
                InputShapes: new Dictionary<string, long[]> { ["x"] = [-1, 3] }, KeepArtifacts: true, PairedModels: false)));
            Assert.Contains("--shape", error.Message, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
