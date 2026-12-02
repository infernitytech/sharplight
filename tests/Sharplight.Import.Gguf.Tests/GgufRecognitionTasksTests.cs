using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;
using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary>#969: GLM-OCR among <c>glm4</c> GGUFs (ggml-org/GLM-OCR-GGUF) gets its recognition tasks and finds its <c>glm4v</c> mmproj beside it.</summary>
public sealed class GgufRecognitionTasksTests : IDisposable
{
    private readonly string _folder = Path.Combine(Path.GetTempPath(), "sl-glmocr-" + Guid.NewGuid().ToString("N"));

    public GgufRecognitionTasksTests() => Directory.CreateDirectory(_folder);

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    /// <summary>A header-sized text GGUF: <c>glm4</c>, with M-RoPE sections unless <paramref name="mrope"/> is false.</summary>
    private string Text(string name, string? generalName = null, bool mrope = true, string architecture = "glm4")
    {
        var writer = new GgufWriter().AddMetadata("general.architecture", architecture);
        if (generalName is not null)
        {
            writer.AddMetadata("general.name", generalName);
        }

        writer.AddMetadata($"{architecture}.block_count", 17u);
        if (mrope)
        {
            writer.AddMetadata($"{architecture}.rope.dimension_sections", new[] { 16, 24, 24, 0 });
        }

        string path = Path.Combine(_folder, name);
        writer.AddTensor("w", DataType.F32, new byte[16], 4).Write(path);
        return path;
    }

    private string Projector(string name, string type)
    {
        string path = Path.Combine(_folder, name);
        new GgufWriter().AddMetadata("general.architecture", "clip").AddMetadata("clip.projector_type", type)
            .AddTensor("w", DataType.F32, new byte[16], 4).Write(path);
        return path;
    }

    [Fact]
    public void GlmOcrFileWithItsProjector_HasTheTasksAndFindsTheTower()
    {
        string text = Text("GLM-OCR-Q8_0.gguf");
        Projector("mmproj-other-qwen2vl.gguf", "qwen2vl_merger");
        string tower = Projector("mmproj-GLM-OCR-Q8_0.gguf", GgufRecognitionTasks.GlmOcrProjectorType);

        Assert.Equal(OcrRecognitionTasks.GlmOcr, GgufRecognitionTasks.ForFile(text));
        Assert.Equal(tower, new GgufImporter().FindCompanions(text)[AuxiliaryRoles.Mmproj]);
        Assert.Equal(OcrRecognitionTasks.GlmOcr, GgufRecognitionTasks.ForMetadata(text, GgufImporter.ReadMetadataPrefix(text)));
    }

    [Fact]
    public void GlmOcrFileWithoutTower_WritesTasksButReadsNoImages()
    {
        string text = Text("GLM-OCR-f16.gguf");
        Assert.Empty(GgufRecognitionTasks.ForFile(text));
        Assert.False(new GgufImporter().FindCompanions(text).ContainsKey(AuxiliaryRoles.Mmproj));
        // The importer still writes them (as for HF glm_ocr_text); the recognizer factory also needs the tower.
        Assert.Equal(OcrRecognitionTasks.GlmOcr, GgufRecognitionTasks.ForMetadata(text, GgufImporter.ReadMetadataPrefix(text)));
    }

    [Theory]
    [InlineData("model-q8_0.gguf", "GLM OCR", true, true)]        // general.name says it
    [InlineData("model-q8_0.gguf", null, true, false)]            // nothing says OCR
    [InlineData("GLM-4.1V-9B-Thinking-Q8_0.gguf", null, true, false)]
    [InlineData("glm-4-ocr-finetune.gguf", null, false, false)]   // a GLM-4 text model without M-RoPE has no GLM-OCR tower
    public void OnlyGlmOcrTextFilesAreRecognizers(string name, string? generalName, bool mrope, bool recognizer)
    {
        string text = Text(name, generalName, mrope);
        string tower = Projector("mmproj-" + name, GgufRecognitionTasks.GlmOcrProjectorType);
        Assert.Equal(recognizer, GgufRecognitionTasks.ForFile(text).Count > 0);
        Assert.Equal(recognizer ? tower : null, new GgufImporter().FindCompanions(text).GetValueOrDefault(AuxiliaryRoles.Mmproj));
    }

    [Fact]
    public void OtherArchitecturesAndMissingFiles_HaveNoTasks()
    {
        string text = Text("Qwen-OCR-Q8_0.gguf", architecture: "qwen2vl");
        Projector("mmproj-Qwen-OCR-Q8_0.gguf", GgufRecognitionTasks.GlmOcrProjectorType);
        Assert.Empty(GgufRecognitionTasks.ForFile(text));
        Assert.Empty(GgufRecognitionTasks.ForFile(Path.Combine(_folder, "missing-ocr.gguf")));
    }
}
