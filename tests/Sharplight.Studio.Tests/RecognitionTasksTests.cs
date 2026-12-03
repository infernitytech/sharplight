using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Studio.Tests;

/// <summary>Decoder-only OCR models in Studio (#803): their recognition tasks and the chat request a recognition becomes.</summary>
public sealed class RecognitionTasksTests
{
    private static readonly Dictionary<string, object> s_glmOcr = new()
    {
        [CanonicalKeys.RecognitionTasks] = new[] { "text=Text Recognition:", "formula=Formula Recognition:", "table=Table Recognition:" },
    };

    [Fact]
    public void Read_ListsTheTasksInTheModelsOrder()
    {
        var tasks = RecognitionTasks.Read(s_glmOcr);
        Assert.Equal(["text", "formula", "table"], tasks.Select(task => task.Key));
        Assert.Equal("Formula Recognition:", tasks[1].Value);
        Assert.Empty(RecognitionTasks.Read(new Dictionary<string, object>()));
        // GOT-OCR's prompts keep their spaces.
        var got = RecognitionTasks.Read(new Dictionary<string, object> { [CanonicalKeys.RecognitionTasks] = new[] { "text= OCR: ", "format= OCR with format: " } });
        Assert.Equal(" OCR with format: ", got[1].Value);
    }

    [Fact]
    public void Recognizes_NeedsAVisionTowerAndTheMultimodalDecodeGraph()
    {
        var graphs = new HashSet<string> { WellKnown.DecodeGraph, WellKnown.DecodeMultimodalGraph, WellKnown.VisionEncodeGraph };
        Assert.True(RecognitionTasks.Recognizes(graphs, s_glmOcr));
        Assert.False(RecognitionTasks.Recognizes(new HashSet<string> { WellKnown.DecodeGraph }, s_glmOcr));
        Assert.False(RecognitionTasks.Recognizes(graphs, new Dictionary<string, object>()));
    }

    [Fact]
    public void ChatRequest_IsTheImageAndTheTasksPrompt_Greedy()
    {
        using var recognizer = new EngineChatTextRecognizer(null!, RecognitionTasks.Read(s_glmOcr), new TaskClientMetadata(ModelKinds.TextGeneration, "glm-ocr", "glm4v"));
        Assert.Equal(["text", "formula", "table"], recognizer.Modes);
        var image = new ImageInput(4, 2, new byte[4 * 2 * 3]);

        var request = recognizer.ToChatRequest(image, new TextRecognitionOptions { MaxTokens = 700 });
        var turn = Assert.Single(request.Messages);
        Assert.Equal("user", turn.Role);
        Assert.Equal(2, turn.Parts!.Count);
        Assert.NotNull(turn.Parts[0].Image);
        Assert.Equal("Text Recognition:", turn.Parts[1].Text);
        Assert.True(request.Sampling.IsGreedy);
        Assert.Equal(700, request.MaxTokens);

        Assert.Equal("Table Recognition:", recognizer.ToChatRequest(image, new TextRecognitionOptions { Mode = "table" }).Messages[0].Parts![1].Text);
        Assert.Throws<ArgumentException>(() => recognizer.ToChatRequest(image, new TextRecognitionOptions { Mode = "caption" }));
    }

    /// <summary>
    /// #858: checkpoint folders of GLM-OCR and GOT-OCR 2.0 read text from images before they are loaded (by their config.json model type), with the
    /// tasks the importer writes; other folders don't.
    /// </summary>
    [Theory]
    [InlineData("glm_ocr", new[] { "text", "formula", "table" })]
    [InlineData("got_ocr2", new[] { "text", "format" })]
    [InlineData("glm4v", new string[0])]
    [InlineData("glm_ocr_text", new string[0])]
    public void Inspect_MarksOcrCheckpointFoldersBeforeLoad(string modelType, string[] tasks)
    {
        string folder = Path.Combine(Path.GetTempPath(), "sl-ocr-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            File.WriteAllText(Path.Combine(folder, "config.json"), $$"""{"model_type": "{{modelType}}", "architectures": ["X"]}""");
            var inspected = ModelInspector.Inspect(folder);
            Assert.Equal(ModelKinds.TextGeneration, inspected.Kind);
            Assert.Equal(tasks, inspected.RecognitionTasks);
            Assert.Equal(tasks.Length > 0, inspected.Capabilities.HasFlag(ModelCapabilities.TextRecognition));
            Assert.Equal(tasks.Length > 0, inspected.Capabilities.HasFlag(ModelCapabilities.Vision));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    /// <summary>
    /// #969: a GLM-OCR GGUF (ggml-org/GLM-OCR-GGUF: <c>glm4</c> with M-RoPE sections, "OCR" in its name) reads text from images before load when its <c>glm4v</c>
    /// mmproj is beside it; without the projector, or as another <c>glm4</c> file, it doesn't.
    /// </summary>
    [Theory]
    [InlineData("GLM-OCR-Q8_0.gguf", true, new[] { "text", "formula", "table" })]
    [InlineData("GLM-OCR-Q8_0.gguf", false, new string[0])]
    [InlineData("GLM-4.1V-9B-Thinking-Q8_0.gguf", true, new string[0])]
    public void Inspect_MarksGlmOcrGgufsWithTheirProjectorBeforeLoad(string name, bool projector, string[] tasks)
    {
        string folder = Path.Combine(Path.GetTempPath(), "sl-ocr-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            string text = Path.Combine(folder, name);
            new Sharplight.Import.Gguf.GgufWriter().AddMetadata("general.architecture", "glm4").AddMetadata("glm4.block_count", 17u)
                .AddMetadata("glm4.rope.dimension_sections", new[] { 16, 24, 24, 0 }).AddTensor("w", Sharplight.Tensors.DataType.F32, new byte[16], 4).Write(text);
            if (projector)
            {
                new Sharplight.Import.Gguf.GgufWriter().AddMetadata("general.architecture", "clip").AddMetadata("clip.projector_type", "glm4v")
                    .AddTensor("w", Sharplight.Tensors.DataType.F32, new byte[16], 4).Write(Path.Combine(folder, "mmproj-" + name));
            }

            var inspected = ModelInspector.Inspect(text);
            Assert.Equal(ModelKinds.TextGeneration, inspected.Kind);
            Assert.Equal(tasks, inspected.RecognitionTasks);
            Assert.Equal(tasks.Length > 0, inspected.Capabilities.HasFlag(ModelCapabilities.TextRecognition));
            Assert.Equal(tasks.Length > 0, inspected.Capabilities.HasFlag(ModelCapabilities.Vision));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    /// <summary>#858: a registered (sleeping) chat model knows the library's tasks before its first load; only with the text recognition flag.</summary>
    [Fact]
    public void EngineModel_KnowsTheLibrarysTasksBeforeLoad()
    {
        using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        var device = new ComputeDeviceOption("cpu", "CPU", "CPU", false, 0, []);
        var request = new ModelLoadRequest("glm-ocr", "/models/glm-ocr", new LoadSettings(), [], Capabilities: ModelCapabilities.Vision | ModelCapabilities.TextRecognition,
            RecognitionTasks: ["text", "formula", "table"]);
        var model = new EngineLoadedModel(request, device, host, pinned: false, request.Capabilities, () => { });
        Assert.Equal(["text", "formula", "table"], model.RecognitionTasks);
        Assert.True(model.Capabilities.HasFlag(ModelCapabilities.TextRecognition));

        var plain = new EngineLoadedModel(request with { Capabilities = ModelCapabilities.None }, device, host, pinned: false, ModelCapabilities.None, () => { });
        Assert.Empty(plain.RecognitionTasks);
    }
}
