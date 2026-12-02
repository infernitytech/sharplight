using Sharplight.Models;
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
        Assert.Equal(["text", "formula", "table"], recognizer.Tasks);
        var image = new ImageInput(4, 2, new byte[4 * 2 * 3]);

        var request = recognizer.ToChatRequest(image, new TextRecognitionOptions { MaxTokens = 700 });
        var turn = Assert.Single(request.Messages);
        Assert.Equal("user", turn.Role);
        Assert.Equal(2, turn.Parts!.Count);
        Assert.NotNull(turn.Parts[0].Image);
        Assert.Equal("Text Recognition:", turn.Parts[1].Text);
        Assert.True(request.Sampling.Greedy);
        Assert.Equal(700, request.MaxTokens);

        Assert.Equal("Table Recognition:", recognizer.ToChatRequest(image, new TextRecognitionOptions { Task = "table" }).Messages[0].Parts![1].Text);
        Assert.Throws<ArgumentException>(() => recognizer.ToChatRequest(image, new TextRecognitionOptions { Task = "caption" }));
    }
}
