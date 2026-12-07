using System.Text;
using System.Text.Json;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.Vision.Tests;

/// <summary>
/// DeepSeek-OCR's real weights (<c>deepseek-ai/DeepSeek-OCR</c> in <c>~/models/hf/DeepSeek-OCR</c>) on a whole non-square page through the chat
/// layer, as the document parser asks (#2137), against the remote code (tools/deepseek-ocr-page-reference.py: CPU, float32, greedy;
/// Fixtures/deepseek-ocr-page.reference.json). Fixtures/deepseek-ocr-page.png is a 1275 × 1650 grayscale text page rendered with ImageMagick from
/// original text, which tiles into a 2 × 3 grid. The checkpoint ships no chat template; with the chat layer's <c>User: … Assistant:</c> fallback
/// the model answered such pages with "1. 2. 3. …" up to the token limit, with the remote code's plain prompt
/// (<see cref="Templating.PlainPromptTemplate"/>) the prompt is the reference's token for token and so is the answer: the page text for
/// <c>&lt;image&gt;\nFree OCR.</c>, and a few stray characters for the instruction before the image (<c>Free OCR.&lt;image&gt;</c>, which the
/// model does not read). Skipped without the checkpoint.
/// </summary>
public class DeepseekOcrPageTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/DeepSeek-OCR");

    [Theory]
    [InlineData("image_first")]
    [InlineData("text_first")]
    public async Task Whole_page_answers_like_the_remote_code(string order)
    {
        Assert.SkipUnless(ModelFiles.HasWeights(Dir), "DeepSeek-OCR is not available");
        var ct = TestContext.Current.CancellationToken;
        string fixtures = Path.Combine(AppContext.BaseDirectory, "Fixtures");
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(fixtures, "deepseek-ocr-page.reference.json")));
        var reference = doc.RootElement.GetProperty(order);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = Dir, Devices = [Env.Cpu()], ContextLength = 2048 }, cancellationToken: ct));
        using var engine = model.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 1, RgbImage = true });
        var service = new ModelService(engine);
        Assert.True(service.HasChatTemplate);
        var image = ChatPart.FromImage(new ImageData(File.ReadAllBytes(Path.Combine(fixtures, "deepseek-ocr-page.png")), "image/png", null));
        var text = ChatPart.FromText("Free OCR.");
        var request = new ChatRequest
        {
            Messages = [new ChatTurn("user", Parts: order == "image_first" ? [image, text] : [text, image])],
            MaxTokens = 400, Sampling = SamplingOptions.Greedy,
        };
        var answer = new StringBuilder();
        int? promptTokens = null;
        int? generated = null;
        string? finish = null;
        await foreach (var chunk in service.Submit(request, ct).ReadAllAsync(ct))
        {
            Assert.Null(chunk.Failure);
            answer.Append(chunk.Text);
            promptTokens = chunk.Usage?.PromptTokens ?? promptTokens;
            generated = chunk.Usage?.CompletionTokens ?? generated;
            finish = chunk.Finish?.ToString() ?? finish;
        }

        Console.Error.WriteLine($"{order}: {promptTokens} prompt, {generated} generated, {finish}\n{answer}");
        Assert.Equal(reference.GetProperty("prompt_tokens").GetInt32(), promptTokens);
        Assert.Equal("Stop", finish);
        Assert.Equal(reference.GetProperty("text").GetString(), answer.ToString());
    }
}
