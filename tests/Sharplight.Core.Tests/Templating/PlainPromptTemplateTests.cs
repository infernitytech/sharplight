using Xunit;

namespace Sharplight.Templating.Tests;

/// <summary>
/// The plain prompt of DeepSeek-OCR's remote code (<see cref="PlainPromptTemplate"/>, #2137): no roles, the image token and a newline where the
/// image part is, each message stripped.
/// </summary>
public sealed class PlainPromptTemplateTests
{
    private static readonly ChatTemplate Template = new(PlainPromptTemplate.For("<image>"), "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>");

    [Fact]
    public void Image_first_is_the_reference_format()
    {
        var text = Template.Render([new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("<|grounding|>Convert the document to markdown. ")])], addGenerationPrompt: true);
        Assert.Equal("<image>\n<|grounding|>Convert the document to markdown.", text);
    }

    [Fact]
    public void Parts_keep_their_order()
    {
        var text = Template.Render([new ChatMessage("user", Parts: [ChatContentPart.FromText("Free OCR. "), ChatContentPart.Image()])], addGenerationPrompt: true);
        Assert.Equal("Free OCR. <image>", text);
    }

    [Fact]
    public void Messages_are_concatenated_without_roles()
    {
        var text = Template.Render(
            [new ChatMessage("system", " Be brief. "), new ChatMessage("user", "Hello"), new ChatMessage("assistant", "Hi"), new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("Free OCR.")])],
            addGenerationPrompt: true);
        Assert.Equal("Be brief.HelloHi<image>\nFree OCR.", text);
    }

    [Fact]
    public void Takes_image_parts()
        => Assert.True(Template.TakesImageParts);
}
