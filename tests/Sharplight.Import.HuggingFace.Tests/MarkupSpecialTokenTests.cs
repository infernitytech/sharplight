using Sharplight.Tokenizers;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// DeepSeek-OCR's tokenizer.json declares <c>&lt;td&gt;</c> / <c>&lt;/td&gt;</c> / <c>&lt;tr&gt;</c> / <c>&lt;/tr&gt;</c> (128821-128824) special added tokens, so a decode
/// that hides special tokens glued every table's cells together ("Viereth-Trunstadt1925380.699"). <see cref="SpecialTokenSets.Markup"/> finds exactly those
/// four (not <c>&lt;image&gt;</c>, <c>&lt;|ref|&gt;</c> or the sentence markers), and the chat outputs keep them (#2181).
/// </summary>
public sealed class MarkupSpecialTokenTests
{
    [Theory]
    [InlineData("DeepSeek-OCR")]
    [InlineData("tiny-random-deepseek-ocr")]
    public void DeepSeekOcrTableTagsAreMarkup(string folder)
    {
        var dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", folder);
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "tokenizer.json")), $"{dir} not present");
        using var config = HfConfig.Parse(File.Exists(Path.Combine(dir, "config.json")) ? File.ReadAllText(Path.Combine(dir, "config.json")) : "{}", dir);
        var md = new Dictionary<string, object>(StringComparer.Ordinal);
        HfTokenizerTranslator.AddTo(md, dir, config);
        var tokenizer = TokenizerFactory.Create(TokenizerData.FromMetadata(md));

        var markup = SpecialTokenSets.Markup(tokenizer);
        Assert.Equal(["<td>", "</td>", "<tr>", "</tr>"], markup.Order().Select(tokenizer.TokenString));
        Assert.All(markup, id => Assert.True(tokenizer.IsSpecial(id)));

        var ids = tokenizer.Encode("<tr><td>Viereth-Trunstadt</td><td>1925</td></tr>", addSpecial: false, parseSpecial: true);
        Assert.Equal("Viereth-Trunstadt1925", tokenizer.Decode(ids, skipSpecial: true));
        var decoder = new StreamingDecoder(tokenizer, skipSpecial: true, keepSpecial: markup);
        Assert.Equal("<tr><td>Viereth-Trunstadt</td><td>1925</td></tr>", decoder.Push(ids) + decoder.Flush());
    }
}
