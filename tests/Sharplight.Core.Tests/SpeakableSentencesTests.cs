using Xunit;
using Sharplight.Speech;

namespace Sharplight.Core.Tests;

/// <summary><see cref="SpeakableSentences"/>: streamed Markdown answers cut into speakable sentences (#998).</summary>
public sealed class SpeakableSentencesTests
{
    private static List<string> Feed(string text, int pieceLength, int minChars = 12)
    {
        var splitter = new SpeakableSentences(minChars);
        var result = new List<string>();
        for (int i = 0; i < text.Length; i += pieceLength)
        {
            result.AddRange(splitter.Append(text.Substring(i, Math.Min(pieceLength, text.Length - i))));
        }

        if (splitter.Flush() is { } rest)
        {
            result.Add(rest);
        }

        return result;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(1000)]
    public void Sentences_are_cut_whatever_the_pieces(int pieceLength)
    {
        Assert.Equal(["First sentence here.", "Is this the second one?", "Yes! The end"],
            Feed("First sentence here. Is this the second one? Yes! The end", pieceLength, minChars: 6));
    }

    [Fact]
    public void Short_sentences_join_the_next_and_decimals_do_not_cut()
    {
        Assert.Equal(["Hi. Pi is 3.14 roughly.", "Done."], Feed("Hi. Pi is 3.14 roughly. Done.", 2));
    }

    [Fact]
    public void Code_fences_are_never_cut_and_not_spoken()
    {
        string text = "Run this code now:\n\n```py\nprint(1). print(2).\n\nx = 1\n```\n\nThat prints **two** lines.";
        Assert.Equal(["Run this code now:", "That prints two lines."], Feed(text, 1));
    }

    [Fact]
    public void Paragraphs_and_cjk_marks_end_pieces()
    {
        Assert.Equal(["Title", "这是第一个句子，很长很长很长。", "第二句"], Feed("# Title\n\n这是第一个句子，很长很长很长。第二句", 1));
    }
}
