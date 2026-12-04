using Sharplight.Models;
using Xunit;

namespace Sharplight.Tokenizers.Tests;

/// <summary>
/// Added tokens with Hugging Face's <c>lstrip</c> / <c>rstrip</c> (#1224, <see cref="TokenizerData.LstripIds"/> / <see cref="TokenizerData.RstripIds"/>):
/// the whitespace next to the token goes into the token, in the byte-level BPE partition and in the shared <see cref="SpecialTokens"/> splitter.
/// Tokens with <c>single_word</c> (#1226, <see cref="TokenizerData.SingleWordIds"/>) only match where no letter, digit or '_' touches them.
/// </summary>
public class AddedTokenStripTests
{
    [Fact]
    public void ByteLevelBpeLstripTakesTheSpaceBeforeTheToken()
    {
        var plain = TokenizerFactory.Create(TestData.Tiny());
        int u = plain.TokenId("<usr>")!.Value;
        int[] kept = plain.Encode("hello <usr>", addSpecial: false);
        Assert.Equal(["hello", "Ġ", "<usr>"], kept.Select(i => plain.TokenString(i)));

        var stripping = TokenizerFactory.Create(TestData.Tiny() with { LstripIds = [u] });
        Assert.Equal(["hello", "<usr>"], stripping.Encode("hello  \t<usr>", addSpecial: false).Select(i => stripping.TokenString(i)));
        // only the left side: the space after the token stays
        Assert.Equal(["<usr>", "Ġworld"], stripping.Encode("<usr> world", addSpecial: false).Select(i => stripping.TokenString(i)));
    }

    [Fact]
    public void ByteLevelBpeRstripTakesTheSpaceAfterTheToken()
    {
        var t0 = TokenizerFactory.Create(TestData.Tiny());
        int u = t0.TokenId("<usr>")!.Value;
        var t = TokenizerFactory.Create(TestData.Tiny() with { RstripIds = [u] });
        Assert.Equal([.. t0.Encode("hello ", addSpecial: false), u, .. t0.Encode("world", addSpecial: false)], t.Encode("hello <usr>  world", addSpecial: false));
        Assert.Equal(["<usr>"], t.Encode("<usr> \n", addSpecial: false).Select(i => t.TokenString(i)));
    }

    [Fact]
    public void SpecialTokensSplitterStripsBothSides()
    {
        string[] tokens = ["a", "[M]", "[C]"];
        TokenType Type(int i) => i == 0 ? TokenType.Normal : TokenType.Control;
        var splitter = new SpecialTokens(tokens, Type, lstripIds: [1], rstripIds: [2]);
        // [M] takes the spaces on its left, [C] those on its right; the space between them belongs to neither
        Assert.Equal([("x", -1), ("", 1), (" ", -1), ("", 2), ("y ", -1)], splitter.Split("x  [M] [C]  y ", parseSpecial: true));
        Assert.Equal([("", 1), ("", 2)], splitter.Split(" [M][C]\n", parseSpecial: true));
        // without the flags the whitespace stays in the text fragments
        var plain = new SpecialTokens(tokens, Type);
        Assert.Equal([("x  ", -1), ("", 1), (" ", -1), ("", 2), ("  y ", -1)], plain.Split("x  [M] [C]  y ", parseSpecial: true));
    }

    [Fact]
    public void StripIdsRoundTripThroughMetadataAndJson()
    {
        var md = new Dictionary<string, object>
        {
            [CanonicalKeys.TokenizerTokens] = new[] { "a", "b" },
            [CanonicalKeys.TokenizerLstripIds] = new[] { 1 },
            [CanonicalKeys.TokenizerRstripIds] = new[] { 0, 1 },
        };
        var data = TokenizerData.FromMetadata(md);
        Assert.Equal([1], data.LstripIds!);
        Assert.Equal([0, 1], data.RstripIds!);
        var back = TokenizerData.FromJson(data.ToJson());
        Assert.Equal([1], back.LstripIds!);
        Assert.Equal([0, 1], back.RstripIds!);
    }

    [Fact]
    public void SpecialTokensSplitterSingleWordNeedsWordBoundaries()
    {
        string[] tokens = ["a", "ab", "[X]"];
        TokenType Type(int i) => i switch { 0 => TokenType.Normal, 1 => TokenType.UserDefined, _ => TokenType.Control };
        var splitter = new SpecialTokens(tokens, Type, lstripIds: [2], singleWordIds: [1, 2]);
        Assert.Equal([("", 1)], splitter.Split("ab", parseSpecial: true));
        foreach (string inside in (string[])["xab", "abx", "_ab", "ab_", "1ab", "éab", "abab", "x  [X]y"])
        {
            Assert.Equal([(inside, -1)], splitter.Split(inside, parseSpecial: true));
        }

        Assert.Equal([("-", -1), ("", 1), ("-", -1)], splitter.Split("-ab-", parseSpecial: true));
        // a rejected match does not hide a later one
        Assert.Equal([("abx ", -1), ("", 1)], splitter.Split("abx ab", parseSpecial: true));
        // the boundary is checked on the match itself, lstrip then takes the space
        Assert.Equal([("x", -1), ("", 2)], splitter.Split("x [X]", parseSpecial: true));
        // [X] (longer, first) fails after 'b'; ab still matches before '['
        Assert.Equal([("", 1), ("[X]", -1)], splitter.Split("ab[X]", parseSpecial: true));
    }

    [Fact]
    public void ByteLevelBpeSingleWordNeedsWordBoundaries()
    {
        var plain = TokenizerFactory.Create(TestData.Tiny());
        int u = plain.TokenId("<usr>")!.Value;
        var t = TokenizerFactory.Create(TestData.Tiny() with { SingleWordIds = [u] });
        Assert.DoesNotContain(u, t.Encode("hello<usr>", addSpecial: false));
        Assert.DoesNotContain(u, t.Encode("<usr>world", addSpecial: false));
        Assert.Equal(plain.Encode("hello <usr>, world", addSpecial: false), t.Encode("hello <usr>, world", addSpecial: false));
        // the first <usr> touches "world", the second stands alone
        int[] ids = t.Encode("<usr>world <usr>", addSpecial: false);
        Assert.Single(ids, id => id == u);
        Assert.Equal(u, ids[^1]);
        Assert.Contains(u, plain.Encode("hello<usr>", addSpecial: false));
    }

    [Fact]
    public void SingleWordIdsRoundTripThroughMetadataAndJson()
    {
        var md = new Dictionary<string, object>
        {
            [CanonicalKeys.TokenizerTokens] = new[] { "a", "b" },
            [CanonicalKeys.TokenizerSingleWordIds] = new[] { 1 },
        };
        var data = TokenizerData.FromMetadata(md);
        Assert.Equal([1], data.SingleWordIds!);
        Assert.Equal([1], TokenizerData.FromJson(data.ToJson()).SingleWordIds!);
    }
}
