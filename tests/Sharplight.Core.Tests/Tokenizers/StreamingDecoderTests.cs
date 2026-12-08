using System.Text;
using Sharplight.Tokenizers.Bpe;
using Xunit;

namespace Sharplight.Tokenizers.Tests;

public class StreamingDecoderTests
{
    [Fact]
    public void BuffersPartialUtf8SequencesAcrossTokens()
    {
        var t = TokenizerFactory.Create(TestData.Tiny());
        // byte-level tokens: each byte of a multi-byte char is its own token here
        string text = "a€😀é";
        int[] ids = Encoding.UTF8.GetBytes(text).Select(b => t.TokenId(ByteEncoding.ByteToChar[b].ToString())!.Value).ToArray();
        var dec = new StreamingDecoder(t);
        var sb = new StringBuilder();
        var emitted = new List<string>();
        foreach (int id in ids)
        {
            string piece = dec.Push(id);
            emitted.Add(piece);
            Assert.DoesNotContain('�', piece);
            sb.Append(piece);
        }
        sb.Append(dec.Flush());
        Assert.Equal(text, sb.ToString());
        Assert.Equal("a", emitted[0]);
        Assert.Equal(["", "", "€"], emitted.Skip(1).Take(3));   // 3-byte char arrives on the third byte
        Assert.Equal(["", "", "", "😀"], emitted.Skip(4).Take(4));
        Assert.Equal(["", "é"], emitted.Skip(8).Take(2));
    }

    [Fact]
    public void FlushEmitsReplacementForDanglingBytes()
    {
        var t = TokenizerFactory.Create(TestData.Tiny());
        var dec = new StreamingDecoder(t);
        Assert.Equal("", dec.Push(t.TokenId(ByteEncoding.ByteToChar[0xE2].ToString())!.Value));
        Assert.Equal("�", dec.Flush());
        Assert.Equal("", dec.Flush());
    }

    [Fact]
    public void SkipSpecialDropsControlTokens()
    {
        var t = TokenizerFactory.Create(TestData.Tiny());
        var dec = new StreamingDecoder(t, skipSpecial: true);
        Assert.Equal("", dec.Push(t.TokenId("</s>")!.Value));
        Assert.Equal("hello", dec.Push(t.Encode("hello")));
    }

    [Fact]
    public void SkipSpecialRendersTheKeptControlTokens()
    {
        var t = TokenizerFactory.Create(TestData.Tiny());
        int eos = t.TokenId("</s>")!.Value;
        var keep = SpecialTokenSets.ReferencedBy(t, ["{{ message }}</s>", null, ""]);
        Assert.Contains(eos, keep);
        Assert.All(keep, id => Assert.True(t.IsSpecial(id)));
        Assert.Equal("</s>", new StreamingDecoder(t, skipSpecial: true, keepSpecial: keep).Push(eos));
        Assert.Equal("", new StreamingDecoder(t, skipSpecial: true, keepSpecial: new HashSet<int>()).Push(eos));
        Assert.Empty(SpecialTokenSets.ReferencedBy(t, ["no markers here"]));
    }

    /// <summary>
    /// DeepSeek-OCR declares its table tags <c>&lt;td&gt;</c> / <c>&lt;tr&gt;</c> special: <see cref="SpecialTokenSets.Markup"/> keeps them (and only HTML
    /// table markup, not <c>&lt;s&gt;</c>, <c>&lt;image&gt;</c> or Nemotron ASR's <c>&lt;tr-TR&gt;</c>) so a decode that hides special tokens still separates the cells (#2181).
    /// </summary>
    [Fact]
    public void MarkupSpecialTokensAreTheHtmlTableTags()
    {
        string[] tokens = ["<unk>", "<s>", "</s>", "<table>", "<tr>", "</tr>", "<td>", "</td>", "<TH colspan=\"2\">", "<br/>", "<image>", "<tr-TR>", "<|ref|>", "▁a", "▁b", "<td>x"];
        var types = tokens.Select(token => token.StartsWith('<') && token != "<td>x" ? 3 : 1).ToArray();
        types[0] = 2;
        var t = TokenizerFactory.Create(new TokenizerData
        {
            Model = "spm", Tokens = tokens, Scores = new float[tokens.Length], TokenTypes = types, BosId = 1, EosId = 2, UnkId = 0,
        });

        var keep = SpecialTokenSets.Markup(t);
        Assert.Equal(["<table>", "<tr>", "</tr>", "<td>", "</td>", "<TH colspan=\"2\">", "<br/>"], keep.Order().Select(id => t.TokenString(id)));

        int[] ids = [3, 4, 6, 13, 7, 6, 14, 7, 5, 12, 10, 2];
        Assert.Equal("<table><tr><td> a</td><td> b</td></tr>", new StreamingDecoder(t, skipSpecial: true, keepSpecial: keep).Push(ids));
        Assert.Equal(" a b", new StreamingDecoder(t, skipSpecial: true).Push(ids));
    }

    /// <summary>
    /// A ▁-vocabulary with a dummy space prefix (TinyLlama's tokenizer.json: Prepend ▁, decoder Strip(' ', start 1)): streamed token by
    /// token the text equals the decode at once apart from the very first space, which the continuation of a prompt keeps (#524).
    /// </summary>
    [Fact]
    public void SpacePrefixVocabularyKeepsEveryTokensSpaceWhenStreamed()
    {
        var tokens = new List<string> { "<unk>", "<s>", "</s>", "▁Paris", ".", "▁The", "▁capital", "▁of", "▁Germany", "▁is", "▁Berlin", "▁" };
        var types = Enumerable.Repeat(1, tokens.Count).ToList();
        types[0] = 2;
        types[1] = types[2] = 3;
        int multiByte = tokens.Count;
        for (int i = 0; i < 256; i++)
        {
            tokens.Add($"<0x{i:X2}>");
            types.Add(6);
        }

        var t = TokenizerFactory.Create(new TokenizerData
        {
            Model = "spm",
            Tokens = [.. tokens],
            Scores = new float[tokens.Count],
            TokenTypes = [.. types],
            BosId = 1,
            EosId = 2,
            UnkId = 0,
            AddBos = true,
            AddSpacePrefix = true,
        });

        // " Paris. The capital of Germany is Berlin. é" with é (C3 A9) as two byte-fallback tokens.
        int[] ids = [3, 4, 5, 6, 7, 8, 9, 10, 4, 11, multiByte + 0xC3, multiByte + 0xA9];
        string whole = t.Decode(ids);
        Assert.Equal("Paris. The capital of Germany is Berlin. é", whole);

        var dec = new StreamingDecoder(t);
        var sb = new StringBuilder();
        foreach (int id in ids)
        {
            sb.Append(dec.Push(id));
        }

        sb.Append(dec.Flush());
        Assert.Equal(" " + whole, sb.ToString());

        // Decoding a token by itself strips its space as the text's dummy prefix: the #524 symptom of per-token Decode([id]) callers.
        Assert.Equal("Paris.ThecapitalofGermanyisBerlin.", string.Concat(ids[..9].Select(id => t.Decode([id]))));
        Assert.Equal(" The", Encoding.UTF8.GetString(t.TokenBytes(5)));
    }
}
