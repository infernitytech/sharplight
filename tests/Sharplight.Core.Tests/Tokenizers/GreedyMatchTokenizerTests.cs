using Sharplight.Tokenizers.Greedy;
using Xunit;

namespace Sharplight.Tokenizers.Tests;

/// <summary>
/// Synthetic-vocabulary tests of the "greedy" tokenizer (transformers' EsmTokenizer); the ESM-2 vocabulary is checked against transformers in
/// Sharplight.Embeddings.Tests (BioSequenceReferenceTests).
/// </summary>
public class GreedyMatchTokenizerTests
{
    // ESM-style specials first (control), then residues and Nucleotide-Transformer-style k-mers.
    private static GreedyMatchTokenizer Make() => new(new TokenizerData
    {
        Model = "greedy",
        Tokens = ["<cls>", "<pad>", "<eos>", "<unk>", "A", "C", "G", "T", "ACG", "ACGT", "<mask>"],
        TokenTypes = [3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 3],
        BosId = 0,
        EosId = 2,
        PadId = 1,
        UnkId = 3,
        AddBos = true,
        AddEos = true,
    });

    [Fact]
    public void MatchesLeftmostLongestAndAddsSpecials()
    {
        var t = Make();
        Assert.Equal([0, 9, 8, 4, 2], t.Encode("ACGTACGA"));
        Assert.Equal([9, 8, 4], t.Encode("ACGTACGA", addSpecial: false));
        Assert.Equal("ACGTACGA", t.Decode([9, 8, 4]));
        Assert.Equal("ACGTACGA", t.Decode([0, 9, 8, 4, 2], skipSpecial: true));
    }

    [Fact]
    public void DropsWhitespaceAndMakesOneUnknownPerUnmatchedRun()
    {
        var t = Make();
        Assert.Equal([4, 5], t.Encode("A C", addSpecial: false));
        Assert.Equal([4, 3, 5], t.Encode("AXYC", addSpecial: false));
        Assert.Equal([4, 3, 3, 5], t.Encode("AXY ZC", addSpecial: false));
    }

    [Fact]
    public void ParsesControlTokensOnlyWhenAsked()
    {
        var t = Make();
        Assert.Equal([4, 10, 5], t.Encode("A<mask>C", addSpecial: false));
        Assert.Equal([4, 3, 5], t.Encode("A<mask>C", addSpecial: false, parseSpecial: false));
        Assert.Equal(10, t.TokenId("<mask>"));
        Assert.True(t.IsSpecial(10));
        Assert.False(t.IsSpecial(4));
    }

    // Caduceus' CaduceusTokenizer: list(text.upper()), every character not in the vocabulary one [UNK], [SEP] at the end (expected ids from
    // transformers with the checkpoint's tokenization_caduceus.py, #1830).
    [Fact]
    public void UppercasesAndMakesOneUnknownPerCharacter()
    {
        var t = new GreedyMatchTokenizer(new TokenizerData
        {
            Model = "greedy",
            Tokens = ["[CLS]", "[SEP]", "[BOS]", "[MASK]", "[PAD]", "[RESERVED]", "[UNK]", "A", "C", "G", "T", "N"],
            TokenTypes = [3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1],
            BosId = 2,
            EosId = 1,
            UnkId = 6,
            AddBos = false,
            AddEos = true,
            Uppercase = true,
            UnknownPerCharacter = true,
        });
        Assert.Equal([7, 8, 6, 9, 10, 1], t.Encode("AC GT"));
        Assert.Equal([7, 8, 9, 10, 6, 6, 11, 1], t.Encode("acgtRYn"));
        Assert.Equal([7, 8, 3, 9, 1], t.Encode("AC[MASK]G"));
        Assert.Equal([7, 8, 6, 6, 7, 6, 6, 6, 9, 1], t.Encode("AC[mask]G"));
        Assert.Equal([6, 6, 6, 1], t.Encode("XYZ"));
    }

    [Fact]
    public void FactoryCreatesIt()
    {
        var t = TokenizerFactory.Create(new TokenizerData { Model = "greedy", Tokens = ["A", "B"] });
        Assert.IsType<GreedyMatchTokenizer>(t);
        Assert.Equal([0, 1, 0], t.Encode("ABA"));
    }
}
