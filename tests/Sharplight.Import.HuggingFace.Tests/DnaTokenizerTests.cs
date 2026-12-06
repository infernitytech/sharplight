using System.Text.Json.Nodes;
using Sharplight.Models;
using Sharplight.Tokenizers;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// The import pieces of the DNA language models (#1829): nucleotide vocabularies (<see cref="HfBioAlphabet"/>), a character-level BPE that writes the
/// unknown token for characters it lacks (DNABERT-2's N, <see cref="CanonicalKeys.TokenizerBpeUnknown"/>) and a slow BertTokenizer that ships only
/// vocab.txt (DNABERT's 6-mers).
/// </summary>
public sealed class DnaTokenizerTests
{
    [Fact]
    public void NucleotideVocabulariesAreRecognized()
    {
        string[] specials = ["<unk>", "<pad>", "<mask>", "<cls>", "[CLS]", "[MASK]"];
        // Nucleotide Transformer: 6-mers plus single letters for tails.
        Assert.Equal(("dna", 0), HfBioAlphabet.Detect([.. specials, "AAAAAA", "AAAAAC", "ACGTNN", "A", "C", "G", "T", "N"]));
        // DNABERT: k-mers of one length only, read as overlapping k-mers.
        Assert.Equal(("dna", 6), HfBioAlphabet.Detect([.. specials, "AAAAAA", "AAAAAC", "ACGTAC", "TTTTTT"]));
        Assert.Equal(("rna", 1), HfBioAlphabet.Detect([.. specials, "A", "C", "G", "U"]));
        // Proteins (ESM) and text vocabularies are not nucleotide vocabularies; too few entries are not either.
        Assert.Equal(((string?)null, 0), HfBioAlphabet.Detect([.. specials, "L", "A", "G", "V", "S", "E", "R", "T", "I", "D"]));
        Assert.Equal(((string?)null, 0), HfBioAlphabet.Detect([.. specials, "the", "##s", "A", "C"]));
        Assert.Equal(((string?)null, 0), HfBioAlphabet.Detect([.. specials, "A", "C"]));
    }

    // DNABERT-2's layout: Whitespace pre-tokenizer, character-level BPE with [UNK] in the vocabulary and no N.
    private static JsonObject CharacterBpe(bool fuseUnknown) => new()
    {
        ["added_tokens"] = new JsonArray(new JsonObject
        {
            ["id"] = 0, ["content"] = "[UNK]", ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false, ["normalized"] = false, ["special"] = true,
        }),
        ["normalizer"] = null,
        ["pre_tokenizer"] = new JsonObject { ["type"] = "Whitespace" },
        ["post_processor"] = null,
        ["decoder"] = null,
        ["model"] = new JsonObject
        {
            ["type"] = "BPE", ["unk_token"] = "[UNK]", ["fuse_unk"] = fuseUnknown, ["byte_fallback"] = false,
            ["vocab"] = new JsonObject { ["[UNK]"] = 0, ["A"] = 1, ["C"] = 2, ["G"] = 3, ["T"] = 4, ["AC"] = 5, ["ACG"] = 6 },
            ["merges"] = new JsonArray("A C", "AC G"),
        },
    };

    private static Dictionary<string, object> Import(Action<string> write)
    {
        var dir = Directory.CreateTempSubdirectory("dna-tokenizer");
        try
        {
            write(dir.FullName);
            using var config = HfConfig.Parse("""{"model_type": "bert"}""", dir.FullName);
            var md = new Dictionary<string, object>(StringComparer.Ordinal);
            HfTokenizerTranslator.AddTo(md, dir.FullName, config);
            return md;
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }

    private static int[] Encode(Dictionary<string, object> md, string text)
        => TokenizerFactory.Create(TokenizerData.FromMetadata(md)).Encode(text, addSpecial: false, parseSpecial: true);

    [Fact]
    public void CharacterBpeWritesTheUnknownTokenForMissingCharacters()
    {
        var md = Import(dir => File.WriteAllText(Path.Combine(dir, "tokenizer.json"), CharacterBpe(fuseUnknown: false).ToJsonString()));
        Assert.Equal("unk", md[CanonicalKeys.TokenizerBpeUnknown]);
        // ACG N N ACG T, and a non-ASCII character is one unknown token (not one per UTF-8 byte).
        Assert.Equal([6, 0, 0, 6, 4], Encode(md, "ACGNNACGT"));
        Assert.Equal([5, 0, 3], Encode(md, "ACéG"));

        var fused = Import(dir => File.WriteAllText(Path.Combine(dir, "tokenizer.json"), CharacterBpe(fuseUnknown: true).ToJsonString()));
        Assert.Equal("fused_unk", fused[CanonicalKeys.TokenizerBpeUnknown]);
        Assert.Equal([6, 0, 6, 4], Encode(fused, "ACGNNACGT"));
    }

    [Fact]
    public void SlowBertVocabularyBecomesWordPiece()
    {
        var md = Import(dir =>
        {
            File.WriteAllLines(Path.Combine(dir, "vocab.txt"), ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "AAAAAA", "AAAAAC", "ACGTAC"]);
            File.WriteAllText(Path.Combine(dir, "tokenizer_config.json"), """{"do_lower_case": false}""");
            File.WriteAllText(Path.Combine(dir, "special_tokens_map.json"), """{"unk_token": "[UNK]", "sep_token": "[SEP]", "pad_token": "[PAD]", "cls_token": "[CLS]", "mask_token": "[MASK]"}""");
        });
        Assert.Equal(4u, Convert.ToUInt32(md[CanonicalKeys.TokenizerMaskId]));
        var tokenizer = TokenizerFactory.Create(TokenizerData.FromMetadata(md));
        // Upper case kept (do_lower_case false), unknown k-mers → [UNK], [CLS] ... [SEP] around the text.
        Assert.Equal([2, 5, 7, 1, 4, 6, 3], tokenizer.Encode("AAAAAA ACGTAC NNNNNN [MASK] AAAAAC", addSpecial: true, parseSpecial: true));
    }
}
