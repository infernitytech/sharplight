using System.Text.Json.Nodes;
using Sharplight.Models;
using Sharplight.Tokenizers;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// Added tokens with <c>lstrip</c> (#1224): RoBERTa's <c>&lt;mask&gt;</c> takes the whitespace to its left into the token, so fill-mask
/// inputs encode like transformers. References: transformers 5.20.2, <c>add_special_tokens=False</c>. Uses roberta-base-go_emotions
/// (<c>~/models/hf</c>); skipped when it is missing. <c>single_word</c> (#1226) runs on a tiny tokenizer.json whose references come from
/// tokenizers 0.22.2.
/// </summary>
public sealed class AddedTokenStripTests
{
    private static readonly string Directory = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "roberta-base-go_emotions");

    public static TheoryData<string, int[]> RobertaCases() => new()
    {
        { "Hello world <mask> x", [31414, 232, 50264, 3023] },
        { "Hello world   <mask>  x", [31414, 232, 50264, 1437, 3023] },
        { "<mask> x", [50264, 3023] },
        { "a\t<mask>", [102, 50264] },
    };

    private static (ITokenizer Tokenizer, IReadOnlyDictionary<string, object> Metadata) Load()
    {
        Assert.SkipUnless(System.IO.Directory.Exists(Directory), $"{Directory} not present");
        var source = HuggingFaceImporter.Open(Directory);
        try
        {
            return (TokenizerFactory.Create(TokenizerData.FromMetadata(source.Metadata)), source.Metadata);
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    [Theory, MemberData(nameof(RobertaCases))]
    public void RobertaMaskStripsLeftWhitespaceLikeTransformers(string text, int[] ids)
        => Assert.Equal(ids, Load().Tokenizer.Encode(text, addSpecial: false));

    [Fact]
    public void ImporterWritesTheLstripIds()
    {
        var md = Load().Metadata;
        Assert.Equal([50264], (int[])md[CanonicalKeys.TokenizerLstripIds]);
        Assert.False(md.ContainsKey(CanonicalKeys.TokenizerRstripIds));
    }

    // a=0 b=1 Ġ=2 Ġa=3 x=4 <=5 m=6 >=7 _=8; added: ab=9 (single_word), <m>=10 (single_word, lstrip, special)
    private static JsonObject SingleWordTokenizer() => new()
    {
        ["added_tokens"] = new JsonArray(
            new JsonObject { ["id"] = 9, ["content"] = "ab", ["single_word"] = true, ["lstrip"] = false, ["rstrip"] = false, ["normalized"] = false, ["special"] = false },
            new JsonObject { ["id"] = 10, ["content"] = "<m>", ["single_word"] = true, ["lstrip"] = true, ["rstrip"] = false, ["normalized"] = false, ["special"] = true }),
        ["normalizer"] = null,
        ["pre_tokenizer"] = new JsonObject { ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["trim_offsets"] = true, ["use_regex"] = true },
        ["post_processor"] = null,
        ["decoder"] = new JsonObject { ["type"] = "ByteLevel" },
        ["model"] = new JsonObject
        {
            ["type"] = "BPE",
            ["vocab"] = new JsonObject { ["a"] = 0, ["b"] = 1, ["Ġ"] = 2, ["Ġa"] = 3, ["x"] = 4, ["<"] = 5, ["m"] = 6, [">"] = 7, ["_"] = 8 },
            ["merges"] = new JsonArray("Ġ a"),
        },
    };

    public static TheoryData<string, int[]> SingleWordCases() => new()
    {
        { "ab", [9] },
        { "xab", [4, 0, 1] },
        { "a ab", [0, 2, 9] },
        { "ab_", [0, 1, 8] },
        { "x <m>", [4, 10] },
        { "x<m>", [4, 5, 6, 7] },
        { "<m>ab", [5, 6, 7, 9] },
        { "ab <m>x", [9, 2, 5, 6, 7, 4] },
        { "abab ab", [0, 1, 0, 1, 2, 9] },
        { "ab<m>", [9, 5, 6, 7] },
    };

    [Theory, MemberData(nameof(SingleWordCases))]
    public void SingleWordTokensOnlyMatchWholeWordsLikeTokenizers(string text, int[] ids)
    {
        var dir = System.IO.Directory.CreateTempSubdirectory("single-word");
        try
        {
            File.WriteAllText(Path.Combine(dir.FullName, "tokenizer.json"), SingleWordTokenizer().ToJsonString());
            using var config = HfConfig.Parse("{}", dir.FullName);
            var md = new Dictionary<string, object>(StringComparer.Ordinal);
            HfTokenizerTranslator.AddTo(md, dir.FullName, config);
            Assert.Equal([9, 10], (int[])md[CanonicalKeys.TokenizerSingleWordIds]);
            Assert.Equal(ids, TokenizerFactory.Create(TokenizerData.FromMetadata(md)).Encode(text, addSpecial: false, parseSpecial: true));
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }
}
