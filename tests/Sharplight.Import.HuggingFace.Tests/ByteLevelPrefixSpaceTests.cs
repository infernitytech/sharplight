using System.Text.Json.Nodes;
using Sharplight.Models;
using Sharplight.Tokenizers;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// A tokenizer.json ByteLevel pre-tokenizer with <c>add_prefix_space</c> (#1212): transformers prepends a space to the text and to every
/// piece between added tokens that does not start with one, so the Ettin encoders (jhu-clsp/ettin-encoder-*, knowledgator's
/// gliner-bi-*-v2.0) encode "Cristiano" as <c>ĠCristiano</c>. A named tokenizer class (RobertaTokenizer, GPT2Tokenizer, ...) takes the
/// flag from tokenizer_config.json instead (transformers 5.25).
/// </summary>
public sealed class ByteLevelPrefixSpaceTests
{
    private static readonly string Ettin = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "gliner", "gliner-bi-edge-v2.0");

    // a=0 b=1 Ġ=2 Ġa=3 <s>=4 (special)
    private static JsonObject TinyTokenizer(JsonNode preTokenizer) => new()
    {
        ["added_tokens"] = new JsonArray(new JsonObject
        {
            ["id"] = 4, ["content"] = "<s>", ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false, ["normalized"] = false, ["special"] = true,
        }),
        ["normalizer"] = null,
        ["pre_tokenizer"] = preTokenizer,
        ["post_processor"] = null,
        ["decoder"] = new JsonObject { ["type"] = "ByteLevel" },
        ["model"] = new JsonObject
        {
            ["type"] = "BPE",
            ["vocab"] = new JsonObject { ["a"] = 0, ["b"] = 1, ["Ġ"] = 2, ["Ġa"] = 3 },
            ["merges"] = new JsonArray("Ġ a"),
        },
    };

    private static JsonObject ByteLevel(bool addPrefixSpace)
        => new() { ["type"] = "ByteLevel", ["add_prefix_space"] = addPrefixSpace, ["trim_offsets"] = true, ["use_regex"] = true };

    private static Dictionary<string, object> Import(JsonNode tokenizer, JsonObject? tokenizerConfig)
    {
        var dir = Directory.CreateTempSubdirectory("byte-level-prefix-space");
        try
        {
            File.WriteAllText(Path.Combine(dir.FullName, "tokenizer.json"), tokenizer.ToJsonString());
            if (tokenizerConfig is not null)
            {
                File.WriteAllText(Path.Combine(dir.FullName, "tokenizer_config.json"), tokenizerConfig.ToJsonString());
            }

            using var config = HfConfig.Parse("{}", dir.FullName);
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
    public void PrefixSpaceGoesBeforeTheTextAndAfterEveryAddedToken()
    {
        var md = Import(TinyTokenizer(ByteLevel(addPrefixSpace: true)), null);
        Assert.Equal(true, md[CanonicalKeys.TokenizerByteLevelPrefixSpace]);
        Assert.Equal([3, 1, 4, 3, 2, 1], Encode(md, "ab<s>a b"));
        Assert.Equal([3], Encode(md, " a"));           // already starts with a space: none added
        Assert.Equal([4, 3], Encode(md, "<s>a"));
        Assert.Equal([], Encode(md, ""));
    }

    [Fact]
    public void FirstStepOfASequenceCounts()
    {
        var md = Import(TinyTokenizer(new JsonObject { ["type"] = "Sequence", ["pretokenizers"] = new JsonArray(ByteLevel(addPrefixSpace: true)) }), null);
        Assert.Equal([3, 1], Encode(md, "ab"));
    }

    [Fact]
    public void WithoutTheFlagNothingChanges()
    {
        var md = Import(TinyTokenizer(ByteLevel(addPrefixSpace: false)), null);
        Assert.False(md.ContainsKey(CanonicalKeys.TokenizerByteLevelPrefixSpace));
        Assert.Equal([0, 1, 4, 0, 2, 1], Encode(md, "ab<s>a b"));
    }

    [Theory]
    [InlineData("RobertaTokenizer", null, false)]   // the named class ignores tokenizer.json's flag (default false)
    [InlineData("GPT2Tokenizer", true, true)]
    [InlineData("PreTrainedTokenizerFast", false, true)] // the generic fast tokenizer runs tokenizer.json as it is
    public void NamedTokenizerClassTakesTheConfiguredFlag(string tokenizerClass, bool? configured, bool expected)
    {
        var config = new JsonObject { ["tokenizer_class"] = tokenizerClass };
        if (configured is bool flag)
        {
            config["add_prefix_space"] = flag;
        }

        var md = Import(TinyTokenizer(ByteLevel(addPrefixSpace: true)), config);
        Assert.Equal(expected ? [3, 1] : [0, 1], Encode(md, "ab"));
    }

    public static TheoryData<string, int[]> EttinCases() => new()
    {
        { "Cristiano Ronaldo plays for Al Nassr.", [31603, 10356, 416, 2814, 3088, 7120, 323, 1219, 49905, 83, 15] },
        { " leading space", [4283, 2317] },
        { "\nnewline first", [209, 187, 1826, 1282, 806] },
        { "two  spaces and     five", [767, 50276, 8470, 285, 50273, 2620] },
        { "Hello<|padding|>there", [24387, 1, 627] },
        { "\tTab", [209, 186, 10297] },
        { "[CLS]Hello[SEP]world[MASK]x", [50281, 24387, 50282, 1533, 50284, 1269] },
        { "[CLS]Hello[SEP]world [MASK] x", [50281, 24387, 50282, 1533, 50284, 1269] }, // [MASK] is lstrip (#1224, #1226)
        { "a [MASK]  b", [247, 50284, 50276, 270] },
        { "x  [MASK]", [1269, 50284] },
        { "[MASK]   y", [50284, 50275, 340] },
    };

    /// <summary>
    /// The ids transformers 5.25.1 (tokenizers 0.23.3) gives for gliner-bi-edge-v2.0's Ettin tokenizer (add_special_tokens=False; it still
    /// matches special tokens in the text, so parseSpecial is on).
    /// </summary>
    [Theory, MemberData(nameof(EttinCases))]
    public void EttinEncoderMatchesTransformers(string text, int[] ids)
    {
        Assert.SkipUnless(File.Exists(Path.Combine(Ettin, "tokenizer.json")), $"{Ettin} not present");
        using var config = HfConfig.Parse("{}", Ettin);
        var md = new Dictionary<string, object>(StringComparer.Ordinal);
        HfTokenizerTranslator.AddTo(md, Ettin, config);
        var tokenizer = TokenizerFactory.Create(TokenizerData.FromMetadata(md));
        Assert.Equal(ids, tokenizer.Encode(text, addSpecial: false, parseSpecial: true));
    }
}
