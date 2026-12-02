using System.Text;
using System.Text.Json.Nodes;
using Sharplight.Tokenizers;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// Legacy SentencePiece tokenizers imported from tokenizer.model + tokenizer.json (#774): the fast tokenizer splits text only at its added
/// tokens, so user-defined pieces of tokenizer.model that tokenizer.json keeps as plain vocabulary entries (MiniCPM-V 4.0's "\n", "\t", HTML
/// tags) are no split points and get no ▁ after them. Expected ids are the Hugging Face <c>tokenizers</c> library's
/// (<c>Tokenizer.from_file(tokenizer.json).encode(text, add_special_tokens=False)</c>, tokenizers 0.22).
/// </summary>
public sealed class SentencePieceUserDefinedTests
{
    private static readonly string MiniCpmV4 = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "MiniCPM-V-4-tokenizer");

    private static ITokenizer Import(string dir)
    {
        using var config = HfConfig.Parse(File.ReadAllText(Path.Combine(dir, "config.json")), dir);
        var md = new Dictionary<string, object>(StringComparer.Ordinal);
        HfTokenizerTranslator.AddTo(md, dir, config);
        return TokenizerFactory.Create(TokenizerData.FromMetadata(md));
    }

    /// <summary>A tokenizer.model with user-defined "\n" (not an added token of tokenizer.json) and "&lt;b&gt;" (an added token).</summary>
    private static ITokenizer Synthetic()
    {
        (string Piece, float Score, int Type)[] pieces =
        [
            ("<unk>", 0, 2), ("<s>", 0, 3), ("</s>", 0, 3), ("\n", 0, 4), ("<b>", 0, 4), ("▁", -2, 1), ("a", -3, 1), ("▁a", -1, 1), ("b", -4, 1),
        ];
        var model = new MemoryStream();
        foreach (var (piece, score, type) in pieces)
        {
            var body = new MemoryStream();
            byte[] text = Encoding.UTF8.GetBytes(piece);
            body.WriteByte(0x0A);   // field 1, length-delimited
            body.WriteByte((byte)text.Length);
            body.Write(text);
            body.WriteByte(0x15);   // field 2, fixed32
            body.Write(BitConverter.GetBytes(score));
            body.WriteByte(0x18);   // field 3, varint
            body.WriteByte((byte)type);
            model.WriteByte(0x0A);   // ModelProto.pieces
            model.WriteByte((byte)body.Length);
            body.WriteTo(model);
        }

        var vocab = new JsonObject();
        for (int i = 0; i < pieces.Length; i++)
        {
            vocab[pieces[i].Piece] = i;
        }

        var added = new JsonArray();
        foreach (var (id, content, special) in new[] { (0, "<unk>", true), (1, "<s>", true), (2, "</s>", true), (4, "<b>", false) })
        {
            added.Add(new JsonObject { ["id"] = id, ["content"] = content, ["normalized"] = false, ["special"] = special });
        }

        var tokenizer = new JsonObject
        {
            ["added_tokens"] = added,
            ["normalizer"] = JsonNode.Parse("""{"type":"Sequence","normalizers":[{"type":"Prepend","prepend":"▁"},{"type":"Replace","pattern":{"String":" "},"content":"▁"}]}"""),
            ["model"] = new JsonObject { ["type"] = "BPE", ["byte_fallback"] = true, ["unk_token"] = "<unk>", ["vocab"] = vocab, ["merges"] = JsonNode.Parse("""[["▁","a"]]""") },
        };
        var dir = Directory.CreateTempSubdirectory("spm-user-defined");
        try
        {
            File.WriteAllBytes(Path.Combine(dir.FullName, "tokenizer.model"), model.ToArray());
            File.WriteAllText(Path.Combine(dir.FullName, "tokenizer.json"), tokenizer.ToJsonString());
            File.WriteAllText(Path.Combine(dir.FullName, "config.json"), $$"""{"model_type":"llama","vocab_size":{{pieces.Length}}}""");
            return Import(dir.FullName);
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }

    [Theory]
    [InlineData("a\nb", new[] { 7, 3, 8 })]
    [InlineData("a\n\nb", new[] { 7, 3, 3, 8 })]
    [InlineData("<b>a", new[] { 4, 7 })]
    [InlineData("<unk>\na", new[] { 0, 5, 3, 6 })]
    public void Pieces_that_are_not_added_tokens_do_not_split(string text, int[] ids)
    {
        var tokenizer = Synthetic();
        Assert.Equal(ids, tokenizer.Encode(text, addSpecial: false, parseSpecial: true));
        Assert.Equal(TokenType.Normal, tokenizer.GetTokenType(3));
        Assert.Equal(TokenType.UserDefined, tokenizer.GetTokenType(4));
    }

    public static TheoryData<string, int[]> MiniCpmV4Cases() => new()
    {
        { "<|im_start|>user\n<unk>\nDescribe this image.<|im_end|>\n<|im_start|>assistant\n",
            [73441, 3060, 5, 0, 59320, 5, 34075, 1536, 3766, 72, 73440, 59320, 5, 73441, 16434, 5] },
        { "\nDescribe", [59320, 5, 34075] },
        { "a\n\nb  c", [1348, 5, 5, 59340, 1345, 59333] },
        { "\t\tindented\tcode\n", [59320, 6, 6, 1585, 10417, 6, 3691, 5] },
        { "<table><tr><td>1</td><td>2</td></tr></table>",
            [1786, 4856, 3395, 1586, 3395, 6196, 59388, 59345, 1731, 6196, 3395, 6196, 59388, 59349, 1731, 6196, 8052, 1586, 8052, 4856, 59388] },
        { "<b>bold</b> and <br/> break <h2>Title</h2>",
            [1786, 59340, 59388, 22878, 1731, 59340, 59388, 1384, 1786, 2211, 21614, 4855, 1786, 59331, 59349, 59388, 3723, 1731, 59331, 59349, 59388] },
        { "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>",
            [73441, 2070, 5, 6577, 1502, 11061, 72, 73440, 59320, 5, 73441, 3060, 5, 5856, 1410, 59320, 59349, 62, 59349, 74, 73440, 59320, 5, 73441, 16434, 5, 59370, 73440] },
    };

    /// <summary>openbmb/MiniCPM-V-4's tokenizer files (tokenizer.model, tokenizer.json, tokenizer_config.json, special_tokens_map.json, config.json); skipped when missing.</summary>
    [Theory, MemberData(nameof(MiniCpmV4Cases))]
    public void MiniCpmV4_matches_the_fast_tokenizer(string text, int[] ids)
    {
        Assert.SkipUnless(File.Exists(Path.Combine(MiniCpmV4, "tokenizer.model")), $"{MiniCpmV4} not present");
        Assert.Equal(ids, Import(MiniCpmV4).Encode(text, addSpecial: false, parseSpecial: true));
    }
}
