using Sharplight.Models;
using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary>
/// llama.cpp's per-token lstrip / rstrip rules (<c>llama_vocab::impl::load</c>; GGUF files carry no such attributes), ported in
/// <see cref="GgufTokenAttributes"/> (#1226).
/// </summary>
public sealed class GgufTokenAttributesTests
{
    private static Dictionary<string, object> Metadata(string[] tokens, int[] types, string? name = null, string? pre = null, string? architecture = null)
    {
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [CanonicalKeys.TokenizerTokens] = tokens,
            [CanonicalKeys.TokenizerTokenTypes] = types,
        };
        if (name is not null)
        {
            md["general.name"] = name;
        }

        if (pre is not null)
        {
            md[CanonicalKeys.TokenizerPre] = pre;
        }

        if (architecture is not null)
        {
            md["general.architecture"] = architecture;
        }

        return md;
    }

    [Theory]
    [InlineData(null, "jina-v2-de", "jina-bert-v2")]
    [InlineData(null, "jina-v2-code", "jina-bert-v2")]
    [InlineData(null, "mmbert", "modern-bert")]
    [InlineData(null, "default", "nomic-bert-moe")]
    [InlineData(null, "default", "jina-bert-v3")]
    public void MaskIsLstripForJinaAndNomicTokenizers(string? name, string pre, string architecture)
    {
        var md = Metadata(["<s>", "a", "<mask>"], [3, 1, 3], name, pre, architecture);
        GgufTokenAttributes.AddStripIds(md);
        Assert.Equal([2], (int[])md[CanonicalKeys.TokenizerLstripIds]);
        Assert.False(md.ContainsKey(CanonicalKeys.TokenizerRstripIds));
    }

    [Fact]
    public void ModernBertMaskIsLstrip()
    {
        var md = Metadata(["[CLS]", "a", "[MASK]"], [3, 1, 3], name: "ModernBERT-Base (modern-bert)", pre: "modern-bert", architecture: "modern-bert");
        GgufTokenAttributes.AddStripIds(md);
        Assert.Equal([2], (int[])md[CanonicalKeys.TokenizerLstripIds]);
    }

    [Fact]
    public void Phi3SpecialTokensAreRstripExceptUnkBosAndEndOfText()
    {
        string[] tokens = ["<unk>", "<s>", "</s>", "a", "<|endoftext|>", "<|end|>", "<|user|>", "<0x0A>"];
        int[] types = [2, 3, 1, 1, 3, 4, 4, 6];
        var md = Metadata(tokens, types, name: "Phi 3 Mini 4k Instruct".Replace(' ', '-'), pre: "default", architecture: "phi3");
        GgufTokenAttributes.AddStripIds(md);
        // </s> is listed by name even though it is a normal token here
        Assert.Equal([2, 5, 6], (int[])md[CanonicalKeys.TokenizerRstripIds]);
        Assert.False(md.ContainsKey(CanonicalKeys.TokenizerLstripIds));
    }

    [Fact]
    public void Phi3MatchesTheLowercasedName()
    {
        var md = Metadata(["<|end|>"], [3], name: "PHI3 medium");
        GgufTokenAttributes.AddStripIds(md);
        Assert.Equal([0], (int[])md[CanonicalKeys.TokenizerRstripIds]);
    }

    [Theory]
    [InlineData("Llama 3", "llama-bpe", "llama")]
    [InlineData("jina-embeddings-v2-base-en", "jina-v2-en", "jina-bert-v2")] // the English Jina tokenizer keeps <mask> as is (like llama.cpp)
    public void OtherModelsGetNoStripIds(string name, string pre, string architecture)
    {
        var md = Metadata(["<s>", "<mask>", "[MASK]"], [3, 3, 3], name, pre, architecture);
        GgufTokenAttributes.AddStripIds(md);
        Assert.False(md.ContainsKey(CanonicalKeys.TokenizerLstripIds));
        Assert.False(md.ContainsKey(CanonicalKeys.TokenizerRstripIds));
    }

    [Fact]
    public void MissingMaskTokenIsIgnored()
    {
        var md = Metadata(["<s>", "a"], [3, 1], pre: "jina-v2-es");
        GgufTokenAttributes.AddStripIds(md);
        Assert.False(md.ContainsKey(CanonicalKeys.TokenizerLstripIds));
    }
}
