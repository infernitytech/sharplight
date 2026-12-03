using Sharplight.Models;
using Sharplight.Tokenizers;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// Added tokens with <c>lstrip</c> (#1224): RoBERTa's <c>&lt;mask&gt;</c> takes the whitespace to its left into the token, so fill-mask
/// inputs encode like transformers. References: transformers 5.20.2, <c>add_special_tokens=False</c>. Uses roberta-base-go_emotions
/// (<c>~/models/hf</c>); skipped when it is missing.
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
}
