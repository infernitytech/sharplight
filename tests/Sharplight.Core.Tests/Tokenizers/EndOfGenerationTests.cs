using Xunit;

namespace Sharplight.Tokenizers.Tests;

/// <summary>Which tokens end generation (<see cref="TokenizerSetup.ResolveEndOfGeneration"/>).</summary>
public sealed class EndOfGenerationTests
{
    /// <summary>
    /// #2639: Gemma 4 GGUFs type <c>&lt;eos&gt;</c> (id 1) normal and declare only <c>&lt;turn|&gt;</c> as EOS; a sampled <c>&lt;eos&gt;</c> must still end
    /// the answer (llama.cpp's heuristic), while the vocabulary's normal <c>&lt;/s&gt;</c> is HTML text and does not.
    /// </summary>
    [Fact]
    public void WellKnownEndNames_CountWhenTypedNormal_ExceptTheHtmlClosingTag()
    {
        string[] tokens = ["<pad>", "<eos>", "<bos>", "<|tool_response>", "<turn|>", "</s>", "a"];
        var types = new[] { TokenType.Control, TokenType.Normal, TokenType.Control, TokenType.UserDefined, TokenType.Control, TokenType.Normal, TokenType.Normal };
        var data = new TokenizerData { Model = "bpe", Tokens = tokens, TokenTypes = [.. types.Select(type => (int)type)], EosId = 4 };
        int? Lookup(string name) => Array.IndexOf(tokens, name) is var id and >= 0 ? id : null;

        var eog = TokenizerSetup.ResolveEndOfGeneration(data, 4, types, ["<eos>", "<turn|>", "</s>", "<|tool_response>"], Lookup);

        Assert.Equal([1, 3, 4], eog);
    }

    [Fact]
    public void HtmlClosingTag_StillEndsGenerationAsAControlToken()
    {
        string[] tokens = ["<unk>", "<s>", "</s>", "a"];
        var types = new[] { TokenType.Unknown, TokenType.Control, TokenType.Control, TokenType.Normal };
        var data = new TokenizerData { Model = "llama", Tokens = tokens, TokenTypes = [.. types.Select(type => (int)type)] };
        int? Lookup(string name) => Array.IndexOf(tokens, name) is var id and >= 0 ? id : null;

        Assert.Equal([2], TokenizerSetup.ResolveEndOfGeneration(data, null, types, ["</s>", "<eos>"], Lookup));
    }
}
