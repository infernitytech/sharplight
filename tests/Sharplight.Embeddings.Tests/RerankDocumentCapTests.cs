using Sharplight.Tokenizers;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// <see cref="TextRerankingOptions.MaxDocumentTokens"/> (#2128): a long candidate is cut to the cap before it is paired with the query — the pair keeps
/// the query and instruction, the document's first tokens exactly as the whole pair tokenizes them, and the model's closing tokens; shorter candidates
/// tokenize as without the cap.
/// </summary>
public sealed class RerankDocumentCapTests
{
    private const string Query = "Which bridge has the longest main span?";

    // A TSV table: digits and tabs tokenize far denser than prose (the chunker's chars / 4 estimate is ~2.5x too low for it).
    private static readonly string Table = "Name\tCountry\tSpan (m)\tYear\n" + string.Join('\n', Enumerable.Range(0, 50).Select(i => $"Bridge {i}\tCountry {i % 17}\t{1000 + 7 * i}\t{1950 + i % 70}"));

    [Theory]
    [InlineData("Qwen3-Reranker-0.6B")]
    [InlineData("bge-reranker-v2-m3")]
    public void ALongDocumentIsCutToTheCapAndAShortOneIsUnchanged(string model)
    {
        string path = Env.Hf(model);
        Env.RequireModel(path);
        var (loaded, r) = TestHost.Load<ITextReranker>(path, Env.Device("cpu"), maxBatchTokens: 2048);
        using (loaded)
        using (r)
        {
            var client = (TextRerankerClient)r;
            var tokenizer = (ITokenizer)client.GetService(typeof(ITokenizer))!;
            const int Cap = 64;
            var capped = new TextRerankingOptions { MaxDocumentTokens = Cap };

            var whole = client.Encode(Query, Table).Tokens;
            var cut = client.Encode(Query, Table, capped).Tokens;
            int documentTokens = client.Kind == RerankerKind.YesNo
                ? tokenizer.Encode(" " + Table, addSpecial: false, parseSpecial: false).Length
                : tokenizer.Encode(Table, addSpecial: false).Length;
            Assert.True(documentTokens > 4 * Cap, $"the table has only {documentTokens} tokens");
            Assert.Equal(whole.Length - (documentTokens - Cap), cut.Length);
            // The same tokens up to the cut, then the pair's closing tokens.
            int common = whole.Zip(cut).TakeWhile(pair => pair.First == pair.Second).Count();
            int closing = cut.Length - common;
            Assert.InRange(closing, 1, 16);
            Assert.Equal(whole[^closing..], cut[^closing..]);
            // A cut pair still starts with the call's shared prefix (#2074), so it keeps reusing the prefix rows.
            if (client.SharedPrefix(Query, capped) is { } prefix)
            {
                Assert.True(cut.AsSpan().StartsWith(prefix));
                Assert.True(client.Encode(Query, Table, capped, prefix, out _).AfterPrefix);
            }

            const string Short = "The Akashi Kaikyo Bridge has a main span of 1,991 m.";
            Assert.Equal(client.Encode(Query, Short).Tokens, client.Encode(Query, Short, capped).Tokens);
        }
    }

    [Fact]
    public async Task TheTokenCountsOfACappedCallAreTheCutPairs()
    {
        string path = Env.Hf("Qwen3-Reranker-0.6B");
        Env.RequireModel(path);
        var (loaded, r) = TestHost.Load<ITextReranker>(path, Env.Device("cpu"), maxBatchTokens: 2048);
        using (loaded)
        using (r)
        {
            var ct = TestContext.Current.CancellationToken;
            string[] docs = ["The Akashi Kaikyo Bridge has a main span of 1,991 m.", Table];
            var full = await r.RerankAsync(Query, docs, null, ct);
            var cut = await r.RerankAsync(Query, docs, new TextRerankingOptions { MaxDocumentTokens = 128 }, ct);
            Assert.Equal(full.TokenCounts[0], cut.TokenCounts[0]);
            Assert.True(cut.TokenCounts[1] < full.TokenCounts[1] - 400);
            Assert.Equal(full.Scores[0], cut.Scores[0], 3);
        }
    }
}
