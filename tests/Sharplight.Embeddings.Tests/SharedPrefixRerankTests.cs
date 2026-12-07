using Sharplight.Llm;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// Decoder rerankers share the judging prompt, instruction and query between candidates (#2074): a call's scores match the whole pairs run
/// through the same compiled graph without the shared rows, the candidates continue the shared tokens exactly (also documents starting with
/// spaces, punctuation or line breaks), and a candidate the tokenizer merges across the boundary runs whole.
/// </summary>
public sealed class SharedPrefixRerankTests(ITestOutputHelper output)
{
    private const string Query = "which river flows through the volcano region?";

    [Theory]
    [InlineData("cpu"), InlineData("vulkan")]
    public async Task SharedPrefixScoresMatchWholePairs(string device)
    {
        Assert.SkipUnless(DiagnosticSwitches.RerankerSharedPrefix, "SHARPLIGHT_RERANK_SHARED_PREFIX=0");
        string path = Env.Hf("Qwen3-Reranker-0.6B");
        Env.RequireModel(path);
        var dev = Env.Device(device);
        var rng = new Random(11);
        string[] words = "river volcano bridge planet castle cheese railway current grain energy the of and in to a is was for on with as by at from".Split(' ');
        var docs = Enumerable.Range(0, 10).Select(_ => string.Join(' ', Enumerable.Range(0, rng.Next(5, 120)).Select(_ => words[rng.Next(words.Length)]))).ToList();
        docs.AddRange([" leading space river", "\nline break first", "(volcano) in brackets", ":colon first", "", "Ñandú río volcán"]);
        var ct = TestContext.Current.CancellationToken;
        var (model, r) = TestHost.Load<ITextReranker>(path, dev, maxBatchTokens: 2048);
        using (model)
        using (r)
        {
            var client = (TextRerankerClient)r;
            Assert.True(client.Runner.SharesPrefix, "The classify graph did not take prefix spans.");
            var prefix = client.SharedPrefix(Query);
            Assert.NotNull(prefix);
            var shared = docs.Select(d => client.Encode(Query, d, null, prefix, out _)).ToList();
            var whole = docs.Select(d => client.Encode(Query, d)).ToList();
            for (int i = 0; i < docs.Count; i++)
            {
                if (shared[i].AfterPrefix)
                {
                    Assert.Equal(whole[i].Tokens, (int[])[.. prefix!, .. shared[i].Tokens]);
                }
            }

            Assert.True(shared.Count(s => s.AfterPrefix) >= docs.Count - 1, $"only {shared.Count(s => s.AfterPrefix)} of {docs.Count} pairs continue the shared prefix");
            var result = await r.RerankAsync(Query, docs, null, ct);
            Assert.Equal(whole.Select(s => s.Tokens.Length), result.TokenCounts);
            var rows = client.Runner.Run(whole);
            var tokenizer = (Tokenizers.ITokenizer)client.GetService(typeof(Tokenizers.ITokenizer))!;
            int yes = tokenizer.TokenId("yes")!.Value;
            int no = tokenizer.TokenId("no")!.Value;
            float Logit(float[] row) => row[yes] - row[no];
            double maxErr = 0;
            for (int i = 0; i < docs.Count; i++)
            {
                maxErr = Math.Max(maxErr, Math.Abs(Logit(rows[i]) - result.Logits[i]));
            }

            // The packing's own noise: the whole pairs in reverse order (other passes, other GEMM / attention tiles; 0 on the CPU, 1.1e-2 on an RTX 4090).
            var reversed = client.Runner.Run([.. whole.AsEnumerable().Reverse()]);
            double noise = 0;
            for (int i = 0; i < docs.Count; i++)
            {
                noise = Math.Max(noise, Math.Abs(Logit(rows[i]) - Logit(reversed[docs.Count - 1 - i])));
            }

            output.WriteLine($"{device}: {shared.Count(s => s.AfterPrefix)} of {docs.Count} pairs after the {prefix!.Length}-token prefix; max |shared - whole| logit {maxErr:E2} "
                + $"(whole pairs reordered: {noise:E2}); "
                + $"logits [{string.Join(", ", result.Logits.Select(l => l.ToString("F2")))}]");
            Assert.True(maxErr <= (device == "cpu" ? 1e-3 : Math.Max(3e-2, 2 * noise)), $"max |shared - whole| logit = {maxErr:E2} (reordered whole pairs: {noise:E2})");
        }
    }
}
