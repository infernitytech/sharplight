using System.Runtime.InteropServices;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// exllamav3 layouts beyond its linear modules (#763): trellis-quantized token embeddings (<c>X.trellis</c> + <c>X.signs</c>) and hashed n-gram
/// tables (<c>X[.shard_i].trellis</c> + <c>head_bias</c> / <c>head_offsets</c>), Inkling 2's per-expert modules and DeepSeek-V4's
/// <c>attn.wo_a</c> groups. Cuts made with tools/truncate-hf-remote.py (CLAUDE.md, EXL3; artifact <c>models/exl3-table-cuts-issue-763.tar.gz</c>)
/// with references from tools/exl3-reference-tables.py (exllamav3's own codec); skips when they are absent.
/// </summary>
public sealed class Exl3TableTests : IDisposable
{
    private static readonly string s_root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/quant/exl3");
    private readonly string _directory = Directory.CreateTempSubdirectory("exl3-tables-").FullName;

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    /// <summary>
    /// The decoded rows equal exllamav3's <c>dequant_rows</c> bit for bit: Inkling 2 Mini 2.10bpw (<c>model.llm.embed</c>, 9 groups, K 6),
    /// Qwen3.8-Flash-Next 1.66bpw (embedding 10 groups K 4, PLE n-gram shard_0 D 160 K 3) and Hy4-flash 2.00bpw (embedding 12 groups K 6,
    /// Engram table D 96 K 8); the hash parameter tensors are gone.
    /// </summary>
    [Theory]
    [InlineData("Inkling-2-Mini-exl3-2.10bpw-cut", 1)]
    [InlineData("Qwen3.8-Flash-Next-exl3-1.66bpw-cut", 2)]
    [InlineData("Hy4-flash-exl3-2.00bpw-cut", 2)]
    public void QuantizedTablesMatchExllamav3(string cut, int tables)
    {
        string dir = Path.Combine(s_root, cut);
        string reference = Path.Combine(dir, "sharplight-reference", "tables.safetensors");
        if (!File.Exists(reference))
        {
            Assert.Skip("checkpoint or reference not present");
        }

        using var config = HfConfig.Load(dir);
        using var checkpoint = SafetensorsCheckpoint.Open(dir);
        using var expected = SafetensorsFile.Open(reference);
        var resolved = HfExl3Weights.Resolve(config, checkpoint.Tensors);
        Assert.Equal(tables, expected.Tensors.Count);
        foreach (var (name, want) in expected.Tensors)
        {
            var weight = resolved[name];
            Assert.Equal("F16", weight.DType);
            Assert.Equal(want.Shape[1], weight.Shape[1]);
            var wanted = Read(want.ToWeightInfo());
            var bytes = new byte[wanted.Length];
            weight.ToWeightInfo().Source.Read(0, bytes);
            int first = bytes.AsSpan().CommonPrefixLength(wanted);
            Assert.True(first == wanted.Length, $"{name}: first difference at value {first / 2} of the first {want.Shape[0]} rows");
        }

        Assert.DoesNotContain(resolved.Keys, name => name.EndsWith(".trellis", StringComparison.Ordinal) || name.EndsWith(".signs", StringComparison.Ordinal)
            || name.EndsWith(".head_bias", StringComparison.Ordinal) || name.EndsWith(".head_offsets", StringComparison.Ordinal)
            || name.EndsWith(".head_vocab_sizes", StringComparison.Ordinal));
    }

    /// <summary>
    /// A synthetic n-gram table in two row shards (6 + 4 rows) over three hash heads at rows 0, 5 and 9: every row takes the bias of the head
    /// owning its index in the whole table, across the shard boundary.
    /// </summary>
    [Fact]
    public void NGramRowsTakeTheBiasOfTheirHead()
    {
        const int width = 32;
        const int bits = 4;
        int words = 1 + width * bits / 16;
        long[] offsets = [0, 5, 9];
        var rng = new Random(11);
        var bias = Enumerable.Range(0, 3 * width).Select(_ => (Half)(rng.NextSingle() * 4 - 2)).ToArray();
        var shards = new[] { 6, 4 }.Select(rows => Ring(rng, rows, words)).ToArray();
        var writer = new SafetensorsWriter();
        string table = "model.layers.1.ngram";
        writer.Add(table + ".shard_0.trellis", "I16", [6, words], MemoryMarshal.AsBytes<ushort>(shards[0]).ToArray())
            .Add(table + ".shard_1.trellis", "I16", [4, words], MemoryMarshal.AsBytes<ushort>(shards[1]).ToArray())
            .Add(table + ".head_bias", "F16", [3, width], MemoryMarshal.AsBytes<Half>(bias).ToArray())
            .Add(table + ".head_offsets", "I64", [3], MemoryMarshal.AsBytes<long>(offsets).ToArray())
            .Add(table + ".head_vocab_sizes", "I64", [3], MemoryMarshal.AsBytes<long>([5, 4, 1]).ToArray())
            .Add(table + ".layer_multipliers", "I64", [2], MemoryMarshal.AsBytes<long>([3, 5]).ToArray());
        writer.Write(Path.Combine(_directory, "model.safetensors"));
        File.WriteAllText(Path.Combine(_directory, "config.json"), """{"hidden_size": 64}""");
        using var config = HfConfig.Load(_directory);
        using var checkpoint = SafetensorsCheckpoint.Open(_directory);
        var resolved = HfExl3Weights.Resolve(config, checkpoint.Tensors);
        Assert.Equal([table + ".shard_0.weight", table + ".shard_1.weight"], resolved.Keys.Order(StringComparer.Ordinal));
        var values = new float[width];
        for (int shard = 0; shard < 2; shard++)
        {
            var weight = resolved[$"{table}.shard_{shard}.weight"];
            var bytes = new byte[weight.ByteLength];
            weight.ToWeightInfo().Source.Read(0, bytes);
            var rows = MemoryMarshal.Cast<byte, Half>(bytes);
            for (int row = 0; row < shards[shard].Length / words; row++)
            {
                long index = shard * 6 + row;
                int head = index >= 9 ? 2 : index >= 5 ? 1 : 0;
                HfExl3Tables.DecodeRing(shards[shard].AsSpan(row * words, words), bits, values);
                for (int i = 0; i < width; i++)
                {
                    Assert.Equal((Half)(values[i] + (float)bias[head * width + i]), rows[row * width + i]);
                }
            }
        }
    }

    /// <summary>
    /// A token embedding of hidden size 300 in two 256-wide groups: the rows are the rotated groups times their signs, cut to 300 features.
    /// </summary>
    [Fact]
    public void EmbeddingGroupsAreRotatedAndTrimmed()
    {
        const int bits = 2;
        int ring = 1 + 256 * bits / 16;
        var rng = new Random(5);
        var trellis = Ring(rng, 3 * 2, ring);
        var signs = Enumerable.Range(0, 512).Select(_ => rng.Next(2) == 0 ? Half.One : Half.NegativeOne).ToArray();
        var writer = new SafetensorsWriter();
        writer.Add("model.embed_tokens.trellis", "I16", [3, 2 * ring], MemoryMarshal.AsBytes<ushort>(trellis).ToArray())
            .Add("model.embed_tokens.signs", "F16", [2, 256], MemoryMarshal.AsBytes<Half>(signs).ToArray());
        writer.Write(Path.Combine(_directory, "model.safetensors"));
        File.WriteAllText(Path.Combine(_directory, "config.json"), """{"hidden_size": 300}""");
        using var config = HfConfig.Load(_directory);
        using var checkpoint = SafetensorsCheckpoint.Open(_directory);
        var resolved = HfExl3Weights.Resolve(config, checkpoint.Tensors);
        var weight = resolved["model.embed_tokens.weight"];
        Assert.Equal([3, 300], weight.Shape);
        Assert.False(resolved.ContainsKey("model.embed_tokens.signs"));
        var bytes = new byte[weight.ByteLength];
        weight.ToWeightInfo().Source.Read(0, bytes);
        var rows = MemoryMarshal.Cast<byte, Half>(bytes);
        var group = new float[256];
        for (int row = 0; row < 3; row++)
        {
            for (int g = 0; g < 2; g++)
            {
                HfExl3Tables.DecodeRing(trellis.AsSpan((row * 2 + g) * ring, ring), bits, group);
                HfExl3Tables.Hadamard(group);
                for (int i = 0; i < 256 && g * 256 + i < 300; i++)
                {
                    Assert.Equal((Half)(group[i] * (float)signs[g * 256 + i]), rows[row * 300 + g * 256 + i]);
                }
            }
        }
    }

    /// <summary>The decoded ring of a constant scale and all-zero symbols is the codebook's value of state 0 times the scale everywhere.</summary>
    [Fact]
    public void RingOfZeroSymbolsIsCodebookEntryZero()
    {
        var ring = new ushort[1 + 16 * 3 / 16];
        ring[0] = BitConverter.HalfToUInt16Bits((Half)2);
        var values = new float[16];
        HfExl3Tables.DecodeRing(ring, 3, values);
        // mul1(0): bytes of 0 sum to 0, h = 1024; 1024 * half 0x1eee + half 0xc931, rounded to f16.
        float expected = (float)(Half)(1024 * (double)BitConverter.UInt16BitsToHalf(0x1EEE) + (double)BitConverter.UInt16BitsToHalf(0xC931)) * 2;
        Assert.All(values, v => Assert.Equal(expected, v));
    }

    /// <summary>
    /// turboderp/Inkling-2-Mini-exl3 sc_2.10bpw: the per-expert modules stack into the canonical expert banks, and the quantized
    /// <c>model.llm.embed</c> becomes the token embedding.
    /// </summary>
    [Fact]
    public void Inkling2PerExpertModulesAndQuantizedEmbeddingImport()
    {
        string dir = InklingCut();

        var model = HuggingFaceImporter.Open(dir);
        Assert.Equal(new Shape([4, 1152, 2304]), model.Weights["layers.0.mlp.experts.gate.weight"].Shape);
        Assert.Equal(new Shape([4, 1152, 2304]), model.Weights["layers.0.mlp.experts.up.weight"].Shape);
        Assert.Equal(new Shape([4, 2304, 1152]), model.Weights["layers.0.mlp.experts.down.weight"].Shape);
        Assert.Equal(new Shape([1024, 2304]), model.Weights["token_embedding.weight"].Shape);

        using var config = HfConfig.Load(dir);
        using var checkpoint = SafetensorsCheckpoint.Open(dir);
        var resolved = HfExl3Weights.Resolve(config, checkpoint.Tensors);
        var expert = Read(resolved["model.llm.layers.0.mlp.experts.2.up_proj.weight"].ToWeightInfo());
        var bank = Read(model.Weights["layers.0.mlp.experts.up.weight"]);
        Assert.True(bank.AsSpan(2 * expert.Length, expert.Length).SequenceEqual(expert));

        // The sc_* branch bundles the DSpark drafter at the top level (#822): the cut keeps it, the target mapping leaves it out.
        SkipWithoutBundledDrafter(dir);
        Assert.Contains("fuse_weight", checkpoint.Tensors.Keys);
        Assert.Contains("markov_head.markov_w1.weight", checkpoint.Tensors.Keys);
        Assert.Contains(resolved.Keys, name => name.StartsWith("layers.0.self_attn.k_proj_ctx.", StringComparison.Ordinal));
        Assert.DoesNotContain(model.Weights.Keys, name => name.Contains("markov", StringComparison.Ordinal) || name.Contains("_ctx", StringComparison.Ordinal));
    }

    /// <summary>
    /// The bundled drafter itself (#918) opens as <c>&lt;checkpoint&gt;/mtp.safetensors</c>: its EXL3-quantized draft layer decodes into the canonical
    /// <c>dflash</c> weights (block K / V and the context K / V projections), the softmax tap mixes, the tiled mask embedding and the Markov head over
    /// the unpadded vocabulary, folded into the target's unembed. The cut keeps drafter layer 0 and no unembed, so a copy adds layer 0's quantized
    /// tensors again as layers 1 and 2, the full 24 target layers in its config and a stand-in unembed shard (1024 rows) and vocabulary.
    /// </summary>
    [Fact]
    public void Inkling2BundledDrafterImports()
    {
        string dir = InklingCut();
        SkipWithoutBundledDrafter(dir);

        foreach (var file in Directory.EnumerateFiles(dir).Where(f => Path.GetFileName(f) != "config.json"))
        {
            File.CreateSymbolicLink(Path.Combine(_directory, Path.GetFileName(file)), file);
        }

        var config = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "config.json")))!;
        config["text_config"]!["num_hidden_layers"] = 24;
        config["text_config"]!["vocab_size"] = 1024;
        config["text_config"]!["unpadded_vocab_size"] = 1000;
        File.WriteAllText(Path.Combine(_directory, "config.json"), config.ToJsonString());
        var unembed = new float[1024 * 2304];
        var rng = new Random(918);
        for (int i = 0; i < unembed.Length; i++)
        {
            unembed[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
        }

        var extra = new SafetensorsWriter().AddBF16("model.llm.unembed.weight", [1024, 2304], unembed);
        using (var cut = SafetensorsFile.Open(Path.Combine(dir, "model.safetensors")))
        {
            foreach (var (name, tensor) in cut.Tensors.Where(t => t.Key.StartsWith("layers.0.", StringComparison.Ordinal)))
            {
                var bytes = tensor.ToWeightInfo().ReadArray();
                foreach (int layer in new[] { 1, 2 })
                {
                    extra.Add($"layers.{layer}." + name["layers.0.".Length..], tensor.DType, tensor.Shape, bytes);
                }
            }
        }

        extra.Write(Path.Combine(_directory, "extra.safetensors"));

        var drafter = HuggingFaceImporter.Open(Path.Combine(_directory, "mtp.safetensors"));
        try
        {
            Assert.Equal("dflash", drafter.Architecture);
            Assert.Equal([5, 23, 41, 48], drafter.Arch<int[]>("target_layers"));
            Assert.Equal(1025, drafter.Arch<int>("sliding_window"));
            Assert.Equal(3, drafter.Arch<int>("layer_count"));
            Assert.Equal([1, 0, 1], drafter.Arch<int[]>("sliding_layers"));
            Assert.Equal(new Shape([3072, 2304]), drafter.Weights["layers.0.attention.q.weight"].Shape);
            Assert.Equal(new Shape([1024, 2304]), drafter.Weights["layers.0.attention.context_k.weight"].Shape);
            Assert.Equal(new Shape([1024, 2304]), drafter.Weights["layers.0.attention.context_v.weight"].Shape);
            Assert.Equal(new Shape([2304, 9216]), drafter.Weights["layers.0.mlp.down.weight"].Shape);
            Assert.Equal(new Shape([7, 2304]), drafter.Weights["mask_embedding.weight"].Shape);
            Assert.Equal(new Shape([1000, 256]), drafter.Weights["markov.w1.weight"].Shape);
            Assert.Equal(new Shape([768, 5120]), drafter.Weights["markov.joint.weight"].Shape);
            Assert.Equal(new Shape([1000, 256]), drafter.Weights["markov.w2.weight"].Shape);
            Assert.Equal(new Shape([2304]), drafter.Weights["embedding_norm.weight"].Shape);

            // The tap mixes are softmax rows; the decoded projections and the fold are finite and not degenerate.
            foreach (var mix in new[] { "layers.0.context.mix", "layers.2.context.mix", "markov.context_mix" })
            {
                var alpha = MemoryMarshal.Cast<byte, float>(Read(drafter.Weights[mix])).ToArray();
                Assert.Equal(4, alpha.Length);
                Assert.Equal(1.0, alpha.Sum(), 5);
            }

            foreach (var name in new[] { "layers.0.attention.context_k.weight", "layers.0.mlp.down.weight", "markov.w2.weight" })
            {
                var w = drafter.Weights[name];
                float[] values = w.Type == DataType.F32 ? MemoryMarshal.Cast<byte, float>(Read(w)).ToArray() : Values(w);
                double rms = Math.Sqrt(values.Average(v => (double)v * v));
                Assert.True(values.All(float.IsFinite) && rms > 1e-4 && rms < 10, $"{name}: rms {rms}");
            }
        }
        finally
        {
            foreach (var resource in drafter.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    /// <summary>The Inkling 2 Mini cut; skips when it is absent.</summary>
    private static string InklingCut()
    {
        string dir = Path.Combine(s_root, "Inkling-2-Mini-exl3-2.10bpw-cut");
        if (!File.Exists(Path.Combine(dir, "model.safetensors")))
        {
            Assert.Skip("checkpoint not present");
        }

        return dir;
    }

    /// <summary>
    /// Skips on the older cut of the same name (#763, artifact <c>models/exl3-table-cuts-issue-763.tar.gz</c>), which dropped the bundled drafter
    /// (#1136): the drafter tests need the #822 cut (artifact <c>models/exl3-inkling2-sc-drafter-cut-issue-1136.tar.gz</c>, with the reference tables).
    /// </summary>
    private static void SkipWithoutBundledDrafter(string dir)
    {
        using var cut = SafetensorsFile.Open(Path.Combine(dir, "model.safetensors"));
        if (!cut.Tensors.ContainsKey("fuse_weight"))
        {
            Assert.Skip("the Inkling 2 cut predates #822 and has no bundled drafter: fetch models/exl3-inkling2-sc-drafter-cut-issue-1136.tar.gz");
        }
    }

    /// <summary>Only the top-level drafter names of an EXL3 <c>sc_*</c> branch are skipped; the target's tensors are all below <c>model.</c>.</summary>
    [Theory]
    [InlineData("fuse_weight", true)]
    [InlineData("mask_embed", true)]
    [InlineData("norm.weight", true)]
    [InlineData("markov_head.rnn_proj.weight", true)]
    [InlineData("layers.2.self_attn.k_proj_ctx.weight", true)]
    [InlineData("layers.0.dflare_norm.weight", true)]
    [InlineData("model.llm.norm.weight", false)]
    [InlineData("model.llm.layers.0.self_attn.q_proj.weight", false)]
    [InlineData("model.llm.embed.weight", false)]
    public void Inkling2BundledDrafterNames(string name, bool drafter)
        => Assert.Equal(drafter, Inkling2HfMapping.IsBundledDrafterTensor(name));

    /// <summary>
    /// turboderp/Qwen3.8-Flash-Next-exl3 1.66bpw_h4_ng3: the decoded PLE shards join into the n-gram table whatever their count (exllamav3 re-shards
    /// it: 101 shards of 2500012 rows, 128 in the release; the cut keeps 4096 rows of shard 0).
    /// </summary>
    [Fact]
    public void Qwen38NGramShardsImport()
    {
        string dir = Path.Combine(s_root, "Qwen3.8-Flash-Next-exl3-1.66bpw-cut");
        if (!File.Exists(Path.Combine(dir, "model.safetensors")))
        {
            Assert.Skip("checkpoint not present");
        }

        var model = HuggingFaceImporter.Open(dir);
        Assert.Equal(new Shape([4096, 160]), model.Weights["layers.1.ngram.table.weight"].Shape);
        Assert.Equal(new Shape([1024, 2560]), model.Weights["token_embedding.weight"].Shape);
    }

    /// <summary>
    /// turboderp/Hy4-flash-exl3 sc_2.00bpw: exllamav3 joins the Engram module's per-stream / per-head tensors (key_proj, norm_key / norm_query
    /// [S, H], head_norm, branch_scales); they map to the same canonical weights as the release's separate ones. The cut keeps 4096 table rows
    /// (config: engram_layer_ids [2]).
    /// </summary>
    [Fact]
    public void Hy4FlashJoinedEngramTensorsImport()
    {
        string dir = Path.Combine(s_root, "Hy4-flash-exl3-2.00bpw-cut");
        if (!File.Exists(Path.Combine(dir, "model.safetensors")))
        {
            Assert.Skip("checkpoint not present");
        }

        var model = HuggingFaceImporter.Open(dir);
        Assert.Equal(new Shape([4096, 96]), model.Weights["layers.1.engram.table.weight"].Shape);
        Assert.Equal(new Shape([5 * 3072, 1536]), model.Weights["layers.1.engram.kv.weight"].Shape);
        Assert.Equal(new Shape([5, 3072]), model.Weights["layers.1.engram.kv.bias"].Shape);
        Assert.Equal(new Shape([16, 96]), model.Weights["layers.1.engram.lookup_norm.weight"].Shape);
        Assert.Equal(new Shape([4, 3072]), model.Weights["layers.1.engram.hc_scale"].Shape);

        using var checkpoint = SafetensorsCheckpoint.Open(dir);
        var key = Values(checkpoint.Tensors["model.layers.1.engram_layer.norm_key.weight"].ToWeightInfo());
        var query = Values(checkpoint.Tensors["model.layers.1.engram_layer.norm_query.weight"].ToWeightInfo());
        var gate = MemoryMarshal.Cast<byte, float>(Read(model.Weights["layers.1.engram.gate"]));
        Assert.Equal(4 * 3072, gate.Length);
        for (int i = 0; i < gate.Length; i++)
        {
            Assert.Equal(key[i] * query[i], gate[i]);
        }

        var bias = MemoryMarshal.Cast<byte, float>(Read(model.Weights["layers.1.engram.kv.bias"]));
        var keyBias = Values(checkpoint.Tensors["model.layers.1.engram_layer.key_proj.bias"].ToWeightInfo());
        var valueBias = Values(checkpoint.Tensors["model.layers.1.engram_layer.value_proj.bias"].ToWeightInfo());
        Assert.Equal([.. keyBias, .. valueBias], bias.ToArray());
    }

    /// <summary>
    /// DeepSeek-V4 grouped output projection: exllamav3 stores <c>attn.wo_a</c> as one module per group (<c>wo_a.slice.g</c>, older versions
    /// <c>wo_a.g</c>), output rows [g · o_lora_rank, (g + 1) · o_lora_rank); they join into <c>wo_a.weight</c> [o_groups · o_lora_rank, group width].
    /// </summary>
    [Theory]
    [InlineData("DeepSeek-V4.1-Flash-exl3-1.68bpw-cut", ".slice.")]
    [InlineData("DeepSeek-V4-Flash-exl3-4.0bpw-cut", ".")]
    public void DeepseekV4OutputGroupsAreJoinedByRows(string cut, string separator)
    {
        string dir = Path.Combine(s_root, cut);
        if (!File.Exists(Path.Combine(dir, "model.safetensors")))
        {
            Assert.Skip("checkpoint not present");
        }

        using var config = HfConfig.Load(dir);
        using var checkpoint = SafetensorsCheckpoint.Open(dir);
        var resolved = HfExl3Weights.Resolve(config, checkpoint.Tensors);
        var weight = resolved["layers.0.attn.wo_a.weight"];
        Assert.Equal([8 * 1024, 4096], weight.Shape);
        Assert.DoesNotContain(resolved.Keys, name => name.Contains("wo_a.", StringComparison.Ordinal) && !name.EndsWith("wo_a.weight", StringComparison.Ordinal));
        var all = Read(weight.ToWeightInfo());
        var row = new byte[4096 * 2];
        foreach (int group in new[] { 0, 5, 7 })
        {
            var decoder = HfExl3Weights.CreateDecoder($"layers.0.attn.wo_a{separator}{group}", checkpoint.Tensors);
            foreach (int r in new[] { 0, 511, 1023 })
            {
                decoder.DecodeRow(r, row);
                Assert.True(row.AsSpan().SequenceEqual(all.AsSpan((group * 1024 + r) * row.Length, row.Length)), $"group {group} row {r}");
            }
        }

        var model = HuggingFaceImporter.Open(dir);
        Assert.Contains(model.Weights.Keys, name => name.StartsWith("layers.0.attention.", StringComparison.Ordinal));
    }

    private static ushort[] Ring(Random rng, int rings, int words)
    {
        var data = new ushort[rings * words];
        for (int r = 0; r < rings; r++)
        {
            data[r * words] = BitConverter.HalfToUInt16Bits((Half)(0.05f + rng.NextSingle() * 0.1f));
            for (int w = 1; w < words; w++)
            {
                data[r * words + w] = (ushort)rng.Next(65536);
            }
        }

        return data;
    }

    private static float[] Values(WeightInfo weight) => [.. MemoryMarshal.Cast<byte, Half>(Read(weight)).ToArray().Select(v => (float)v)];

    private static byte[] Read(WeightInfo weight)
    {
        var bytes = new byte[weight.Source.ByteLength];
        weight.Source.Read(0, bytes);
        return bytes;
    }
}
