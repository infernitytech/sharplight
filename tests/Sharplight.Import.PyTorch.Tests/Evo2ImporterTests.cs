using System.Runtime.InteropServices;
using Sharplight.Models;
using Xunit;

namespace Sharplight.Import.PyTorch.Tests;

/// <summary>
/// <see cref="Evo2Importer"/> (#1850) on a synthetic checkpoint in vortex's layout: one block of each kind (HCS, HCM with 128 taps, HCL, attention),
/// Transformer Engine extra state as pickled <c>io.BytesIO</c>, the evo2 YAML beside it. Values are arange-based, so the reorders are checked exactly.
/// The numerics against vortex are EvoReferenceTests (Sharplight.Embeddings.Tests).
/// </summary>
public sealed class Evo2ImporterTests : IDisposable
{
    private const int Hidden = 8;
    private const int Heads = 2;
    private const int HeadDim = Hidden / Heads;
    private const int Inner = 12;
    private readonly string _dir = CheckpointFiles.NewDirectory();

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private const string Yaml = """
        model_name: test-evo2
        hidden_size: 8
        num_attention_heads: 2   # head size 4
        eps: 0.000001
        rotary_emb_base: 10000
        rotary_emb_scaling_factor: 4
        use_interpolated_rotary_pos_emb: True
        max_seqlen: 4096
        mlp_activation: gelu
        evo2_style_activations: True
        column_split_hyena: False
        column_split: True
        interleave: True
        tie_embeddings: True
        """;

    private static readonly float[] s_invFreq = [1f, 0.0996f];   // bf16-rounded base^(-2i/4) = 1, 0.01 → stored values

    private string WriteCheckpoint(string name, bool withYaml)
    {
        var tensors = new List<(string Name, long[] Shape, float[] Values)>();
        void Tensor(string n, params long[] shape)
        {
            long count = shape.Aggregate(1L, (a, b) => a * b);
            tensors.Add((n, shape, [.. Enumerable.Range(0, (int)count).Select(i => (float)(i + 1))]));
        }

        Tensor("embedding_layer.weight", 512, Hidden);
        Tensor("norm.scale", Hidden);
        Tensor("unembed.weight", 512, Hidden);
        for (int b = 0; b < 4; b++)
        {
            string p = $"blocks.{b}.";
            Tensor(p + "pre_norm.scale", Hidden);
            Tensor(p + "post_norm.scale", Hidden);
            Tensor(p + "mlp.l1.weight", Inner, Hidden);
            Tensor(p + "mlp.l2.weight", Inner, Hidden);
            Tensor(p + "mlp.l3.weight", Hidden, Inner);
            if (b == 3)
            {
                Tensor(p + "inner_mha_cls.Wqkv.weight", 3 * Hidden, Hidden);
                Tensor(p + "inner_mha_cls.out_proj.weight", Hidden, Hidden);
                Tensor(p + "inner_mha_cls.out_proj.bias", Hidden);
                tensors.Add((p + "inner_mha_cls.rotary_emb.inv_freq", [2], s_invFreq));
                continue;
            }

            Tensor(p + "projections.weight", 3 * Hidden, Hidden);
            Tensor(p + "filter.short_filter_weight", 3 * Hidden, 1, 3);
            Tensor(p + "out_filter_dense.weight", Hidden, Hidden);
            Tensor(p + "out_filter_dense.bias", Hidden);
            switch (b)
            {
                case 0:
                    Tensor(p + "filter.h", 2, 1, 7);      // HCS: 2 groups of 4 channels, 7 taps
                    break;
                case 1:
                    Tensor(p + "filter.h", 2, 1, 128);    // HCM: FFT-convolved, reversed on import
                    Tensor(p + "filter.D", Hidden);
                    break;
                default:
                    tensors.Add((p + "filter.log_poles", [Hidden, 2, 1], [.. Enumerable.Range(0, 2 * Hidden).Select(i => -0.1f * (i + 1))]));
                    Tensor(p + "filter.residues", Hidden, 2);
                    Tensor(p + "filter.D", Hidden);
                    break;
            }
        }

        var pickle = new PickleBuilder().Proto(2).EmptyOrderedDict();
        var storages = new List<(string, byte[])>();
        for (int i = 0; i < tensors.Count; i++)
        {
            var (n, shape, values) = tensors[i];
            var strides = new long[shape.Length];
            long stride = 1;
            for (int d = shape.Length - 1; d >= 0; d--)
            {
                strides[d] = stride;
                stride *= shape[d];
            }

            pickle.Tensor(n, "FloatStorage", i.ToString(System.Globalization.CultureInfo.InvariantCulture), values.Length, 0, shape, strides);
            storages.Add((i.ToString(System.Globalization.CultureInfo.InvariantCulture), CheckpointFiles.Floats(values)));
            if (n.EndsWith("projections.weight", StringComparison.Ordinal))
            {
                // Transformer Engine's FP8 metadata: io.BytesIO(...), read as an inert object and dropped.
                pickle.Text(n.Replace("weight", "_extra_state", StringComparison.Ordinal)).Global("_io", "BytesIO").Text("fp8 meta").Tuple(1).Reduce().SetItem();
            }
        }

        string dir = Path.Combine(_dir, name);
        Directory.CreateDirectory(dir);
        string written = CheckpointFiles.WriteZip(dir, pickle.Stop().ToArray(), [.. storages]);
        string path = Path.Combine(dir, name + ".pt");
        File.Move(written, path);
        if (withYaml)
        {
            File.WriteAllText(Path.Combine(dir, "test-evo2.yml"), Yaml);
        }

        return dir;
    }

    private static float[] Floats(WeightInfo w)
    {
        var bytes = new byte[w.Shape.Elements() * w.Type.ElementSize];
        w.Read(bytes);
        return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
    }

    [Fact]
    public void MapsEveryBlockKind()
    {
        string dir = WriteCheckpoint("test-evo2", withYaml: true);
        var importer = new Evo2Importer();
        Assert.True(importer.CanOpen(dir));
        var source = importer.Open(dir);
        try
        {
            Check(source);
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    private static void Check(ModelSource source)
    {
        Assert.Equal("striped_hyena", source.Architecture);
        Assert.Equal(["hyena_fir", "hyena_fir", "hyena", "attention"], source.Arch<string[]>("block_kinds"));
        Assert.Equal(["gelu", "identity", "identity", "identity"], source.Arch<string[]>("mlp.activations"));
        Assert.Equal(Heads, source.Arch<int>("attention.head_count"));
        Assert.Equal(0.25f, source.Arch<float>("rope.freq_scale"));
        Assert.Equal(4096, source.Arch<int>("context_length"));
        Assert.Equal(3, source.Arch<int>("hyena.short_filter_length"));
        Assert.Equal("dna", source.Get<string>(CanonicalKeys.BioSequenceAlphabet));
        Assert.Equal("greedy", source.Get<string>(CanonicalKeys.TokenizerModel));
        Assert.DoesNotContain("lm_head.weight", source.Weights.Keys);   // tied

        // Interleave → x2 | x1 | v: canonical row b·H + i is stored row 3i + b (row r holds 8r + 1 ... 8r + 8).
        var input = Floats(source.Weights["layers.0.hyena.in.weight"]);
        for (int b = 0; b < 3; b++)
        {
            for (int i = 0; i < Hidden; i++)
            {
                Assert.Equal(Hidden * (3 * i + b) + 1, input[(b * Hidden + i) * Hidden]);
            }
        }

        var conv = Floats(source.Weights["layers.0.hyena.conv.weight"]);
        Assert.Equal(new[] { 3L * Hidden, 3 }, source.Weights["layers.0.hyena.conv.weight"].Shape.Dims.Select(d => d.Fixed).ToArray());
        Assert.Equal(3 * (3 * 1 + 2) + 1, conv[(2 * Hidden + 1) * 3]);   // v of channel 1 = stored row 5

        // HCS filter per channel (group c / 4), taps as stored; HCM reversed (tap 0, the current row, last).
        var hcs = Floats(source.Weights["layers.0.hyena.filter.weight"]);
        Assert.Equal(1, hcs[0]);
        Assert.Equal(7 + 1, hcs[5 * 7]);
        var hcm = Floats(source.Weights["layers.1.hyena.filter.weight"]);
        Assert.Equal(128, hcm[0]);
        Assert.Equal(1, hcm[127]);
        Assert.Equal(128 + 1, hcm[(5 * 128) + 127]);
        Assert.Contains("layers.1.hyena.d", source.Weights.Keys);
        Assert.DoesNotContain("layers.0.hyena.d", source.Weights.Keys);

        // HCL: real poles exp(log_pole) and residues as complex (re, 0).
        var poles = Floats(source.Weights["layers.2.hyena.poles"]);
        Assert.Equal(MathF.Exp(-0.1f), poles[0], 6);
        Assert.Equal(0, poles[1]);
        Assert.Equal(new[] { 1f, 0f, 2f, 0f }, Floats(source.Weights["layers.2.hyena.residues"])[..4]);

        // Attention: per head q | k | v → q | k | v; rope divisors base^(-2i/d) / stored.
        var qkv = Floats(source.Weights["layers.3.attention.qkv.weight"]);
        Assert.Equal(Hidden * (3 * HeadDim) + 1, qkv[HeadDim * Hidden]);   // q of head 1 = stored rows 12 ...
        Assert.Equal(Hidden * HeadDim + 1, qkv[Hidden * Hidden]);           // k of head 0 = stored rows 4 ...
        var factors = Floats(source.Weights["layers.3.attention.rope_factors"]);
        Assert.Equal(1f, factors[0], 6);
        Assert.Equal(0.01f / 0.0996f, factors[1], 5);
    }

    [Fact]
    public void UsesThePublishedConfigOfAKnownName()
    {
        // evo2-40b-1m.yml, by the checkpoint's name (the repositories ship no YAML).
        string dir = Path.Combine(_dir, "evo2_40b");
        Directory.CreateDirectory(dir);
        var config = Evo2Config.Find(Path.Combine(dir, "evo2_40b.pt"));
        Assert.NotNull(config);
        Assert.Equal(64, config.HeadCount);
        Assert.Equal(1000000f, config.RopeBase);
        Assert.Equal(128f, config.RopeScalingFactor);
        Assert.Equal(1048576, config.ContextLength);
        Assert.True(config.ActivateFirstLayerOnly);
        Assert.Empty(config.Unsupported());
        Assert.Null(Evo2Config.Find(Path.Combine(dir, "evo2_unknown.pt")));
        Assert.Null(Evo2Config.Find(Path.Combine(dir, "evo2_1b_base.pt"))!.RopeScalingFactor);
    }

    [Fact]
    public void RejectsAnUnknownNameWithoutConfig()
    {
        string dir = WriteCheckpoint("my_evo2", withYaml: false);
        var importer = new Evo2Importer();
        Assert.True(importer.CanOpen(dir));
        var error = Assert.Throws<NotSupportedException>(() => importer.Open(dir));
        Assert.Contains("no Evo 2 config", error.Message, StringComparison.Ordinal);
    }
}
