using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Models;
using Xunit;

namespace Sharplight.Import.PyTorch.Tests;

/// <summary>
/// <see cref="Esm3Importer"/> (#1852) on a synthetic checkpoint in the esm package's ESM3 layout (two blocks, geometric attention in block 0, every
/// track embedding and head), laid out like the downloaded repository (data/weights/esm3_*.pth beside a structure encoder file). Checks the split of
/// the fused projections, the dropped tracks and the folded token embedding exactly. The numerics against the package are BioSequenceReferenceTests
/// (Sharplight.Embeddings.Tests).
/// </summary>
public sealed class Esm3ImporterTests : IDisposable
{
    private const int Hidden = 64;     // one head of 64
    private const int Ffn = 16;
    private const int Vocab = 64;
    private const int Layers = 2;
    private readonly string _dir = CheckpointFiles.NewDirectory();

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private static float Value(int tensor, long i) => (float)(((i * 7) + (tensor * 13)) % 17) / 16f - 0.5f;

    private readonly Dictionary<string, float[]> _values = new(StringComparer.Ordinal);

    private string WriteRepository()
    {
        var tensors = new List<(string Name, long[] Shape)>
        {
            ("encoder.sequence_embed.weight", [Vocab, Hidden]),
            ("encoder.plddt_projection.weight", [Hidden, 16]),
            ("encoder.plddt_projection.bias", [Hidden]),
            ("encoder.structure_per_res_plddt_projection.weight", [Hidden, 16]),
            ("encoder.structure_per_res_plddt_projection.bias", [Hidden]),
            ("encoder.structure_tokens_embed.weight", [4101, Hidden]),
            ("encoder.ss8_embed.weight", [11, Hidden]),
            ("encoder.sasa_embed.weight", [19, Hidden]),
            ("encoder.residue_embed.weight", [1478, Hidden]),
            ("transformer.norm.weight", [Hidden]),
        };
        for (int k = 0; k < 8; k++)
        {
            tensors.Add(($"encoder.function_embed.{k}.weight", [260, Hidden / 8]));
        }

        foreach (string head in new[] { "sequence", "structure", "ss8" })
        {
            long rows = head switch { "sequence" => Vocab, "structure" => 4096, _ => 11 };
            string p = $"output_heads.{head}_head.";
            tensors.AddRange([(p + "0.weight", [Hidden, Hidden]), (p + "0.bias", [Hidden]), (p + "2.weight", [Hidden]), (p + "2.bias", [Hidden]),
                (p + "3.weight", [rows, Hidden]), (p + "3.bias", [rows])]);
        }

        for (int b = 0; b < Layers; b++)
        {
            string p = $"transformer.blocks.{b}.";
            if (b == 0)
            {
                tensors.AddRange([(p + "geom_attn.s_norm.weight", [Hidden]), (p + "geom_attn.proj.weight", [40, Hidden]),
                    (p + "geom_attn.out_proj.weight", [Hidden, 8]), (p + "geom_attn.distance_scale_per_head", [2]), (p + "geom_attn.rotation_scale_per_head", [2])]);
            }

            tensors.AddRange([(p + "attn.layernorm_qkv.0.weight", [Hidden]), (p + "attn.layernorm_qkv.0.bias", [Hidden]),
                (p + "attn.layernorm_qkv.1.weight", [3 * Hidden, Hidden]), (p + "attn.q_ln.weight", [Hidden]), (p + "attn.k_ln.weight", [Hidden]),
                (p + "attn.out_proj.weight", [Hidden, Hidden]), (p + "ffn.0.weight", [Hidden]), (p + "ffn.0.bias", [Hidden]),
                (p + "ffn.1.weight", [2 * Ffn, Hidden]), (p + "ffn.3.weight", [Hidden, Ffn])]);
        }

        var pickle = new PickleBuilder().Proto(2).EmptyOrderedDict();
        var storages = new List<(string, byte[])>();
        for (int i = 0; i < tensors.Count; i++)
        {
            var (name, shape) = tensors[i];
            long count = shape.Aggregate(1L, (a, b) => a * b);
            var values = new float[count];
            for (long j = 0; j < count; j++)
            {
                values[j] = Value(i, j);
            }

            _values[name] = values;
            var strides = new long[shape.Length];
            long stride = 1;
            for (int d = shape.Length - 1; d >= 0; d--)
            {
                strides[d] = stride;
                stride *= shape[d];
            }

            string key = i.ToString(CultureInfo.InvariantCulture);
            pickle.Tensor(name, "FloatStorage", key, count, 0, shape, strides);
            storages.Add((key, CheckpointFiles.Floats(values)));
        }

        string repository = Path.Combine(_dir, "esm3-test");
        string weights = Path.Combine(repository, "data", "weights");
        Directory.CreateDirectory(weights);
        File.Move(CheckpointFiles.WriteZip(weights, pickle.Stop().ToArray(), [.. storages]), Path.Combine(weights, "esm3_test_v1.pth"));
        File.WriteAllText(Path.Combine(weights, "esm3_structure_encoder_v0.pth"), "not a trunk");
        File.WriteAllText(Path.Combine(repository, "config.json"), "{}");
        return repository;
    }

    private static float[] Floats(WeightInfo w)
    {
        var bytes = new byte[w.Shape.Elements() * w.Type.ElementSize];
        w.Read(bytes);
        return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
    }

    [Fact]
    public void MapsTheSequenceTrackOntoTheDecoder()
    {
        string repository = WriteRepository();
        var importer = new Esm3Importer();
        Assert.True(importer.CanOpen(repository));
        Assert.Equal(ModelKinds.BioSequence, importer.Inspect(ModelInspectionSource.FromPath(repository))?.Kind);
        var source = importer.Open(repository);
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

    [Fact]
    public void RefusesOtherCheckpoints()
    {
        string file = CheckpointFiles.WriteZip(_dir, new PickleBuilder().Proto(2).EmptyOrderedDict().Stop().ToArray());
        string pth = Path.ChangeExtension(file, ".pth");
        File.Move(file, pth);
        Assert.False(new Esm3Importer().CanOpen(pth));
        Assert.False(new Esm3Importer().CanOpen(_dir));
    }

    private void Check(ModelSource source)
    {
        Assert.Equal("decoder", source.Architecture);
        Assert.Equal("esm3-test", source.Get<string>(CanonicalKeys.Name));
        Assert.Equal(Layers, source.Arch<int>("layer_count"));
        Assert.Equal(Ffn, source.Arch<int>("ffn_hidden_size"));
        Assert.Equal(1, source.Arch<int>("attention.head_count"));
        Assert.False(source.Arch<bool>("attention.causal"));
        Assert.Equal("layer", source.Arch<string>("attention.qk_norm_type"));
        Assert.Equal((float)(1 / Math.Sqrt(Layers / 36.0)), source.Arch<float>("residual.scale"));
        Assert.Equal("protein", source.Get<string>(CanonicalKeys.BioSequenceAlphabet));
        Assert.Equal("greedy", source.Get<string>(CanonicalKeys.TokenizerModel));
        Assert.Equal(32, source.Get<int>(CanonicalKeys.TokenizerMaskId));

        // Only the sequence track: no geometric attention, no other heads, no raw track embeddings.
        Assert.DoesNotContain(source.Weights.Keys, k => k.Contains("geom", StringComparison.Ordinal) || k.Contains("structure", StringComparison.Ordinal)
            || k.StartsWith("encoder.", StringComparison.Ordinal) || k.StartsWith("output_heads.", StringComparison.Ordinal));
        Assert.Equal(_values["output_heads.sequence_head.3.weight"], Floats(source.Weights["mlm_head.decoder.weight"]));
        Assert.Equal(_values["transformer.norm.weight"], Floats(source.Weights["output_norm.weight"]));

        // Fused q | k | v and gate | up split by rows.
        var qkv = _values["transformer.blocks.1.attn.layernorm_qkv.1.weight"];
        Assert.Equal(qkv[(Hidden * Hidden)..(2 * Hidden * Hidden)], Floats(source.Weights["layers.1.attention.k.weight"]));
        Assert.Equal(qkv[(2 * Hidden * Hidden)..], Floats(source.Weights["layers.1.attention.v.weight"]));
        var gateUp = _values["transformer.blocks.0.ffn.1.weight"];
        Assert.Equal(gateUp[..(Ffn * Hidden)], Floats(source.Weights["layers.0.mlp.gate.weight"]));
        Assert.Equal(gateUp[(Ffn * Hidden)..], Floats(source.Weights["layers.0.mlp.up.weight"]));
        Assert.Equal(_values["transformer.blocks.0.attn.q_ln.weight"], Floats(source.Weights["layers.0.attention.q_norm.weight"]));
        Assert.Equal(_values["transformer.blocks.0.ffn.0.bias"], Floats(source.Weights["layers.0.post_attention_norm.bias"]));

        // Folded embedding: sequence + pLDDT projections of rbf(1) / rbf(0) + structure (BOS / EOS / mask by sequence token) + SS8 / SASA pad + function pad.
        var embedding = Floats(source.Weights["token_embedding.weight"]);
        Assert.Equal(Vocab * Hidden, embedding.Length);
        foreach (var (token, structureToken) in new[] { (0, 4098), (2, 4097), (1, 4099), (31, 4100), (5, 4096), (40, 4096) })
        {
            for (int i = 0; i < Hidden; i++)
            {
                double expected = _values["encoder.sequence_embed.weight"][(token * Hidden) + i]
                    + Projection("encoder.plddt_projection", 1, i) + Projection("encoder.structure_per_res_plddt_projection", 0, i)
                    + _values["encoder.structure_tokens_embed.weight"][(structureToken * Hidden) + i]
                    + _values["encoder.ss8_embed.weight"][i] + _values["encoder.sasa_embed.weight"][i]
                    + _values[$"encoder.function_embed.{i / (Hidden / 8)}.weight"][i % (Hidden / 8)];
                Assert.Equal(expected, embedding[(token * Hidden) + i], 4);
            }
        }
    }

    private double Projection(string module, double plddt, int output)
    {
        double sum = _values[module + ".bias"][output];
        for (int b = 0; b < 16; b++)
        {
            double z = (plddt - (b / 15.0)) * 16;
            sum += _values[module + ".weight"][(output * 16) + b] * Math.Exp(-(z * z));
        }

        return sum;
    }
}
