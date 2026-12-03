using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary>
/// GGUF tensors the importer splits into several weights (<see cref="GgufFusedTensor"/>, #408): importance matrix files hold one entry for
/// them, as llama-imatrix does, and their parts read it.
/// </summary>
public class GgufFusedTensorTests
{
    private const string QkvGateRecord = "attn_qkv_gate.weight=linear_attention.qkv.weight,linear_attention.z.weight";

    private static void Track(MatMulInputStatistics statistics, string weight, float value, long count = 2)
    {
        var e = statistics.Track(weight, 1, 2)!;
        e.SumSquares[0] = value;
        e.SumSquares[1] = 2 * value;
        e.Sums[0] = value / 2;
        e.Counts[0] = count;
    }

    private static (List<string> Names, IReadOnlyDictionary<string, float[]> Values) Save(MatMulInputStatistics statistics, string? arch, params string[]? recorded)
    {
        var path = Path.Combine(Path.GetTempPath(), $"imatrix-{Guid.NewGuid():N}.gguf");
        try
        {
            int written = ImportanceMatrixFile.Save(path, statistics.Entries.Values, ["calib.txt"], 1, 512, arch, recorded);
            var values = ImportanceMatrixFile.Load(path);
            Assert.Equal(written, values.Count);
            return ([.. values.Keys.Order(StringComparer.Ordinal)], values);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData("qwen3next", "blk.2.ssm_ba.weight", new[] { "linear_attention.beta.weight", "linear_attention.alpha.weight" })]
    [InlineData("plamo2", "blk.2.attn_qkv.weight", new[] { "attention.q.weight", "attention.k.weight", "attention.v.weight" })]
    [InlineData("plamo2", "blk.2.ffn_up.weight", new[] { "mlp.gate.weight", "mlp.up.weight" })]
    public void Always_fused_parts_save_as_one_entry_and_read_back(string arch, string gguf, string[] parts)
    {
        var statistics = new MatMulInputStatistics();
        var weights = parts.Select(p => "layers.2." + p).ToList();
        weights.ForEach(w => Track(statistics, w, 4f));
        var (names, values) = Save(statistics, arch, null);
        Assert.Equal([gguf], names);
        Assert.Equal([2f, 4f], values[gguf]);

        foreach (var known in new[] { weights, [] })
        {
            var backMapping = ImportanceMatrixFile.ToCanonical(values, known, arch, null);
            var back = backMapping.Canonical;
            var unmapped = backMapping.Unmapped;
            Assert.Empty(unmapped);
            Assert.Equal(weights.Order(StringComparer.Ordinal), back.Keys.Order(StringComparer.Ordinal));
            Assert.All(back.Values, v => Assert.Equal([2f, 4f], v));
        }
    }

    [Fact]
    public void Qwen35_parts_are_fused_only_when_the_source_file_had_them_fused()
    {
        var statistics = new MatMulInputStatistics();
        Track(statistics, "layers.0.linear_attention.qkv.weight", 4f);
        Track(statistics, "layers.0.linear_attention.z.weight", 4f);
        Track(statistics, "layers.0.linear_attention.out.weight", 1f);
        Assert.Equal(["blk.0.attn_gate.weight", "blk.0.attn_qkv.weight", "blk.0.ssm_out.weight"], Save(statistics, "qwen35", null).Names);
        Assert.Equal(["blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight"], Save(statistics, "qwen35", QkvGateRecord).Names);
    }

    [Fact]
    public void Parts_with_different_inputs_or_missing_parts_keep_their_own_entries()
    {
        var statistics = new MatMulInputStatistics();
        Track(statistics, "layers.0.linear_attention.beta.weight", 4f);
        Track(statistics, "layers.0.linear_attention.alpha.weight", 5f);
        Track(statistics, "layers.1.linear_attention.beta.weight", 4f);
        Track(statistics, "layers.2.linear_attention.beta.weight", 4f, count: 2);
        Track(statistics, "layers.2.linear_attention.alpha.weight", 4f, count: 3);
        Assert.Equal(["blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight", "blk.1.ssm_beta.weight", "blk.2.ssm_alpha.weight", "blk.2.ssm_beta.weight"],
            Save(statistics, "qwen3next", null).Names);
    }

    [Fact]
    public void A_part_prefers_its_own_entry()
    {
        var values = new Dictionary<string, float[]>
        {
            ["blk.0.attn_qkv_gate.weight"] = [1f],
            ["blk.0.attn_gate.weight"] = [2f],
            ["blk.1.ffn_up.weight"] = [3f],
            ["blk.2.ssm_ba.weight"] = [4f],
        };
        string[] weights = ["layers.0.linear_attention.qkv.weight", "layers.0.linear_attention.z.weight", "layers.1.mlp.up.weight"];
        var mappedMapping = ImportanceMatrixFile.ToCanonical(values, weights, "qwen35", null);
        var mapped = mappedMapping.Canonical;
        var unmapped = mappedMapping.Unmapped;
        Assert.Equal([1f], mapped["layers.0.linear_attention.qkv.weight"]);
        Assert.Equal([2f], mapped["layers.0.linear_attention.z.weight"]);
        Assert.Equal([3f], mapped["layers.1.mlp.up.weight"]);   // the package has no gate: nothing is made up
        Assert.Equal(3, mapped.Count);
        Assert.Equal(["blk.2.ssm_ba.weight"], unmapped);        // no weight of the package is a part of it
    }

    [Fact]
    public void Import_records_the_splits_of_the_file()
    {
        var (metadata, weights) = Import("qwen35", "attn_qkv_gate.weight", new Shape(6, 4), ("ssm.inner_size", 2u));
        Assert.Equal([QkvGateRecord], (string[])metadata[CanonicalKeys.SourceFusedTensors]);
        Assert.Equal(["layers.0.linear_attention.qkv.weight", "layers.0.linear_attention.z.weight"], weights.Order(StringComparer.Ordinal));
        Assert.False(Import("qwen35", "attn_qkv.weight", new Shape(6, 4), ("ssm.inner_size", 2u)).Metadata.ContainsKey(CanonicalKeys.SourceFusedTensors));

        // Every always-fused table entry is what the mapping's own split gives.
        Assert.Equal(["ssm_ba.weight=linear_attention.beta.weight,linear_attention.alpha.weight"], Recorded("qwen3next", "ssm_ba.weight", new Shape(8, 4)));
        Assert.Equal(["attn_qkv.weight=attention.q.weight,attention.k.weight,attention.v.weight"], Recorded("plamo2", "attn_qkv.weight", new Shape(8, 4)));
        Assert.Equal(["ffn_up.weight=mlp.gate.weight,mlp.up.weight"], Recorded("plamo2", "ffn_up.weight", new Shape(16, 4)));
        foreach (var arch in new[] { "qwen3next", "plamo2" })
        {
            var always = GgufFusedTensor.ToWrite(arch, null).Select(f => f.Format());
            var recorded = arch == "plamo2"
                ? Recorded(arch, "attn_qkv.weight", new Shape(8, 4)).Concat(Recorded(arch, "ffn_up.weight", new Shape(16, 4)))
                : Recorded(arch, "ssm_ba.weight", new Shape(8, 4));
            Assert.Equal(recorded, always);
        }
    }

    private static string[] Recorded(string arch, string suffix, Shape shape) => (string[])Import(arch, suffix, shape).Metadata[CanonicalKeys.SourceFusedTensors];

    /// <summary>The header mapping of a file with the one tensor <c>blk.0.{suffix}</c>.</summary>
    private static (Dictionary<string, object> Metadata, IEnumerable<string> Weights) Import(string arch, string suffix, Shape shape, params (string Key, object Value)[] extra)
    {
        var gguf = new Dictionary<string, object>
        {
            ["general.architecture"] = arch,
            [$"{arch}.block_count"] = 1u,
            [$"{arch}.embedding_length"] = 4u,
            [$"{arch}.feed_forward_length"] = 8u,
            [$"{arch}.attention.layer_norm_rms_epsilon"] = 1e-5f,
            [$"{arch}.attention.head_count"] = 2u,
            [$"{arch}.attention.head_count_kv"] = 1u,
            [$"{arch}.attention.key_length"] = 2u,
            [$"{arch}.rope.dimension_count"] = 2u,
            [$"{arch}.ssm.conv_kernel"] = 4u,
            [$"{arch}.ssm.state_size"] = 2u,
            [$"{arch}.ssm.group_count"] = 2u,
            [$"{arch}.ssm.time_step_rank"] = 4u,
            [$"{arch}.ssm.inner_size"] = 8u,
        };
        foreach (var (key, value) in extra)
        {
            gguf[$"{arch}.{key}"] = value;
        }

        string name = $"blk.0.{suffix}";
        var path = Path.Combine(Path.GetTempPath(), $"fused-{Guid.NewGuid():N}.gguf");
        try
        {
            var writer = new GgufWriter();
            foreach (var (key, value) in gguf)
            {
                writer.AddMetadata(key, value);
            }

            writer.AddTensorNe(name, DataType.F32, new byte[shape.Elements() * sizeof(float)], shape[1].Fixed, shape[0].Fixed);
            writer.Write(path);
            using var file = GgufFile.Open(path);
            var mapping = GgufArchitectureMappings.Find(arch)!;
            var tensors = file.Tensors.ToList();
            var view = new GgufMetadataView(file.Metadata, arch, n => tensors.FirstOrDefault(t => t.Name == n));
            var (_, metadata, weights, _) = GgufImporter.Map(path, file.Metadata, tensors, mapping, view);
            return (metadata, weights.Keys);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
