using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary>
/// Importance matrix names of the pre-mainline fork's <c>zaya</c> GGUFs (#413): its blocks 2i / 2i+1 are layer i's CCA attention / MoE
/// (<see cref="ZayaGgufMapping"/>), so the llama.cpp names carry the block index, not the canonical layer index.
/// </summary>
public class ZayaImatrixNamesTests
{
    private static GgufMetadataView View() => new(new Dictionary<string, object>
    {
        ["general.architecture"] = "zaya",
        ["zaya.block_count"] = 8u,
    }, "zaya");

    /// <summary>Every fork tensor of blocks 6 / 7 (layer 3), with the GGUF name its canonical weight writes.</summary>
    public static TheoryData<string> ForkNames()
    {
        var names = new TheoryData<string>();
        foreach (string suffix in ZayaGgufMapping.AttentionTensors.Keys)
        {
            names.Add($"blk.6.{suffix}");
        }

        foreach (string suffix in ZayaGgufMapping.MoeTensors.Keys)
        {
            names.Add($"blk.7.{suffix}");
        }

        return names;
    }

    [Theory]
    [MemberData(nameof(ForkNames))]
    public void Fork_names_round_trip_through_canonical_names(string gguf)
    {
        string expected = gguf.Contains("cca_val_proj", StringComparison.Ordinal)
            ? "layers.3.attention.v.weight"
            : new ZayaGgufMapping().MapWeightName(gguf, View())!;
        Assert.StartsWith("layers.3.", expected);

        var mappedMapping = ImportanceMatrixFile.ToCanonical(new Dictionary<string, float[]> { [gguf] = [1f] }, "zaya");
        var mapped = mappedMapping.Canonical;
        var unmapped = mappedMapping.Unmapped;
        Assert.Empty(unmapped);
        Assert.Equal(expected, Assert.Single(mapped.Keys));
        var withNamesMapping = ImportanceMatrixFile.ToCanonical(new Dictionary<string, float[]> { [gguf] = [1f] }, [expected], "zaya", null);
        var withNames = withNamesMapping.Canonical;
        unmapped = withNamesMapping.Unmapped;
        Assert.Empty(unmapped);
        Assert.Equal(expected, Assert.Single(withNames.Keys));

        if (!gguf.Contains("cca_val_proj2", StringComparison.Ordinal))
        {
            Assert.Equal(gguf, ImportanceMatrixFile.ToGgufName(expected, "zaya"));
        }
    }

    [Theory]
    [InlineData("layers.0.attention.q.weight", "blk.0.attn_q.weight")]
    [InlineData("layers.0.input_norm.weight", "blk.0.attn_norm.weight")]
    [InlineData("layers.0.post_attention_norm.weight", "blk.1.attn_norm.weight")]
    [InlineData("layers.2.attention.o.weight", "blk.4.attn_output.weight")]
    [InlineData("layers.2.attention.v.weight", "blk.4.cca_val_proj1.weight")]
    [InlineData("layers.2.mlp.router.fc1.weight", "blk.5.ffn_gate.weight")]
    [InlineData("layers.2.mlp.router.fc2.weight", "blk.5.zaya_router_mlp2.weight")]
    [InlineData("layers.2.mlp.router.out.weight", "blk.5.zaya_router_mlp4.weight")]
    [InlineData("layers.39.mlp.experts.down.weight", "blk.79.ffn_down_exps.weight")]
    [InlineData("lm_head.weight", "output.weight")]
    [InlineData("layers.2.residual.mixer_in_scale", "layers.2.residual.mixer_in_scale")]
    public void Canonical_weights_take_the_fork_block_names(string canonical, string gguf)
    {
        Assert.Equal(gguf, ImportanceMatrixFile.ToGgufName(canonical, "zaya"));
        // Mainline ZAYA1 keeps one block per layer.
        Assert.DoesNotContain("blk.5.", ImportanceMatrixFile.ToGgufName("layers.2.mlp.router.fc1.weight", "zaya1"));
    }

    [Fact]
    public void Value_projection_entry_is_written_under_both_halves()
    {
        var statistics = new Sharplight.Runtime.MatMulInputStatistics();
        var v = statistics.Track("layers.1.attention.v.weight", 1, 2)!;
        v.SumSquares[0] = 4f;
        v.SumSquares[1] = 8f;
        v.Counts[0] = 2;
        var router = statistics.Track("layers.1.mlp.router.fc1.weight", 1, 2)!;
        router.SumSquares[0] = 3f;
        router.Counts[0] = 1;
        var path = Path.Combine(Path.GetTempPath(), $"imatrix-zaya-{Guid.NewGuid():N}.gguf");
        try
        {
            Assert.Equal(3, ImportanceMatrixFile.Save(path, statistics.Entries.Values, ["calib.txt"], 1, 512, "zaya"));
            var values = ImportanceMatrixFile.Load(path);
            Assert.Equal(["blk.2.cca_val_proj1.weight", "blk.2.cca_val_proj2.weight", "blk.3.ffn_gate.weight"], values.Keys.Order(StringComparer.Ordinal));
            Assert.Equal([2f, 4f], values["blk.2.cca_val_proj1.weight"]);
            Assert.Equal([2f, 4f], values["blk.2.cca_val_proj2.weight"]);
            var canonicalMapping = ImportanceMatrixFile.ToCanonical(values, ["layers.1.attention.v.weight", "layers.1.mlp.router.fc1.weight"], "zaya", null);
            var canonical = canonicalMapping.Canonical;
            var unmapped = canonicalMapping.Unmapped;
            Assert.Empty(unmapped);
            Assert.Equal(["layers.1.attention.v.weight", "layers.1.mlp.router.fc1.weight"], canonical.Keys.Order(StringComparer.Ordinal));
            Assert.Equal([2f, 4f], canonical["layers.1.attention.v.weight"]);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
