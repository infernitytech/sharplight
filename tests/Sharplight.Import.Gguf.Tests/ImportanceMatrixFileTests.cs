using System.Text;
using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary>
/// <see cref="ImportanceMatrixFile"/> on hand-written files of both llama.cpp formats: the values must be llama-quantize's (sums over
/// calls or per-slice counts, rounded counts, weight 1 for slices without calls), and llama.cpp names must map to canonical ones.
/// </summary>
public class ImportanceMatrixFileTests
{
    private static void WriteString(BinaryWriter w, string s, bool gguf)
    {
        var bytes = Encoding.UTF8.GetBytes(s);
        if (gguf)
        {
            w.Write((ulong)bytes.Length);
        }
        else
        {
            w.Write(bytes.Length);
        }

        w.Write(bytes);
    }

    [Fact]
    public void ReadsLegacyDatFilesAsSumsOverCalls()
    {
        var path = Path.Combine(Path.GetTempPath(), $"imatrix-{Guid.NewGuid():N}.dat");
        try
        {
            using (var w = new BinaryWriter(File.Create(path)))
            {
                w.Write(2);
                WriteString(w, "blk.0.attn_v.weight", false);
                w.Write(4);         // calls
                w.Write(2);         // values
                w.Write(8f);
                w.Write(2f);
                WriteString(w, "output.weight", false);
                w.Write(0);
                w.Write(1);
                w.Write(3f);
                w.Write(10);        // optional trailer: chunk count and dataset name
                WriteString(w, "calib.txt", false);
            }

            var values = ImportanceMatrixFile.Load(path);
            Assert.Equal([2f, 0.5f], values["blk.0.attn_v.weight"]);
            Assert.Equal([3f], values["output.weight"]);
            var canonicalMapping = ImportanceMatrixFile.ToCanonical(values);
            var canonical = canonicalMapping.Canonical;
            var unmapped = canonicalMapping.Unmapped;
            Assert.Empty(unmapped);
            Assert.Equal([2f, 0.5f], canonical["layers.0.attention.v.weight"]);
            Assert.Equal([3f], canonical["lm_head.weight"]);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void ReadsGgufFilesPerSliceCounts()
    {
        var path = Path.Combine(Path.GetTempPath(), $"imatrix-{Guid.NewGuid():N}.gguf");
        try
        {
            // Two experts of 2 columns: in_sum2 [2, 2], counts [2] (2.4 rounds to 2, the second expert was never called).
            float[] sums = [4f, 6f, 5f, 7f];
            float[] counts = [2.4f, 0f];
            using (var w = new BinaryWriter(File.Create(path)))
            {
                w.Write("GGUF"u8);
                w.Write(3u);
                w.Write(2ul);       // tensors
                w.Write(0ul);       // metadata
                WriteString(w, "blk.3.ffn_down_exps.weight.in_sum2", true);
                w.Write(2u);
                w.Write(2ul);
                w.Write(2ul);
                w.Write(0u);        // F32
                w.Write(0ul);
                WriteString(w, "blk.3.ffn_down_exps.weight.counts", true);
                w.Write(1u);
                w.Write(2ul);
                w.Write(0u);
                w.Write(32ul);
                while (w.BaseStream.Position % 32 != 0)
                {
                    w.Write((byte)0);
                }

                foreach (float v in sums)
                {
                    w.Write(v);
                }

                while (w.BaseStream.Position % 32 != 0)
                {
                    w.Write((byte)0);
                }

                foreach (float v in counts)
                {
                    w.Write(v);
                }
            }

            var values = ImportanceMatrixFile.Load(path);
            Assert.Equal([2f, 3f, 1f, 1f], values["blk.3.ffn_down_exps.weight"]);
            var canonicalMapping = ImportanceMatrixFile.ToCanonical(values);
            var canonical = canonicalMapping.Canonical;
            Assert.True(canonical.ContainsKey("layers.3.mlp.experts.down.weight"));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void KeepsCanonicalNamesAndReportsUnknownBlockTensors()
    {
        var values = new Dictionary<string, float[]>
        {
            ["layers.1.mlp.up.weight"] = [1f],
            ["blk.1.some_new_tensor.weight"] = [1f],
        };
        var canonicalMapping = ImportanceMatrixFile.ToCanonical(values);
        var canonical = canonicalMapping.Canonical;
        var unmapped = canonicalMapping.Unmapped;
        Assert.True(canonical.ContainsKey("layers.1.mlp.up.weight"));
        Assert.Equal(["blk.1.some_new_tensor.weight"], unmapped);
    }

    [Fact]
    public void SavesCollectedStatisticsInLlamaImatrixLayout()
    {
        var statistics = new Sharplight.Runtime.MatMulInputStatistics();
        var dense = statistics.Track("layers.3.mlp.down.weight", 1, 2)!;
        dense.SumSquares[0] = 6f;
        dense.SumSquares[1] = 9f;
        dense.Sums[0] = 1f;
        dense.Counts[0] = 3;
        var experts = statistics.Track("layers.1.mlp.experts.up.weight", 2, 2)!;
        experts.SumSquares[2] = 8f;
        experts.SumSquares[3] = 4f;
        experts.Counts[1] = 4;
        statistics.Track("layers.0.attention.q.weight", 1, 2);   // never ran: left out
        var path = Path.Combine(Path.GetTempPath(), $"imatrix-{Guid.NewGuid():N}.gguf");
        try
        {
            Assert.Equal(2, ImportanceMatrixFile.Save(path, statistics.Entries.Values, ["calib.txt"], 5, 512));
            using (var file = GgufFile.Open(path))
            {
                var names = file.Tensors.Select(t => t.Name).Order(StringComparer.Ordinal).ToArray();
                Assert.Equal(["blk.1.ffn_up_exps.weight.counts", "blk.1.ffn_up_exps.weight.in_sum", "blk.1.ffn_up_exps.weight.in_sum2",
                    "blk.3.ffn_down.weight.counts", "blk.3.ffn_down.weight.in_sum", "blk.3.ffn_down.weight.in_sum2"], names);
            }

            var values = ImportanceMatrixFile.Load(path);
            Assert.Equal([2f, 3f], values["blk.3.ffn_down.weight"]);
            Assert.Equal([1f, 1f, 2f, 1f], values["blk.1.ffn_up_exps.weight"]);   // expert 0 without rows gets weight 1
            Assert.Equal(dense.Importance(), values["blk.3.ffn_down.weight"]);
            Assert.Equal(experts.Importance(), values["blk.1.ffn_up_exps.weight"]);
            var canonicalMapping = ImportanceMatrixFile.ToCanonical(values);
            var canonical = canonicalMapping.Canonical;
            var unmapped = canonicalMapping.Unmapped;
            Assert.Empty(unmapped);
            Assert.Contains("layers.3.mlp.down.weight", canonical.Keys);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData("layers.12.attention.o.weight", "blk.12.attn_output.weight")]
    [InlineData("layers.0.mlp.experts.gate.weight", "blk.0.ffn_gate_exps.weight")]
    [InlineData("lm_head.weight", "output.weight")]
    [InlineData("token_embedding.weight", "token_embd.weight")]
    [InlineData("layers.2.not_a_llama_tensor.weight", "layers.2.not_a_llama_tensor.weight")]
    public void GgufNamesInvertCanonicalNames(string canonical, string gguf)
    {
        Assert.Equal(gguf, ImportanceMatrixFile.ToGgufName(canonical));
        if (gguf != canonical)
        {
            var backMapping = ImportanceMatrixFile.ToCanonical(new Dictionary<string, float[]> { [gguf] = [1f] });
            var back = backMapping.Canonical;
            Assert.Equal(canonical, Assert.Single(back.Keys));
        }
    }
}
