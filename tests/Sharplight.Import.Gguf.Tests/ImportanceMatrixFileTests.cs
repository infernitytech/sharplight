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
            var canonical = ImportanceMatrixFile.ToCanonical(values, out var unmapped);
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
            var canonical = ImportanceMatrixFile.ToCanonical(values, out _);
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
        var canonical = ImportanceMatrixFile.ToCanonical(values, out var unmapped);
        Assert.True(canonical.ContainsKey("layers.1.mlp.up.weight"));
        Assert.Equal(["blk.1.some_new_tensor.weight"], unmapped);
    }
}
