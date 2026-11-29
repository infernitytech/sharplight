using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary>
/// <see cref="GgufImportanceMatrix"/>: both llama.cpp imatrix formats normalize as llama-quantize's load_imatrix does, and the llama.cpp
/// tensor names map onto canonical weight names (real files are checked end to end against llama-quantize --imatrix, #245).
/// </summary>
public sealed class GgufImportanceMatrixTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "sharplight-imatrix-" + Guid.NewGuid().ToString("N"));

    public GgufImportanceMatrixTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void ReadsTheLegacyFormat()
    {
        var path = Path.Combine(_dir, "imatrix.dat");
        using (var w = new BinaryWriter(File.Create(path), Encoding.UTF8))
        {
            w.Write(2);
            WriteEntry(w, "blk.0.attn_v.weight", 4, [4f, 8f, 2f, 0f]);
            WriteEntry(w, "blk.0.ffn_down.weight", 0, [3f, 5f]);
            w.Write(10);   // chunk count and dataset, optional
            var dataset = Encoding.UTF8.GetBytes("calib.txt");
            w.Write(dataset.Length);
            w.Write(dataset);
        }

        var m = GgufImportanceMatrix.Load(path);
        Assert.Equal([1f, 2f, 0.5f, 0f], m["blk.0.attn_v.weight"]);
        Assert.Equal([3f, 5f], m["blk.0.ffn_down.weight"]);   // never called: the sums as they are
    }

    [Fact]
    public void ReadsTheGgufFormatPerExpert()
    {
        var path = Path.Combine(_dir, "imatrix.gguf");
        float[] sums = [2f, 4f, 6f, 9f, 9f, 9f];
        float[] counts = [2f, 0f];
        new GgufWriter()
            .AddMetadata("general.type", "imatrix")
            .AddTensorNe("blk.1.ffn_down_exps.weight.in_sum2", DataType.F32, Bytes(sums), 3, 2)
            .AddTensorNe("blk.1.ffn_down_exps.weight.counts", DataType.F32, Bytes(counts), 1, 2)
            .Write(path);

        var m = GgufImportanceMatrix.Load(path);
        // Expert 1 was never routed to: llama-quantize gives it ones.
        Assert.Equal([1f, 2f, 3f, 1f, 1f, 1f], m["blk.1.ffn_down_exps.weight"]);
    }

    [Fact]
    public void MapsLlamaCppNamesOntoCanonicalWeights()
    {
        var matrix = new Dictionary<string, float[]>
        {
            ["blk.3.attn_v.weight"] = [1f],
            ["blk.3.ffn_down_exps.weight"] = [2f],
            ["blk.2.attn_qkv.weight"] = [3f],
            ["blk.2.ffn_up.weight"] = [4f],
            ["output.weight"] = [5f],
            ["layers.4.attention.o.weight"] = [6f],
            ["blk.9.unknown.weight"] = [7f],
        };
        string[] weights =
        [
            "layers.3.attention.v.weight", "layers.3.mlp.experts.down.weight", "layers.2.attention.q.weight", "layers.2.attention.k.weight",
            "layers.2.attention.v.weight", "layers.2.mlp.gate.weight", "layers.2.mlp.up.weight", "lm_head.weight", "layers.4.attention.o.weight",
        ];

        var (byWeight, unmatched) = GgufImportanceMatrix.ForWeights(matrix, weights);

        Assert.Equal(1f, byWeight["layers.3.attention.v.weight"][0]);
        Assert.Equal(2f, byWeight["layers.3.mlp.experts.down.weight"][0]);
        Assert.Equal(3f, byWeight["layers.2.attention.q.weight"][0]);   // Phi-3's fused projections, split at import
        Assert.Equal(3f, byWeight["layers.2.attention.v.weight"][0]);
        Assert.Equal(4f, byWeight["layers.2.mlp.gate.weight"][0]);
        Assert.Equal(4f, byWeight["layers.2.mlp.up.weight"][0]);
        Assert.Equal(5f, byWeight["lm_head.weight"][0]);
        Assert.Equal(6f, byWeight["layers.4.attention.o.weight"][0]);
        Assert.Equal(["blk.9.unknown.weight"], unmatched);
    }

    [Fact]
    public void RejectsOtherFiles()
    {
        var path = Path.Combine(_dir, "junk.bin");
        File.WriteAllBytes(path, [1, 2, 3]);
        Assert.Throws<InvalidDataException>(() => GgufImportanceMatrix.Load(path));
    }

    private static void WriteEntry(BinaryWriter w, string name, int calls, float[] sums)
    {
        var bytes = Encoding.UTF8.GetBytes(name);
        w.Write(bytes.Length);
        w.Write(bytes);
        w.Write(calls);
        w.Write(sums.Length);
        foreach (var s in sums)
        {
            w.Write(s);
        }
    }

    private static byte[] Bytes(float[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
}
