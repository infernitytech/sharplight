using System.Runtime.InteropServices;
using Sharplight.Import.Safetensors;
using Sharplight.Tensors;
using Xunit;
using TorchFiles = Sharplight.Import.PyTorch.Tests.CheckpointFiles;
using PickleBuilder = Sharplight.Import.PyTorch.Tests.PickleBuilder;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// The safetensors view of a PyTorch checkpoint (<see cref="SafetensorsFile.OpenTorch"/>, the Hugging Face importer's <c>pytorch_model.bin</c>
/// path) accepts tensors saved as a transposed view (Nucleotide Transformer v2-250M's attention weights, #1855): the entry has the logical shape
/// and its weight reads in logical row-major order.
/// </summary>
public sealed class PermutedTorchTensorTests : IDisposable
{
    private readonly string _dir = TorchFiles.NewDirectory();

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string WriteCheckpoint()
    {
        // t = storage [2, 3] (1..6) seen as its transpose [3, 2] (strides [1, 3]): t[i][j] = storage[j][i]. c is contiguous [2, 3].
        // r = storage [2, 3, 2] (1..12) permuted (2, 0, 1) to [2, 2, 3] (strides [1, 6, 2]): r[a][b][c] = storage[b][c][a].
        var pickle = new PickleBuilder().Proto(2).EmptyOrderedDict()
            .Tensor("t", "FloatStorage", "0", 6, 0, [3, 2], [1, 3])
            .Tensor("c", "FloatStorage", "0", 6, 0, [2, 3], [3, 1])
            .Tensor("r", "FloatStorage", "1", 12, 0, [2, 2, 3], [1, 6, 2])
            .Stop().ToArray();
        return TorchFiles.WriteZip(_dir, pickle, ("0", TorchFiles.Floats(1, 2, 3, 4, 5, 6)),
            ("1", TorchFiles.Floats(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)));
    }

    private static float[] Read(SafetensorsTensor tensor)
    {
        var weight = tensor.ToWeightInfo();
        var bytes = new byte[weight.Source.ByteLength];
        weight.Source.Read(0, bytes);
        return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
    }

    [Fact]
    public void PermutedTensorsReadInLogicalOrder()
    {
        using var file = SafetensorsFile.OpenTorch(WriteCheckpoint());

        var t = file.Tensors["t"];
        Assert.Equal([3L, 2L], t.Shape);
        Assert.Equal(new Shape(3, 2), t.ToWeightInfo().Shape);
        Assert.Equal(DataType.F32, t.ToWeightInfo().Type);
        Assert.Equal([1f, 4f, 2f, 5f, 3f, 6f], Read(t));

        var c = file.Tensors["c"];
        Assert.Null(c.Converted);
        Assert.Equal([1f, 2f, 3f, 4f, 5f, 6f], Read(c));

        var r = file.Tensors["r"];
        Assert.Equal([2L, 2L, 3L], r.Shape);
        var expected = new float[12];
        for (int a = 0; a < 2; a++)
        {
            for (int b = 0; b < 2; b++)
            {
                for (int k = 0; k < 3; k++)
                {
                    expected[(a * 2 + b) * 3 + k] = 1 + (b * 3 + k) * 2 + a;
                }
            }
        }

        Assert.Equal(expected, Read(r));
    }

    [Fact]
    public void ModelDirectoryWithPermutedBinImports()
    {
        string model = Path.Combine(_dir, "model");
        Directory.CreateDirectory(model);
        File.Move(WriteCheckpoint(), Path.Combine(model, "pytorch_model.bin"));
        using var checkpoint = SafetensorsCheckpoint.Open(model);
        Assert.Equal([1f, 4f, 2f, 5f, 3f, 6f], Read(checkpoint.Tensors["t"]));
    }
}
