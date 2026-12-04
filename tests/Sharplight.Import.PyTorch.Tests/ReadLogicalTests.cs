using System.Runtime.InteropServices;
using Xunit;

namespace Sharplight.Import.PyTorch.Tests;

/// <summary><see cref="TorchCheckpointFile.ReadLogical"/>: a tensor saved as a transposed view comes back in row-major logical order (#1533).</summary>
public sealed class ReadLogicalTests : IDisposable
{
    private readonly string _dir = CheckpointFiles.NewDirectory();

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void TransposedViewIsReorderedAndContiguousIsCopied()
    {
        // t = storage [2, 3] (1..6) transposed to [3, 2]: t[i][j] = storage[j][i]; l = int64 storage [2, 2] transposed.
        var pickle = new PickleBuilder().Proto(2).EmptyOrderedDict()
            .Tensor("t", "FloatStorage", "0", 6, 0, [3, 2], [1, 3])
            .Tensor("c", "FloatStorage", "0", 6, 0, [2, 3], [3, 1])
            .Tensor("l", "LongStorage", "1", 4, 0, [2, 2], [1, 2])
            .Stop().ToArray();
        var longs = MemoryMarshal.AsBytes(new long[] { 10, 20, 30, 40 }.AsSpan()).ToArray();
        string path = CheckpointFiles.WriteZip(_dir, pickle, ("0", CheckpointFiles.Floats(1, 2, 3, 4, 5, 6)), ("1", longs));
        using var file = TorchCheckpointFile.Open(path, TorchCheckpointOptions.With(null, allowPermuted: true));

        Assert.NotNull(file.Tensors["t"].Permutation);
        Assert.Equal([1f, 4f, 2f, 5f, 3f, 6f], MemoryMarshal.Cast<byte, float>(file.ReadLogical(file.Tensors["t"])).ToArray());
        Assert.Equal([1f, 2f, 3f, 4f, 5f, 6f], MemoryMarshal.Cast<byte, float>(file.ReadLogical(file.Tensors["c"])).ToArray());
        Assert.Equal([10L, 30L, 20L, 40L], MemoryMarshal.Cast<byte, long>(file.ReadLogical(file.Tensors["l"])).ToArray());
    }
}
