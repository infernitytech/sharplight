using Sharplight.Storage;
using Xunit;

namespace Sharplight.Core.Tests.Storage;

/// <summary>The importers' shared mmap wrapper and its weight source (#1532).</summary>
public sealed class MappedFileTests
{
    [Fact]
    public void MapsTheFileAndExposesRanges()
    {
        string path = Path.Combine(Path.GetTempPath(), $"mapped-{Guid.NewGuid():N}.bin");
        File.WriteAllBytes(path, [1, 2, 3, 4, 5, 6, 7, 8]);
        try
        {
            var file = new MappedFile(path);
            Assert.Equal(8, file.Length);
            Assert.Equal(new byte[] { 3, 4, 5 }, file.AsSpan(2, 3).ToArray());
            Assert.Equal(new byte[] { 7, 8 }, file.AsSpan(6).ToArray());

            var plain = new MappedWeightSource(file, 2, 4);
            var bytes = new byte[2];
            plain.Read(1, bytes);
            Assert.Equal(new byte[] { 4, 5 }, bytes);
            Assert.NotEqual(0, plain.TryGetPointer());
            Assert.False(plain.TryGetMapping(out _, out _));
            Assert.False(plain.TryGetFileRange(out _, out _));
            Assert.Throws<ArgumentOutOfRangeException>(() => plain.Read(3, new byte[2]));

            var exposed = new MappedWeightSource(file, 2, 4, exposeFile: true);
            Assert.True(exposed.TryGetMapping(out nint mappingBase, out long mappingLength));
            Assert.Equal(8, mappingLength);
            Assert.Equal(mappingBase + 2, exposed.TryGetPointer());
            Assert.True(exposed.TryGetFileRange(out string rangePath, out long offset));
            Assert.Equal((path, 2L), (rangePath, offset));

            file.Dispose();
            file.Dispose();
            Assert.True(file.IsDisposed);
            Assert.Throws<ObjectDisposedException>(() => plain.Read(0, bytes));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void RejectsAnEmptyFile()
    {
        string path = Path.Combine(Path.GetTempPath(), $"mapped-{Guid.NewGuid():N}.bin");
        File.WriteAllBytes(path, []);
        try
        {
            Assert.Throws<InvalidDataException>(() => new MappedFile(path));
        }
        finally
        {
            File.Delete(path);
        }
    }
}
