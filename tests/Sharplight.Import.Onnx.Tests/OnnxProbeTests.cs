using Xunit;

namespace Sharplight.Import.Onnx.Tests;

/// <summary><see cref="OnnxProbe.TryProbe"/>, the <c>CanOpen</c> of importers that claim particular ONNX exports (#1533).</summary>
public sealed class OnnxProbeTests
{
    [Fact]
    public void RefusesMissingWrongOversizedAndMalformedFiles()
    {
        var dir = Directory.CreateTempSubdirectory("onnx-probe-");
        try
        {
            string garbage = Path.Combine(dir.FullName, "garbage.onnx");
            File.WriteAllBytes(garbage, [0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x02]);
            string other = Path.Combine(dir.FullName, "model.bin");
            File.WriteAllBytes(other, [1, 2, 3]);
            bool called = false;

            Assert.False(OnnxProbe.TryProbe(Path.Combine(dir.FullName, "missing.onnx"), 1 << 20, _ => called = true));
            Assert.False(OnnxProbe.TryProbe(other, 1 << 20, _ => called = true));
            Assert.False(OnnxProbe.TryProbe(garbage, 2, _ => called = true));
            Assert.False(called);
            Assert.False(OnnxProbe.TryProbe(garbage, 1 << 20, _ => true));
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }
}
