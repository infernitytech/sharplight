using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// SpQR checkpoints (3-bit 16 x 16 tiles, second-order statistics, sparse f16 outliers, input permutation): the dense F16 weights the
/// importer produces must equal spqr_quant 0.2.0's own <c>QuantizedLinear.dequantize()</c> with the permutation applied
/// (tools/spqr-reference-dense.py) bit for bit. Real: elvircrn/Llama-2-7b-SPQR-3Bit-16x16-red_pajama-hf, layers 0 and 31 (CSR
/// outliers). Synthetic (tools/mk-tiny-spqr.py, packed by the library): CSR and PTCSR outliers, with and without permutation. Skips
/// when the checkpoints are absent.
/// </summary>
public sealed class SpqrImportTests
{
    private static readonly string Quant = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/quant");

    [Theory]
    [InlineData("spqr/Llama-2-7b-SPQR-3Bit-16x16-red_pajama-hf", 14)]
    [InlineData("spqr-synth/csr-perm", 3)]
    [InlineData("spqr-synth/ptcsr-perm", 3)]
    [InlineData("spqr-synth/csr-noperm", 3)]
    public void DequantizedWeightsEqualTheReference(string name, int count)
    {
        string dir = Path.Combine(Quant, name);
        string reference = Path.Combine(dir, "sharplight-reference", "dense.safetensors");
        if (!File.Exists(reference))
        {
            Assert.Skip("checkpoint not present");
        }

        using var config = HfConfig.Load(dir);
        using var checkpoint = SafetensorsCheckpoint.Open(dir);
        using var expected = SafetensorsFile.Open(reference);
        var resolved = HfSpqrWeights.Resolve(config, checkpoint.Tensors);
        Assert.Equal(count, expected.Tensors.Count);
        foreach (var (weightName, want) in expected.Tensors)
        {
            var got = resolved[weightName].ToWeightInfo();
            var wantInfo = want.ToWeightInfo();
            Assert.Equal(wantInfo.Shape.ToString(), got.Shape.ToString());
            Assert.Equal(wantInfo.Type, got.Type);
            var a = new byte[wantInfo.Source.ByteLength];
            var b = new byte[got.Source.ByteLength];
            wantInfo.Source.Read(0, a);
            got.Source.Read(0, b);
            int first = a.AsSpan().CommonPrefixLength(b);
            Assert.True(first == a.Length, $"{weightName}: first difference at byte {first}");
        }

        Assert.DoesNotContain(resolved.Keys, key => key.EndsWith(".dense_weights", StringComparison.Ordinal) || key.EndsWith(".col_vals", StringComparison.Ordinal));
    }

    [Fact]
    public void QuantizationSupport_ReadsOnlyThreeBitSixteenTiles()
    {
        Assert.Equal(SupportLevel.Supported,
            HfSupport.GetQuantizationSupport("""{"model_type": "llama", "quantization_config": {"quant_method": "spqr", "bits": 3, "beta1": 16, "beta2": 16}}""").Level);
        Assert.Equal(SupportLevel.Unsupported,
            HfSupport.GetQuantizationSupport("""{"model_type": "llama", "quantization_config": {"quant_method": "spqr", "bits": 4, "beta1": 16, "beta2": 16}}""").Level);
    }
}
