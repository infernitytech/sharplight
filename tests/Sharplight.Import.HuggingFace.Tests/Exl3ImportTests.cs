using System.Runtime.InteropServices;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// ExLlamaV3 checkpoints (turboderp Llama-3.2-1B-Instruct EXL3 at 4.0 and 2.0 bits per weight with a 6-bit lm_head, 3INST codebook;
/// cuts of MiniCPM5-1B 2.50 bpw (MCG codebook, 3 / 6 bits) and LFM2.5-8B-A1B 2.10 bpw mul1 (MUL1 codebook, 2 / 3 / 4 bits, experts)
/// made with tools/truncate-hf-remote.py): the rotated weights the decoder reconstructs must equal exllamav3's own <c>reconstruct</c>
/// kernel bit for bit (tools/exl3-reference-dense.py). The dense F16 weights must agree with its <c>get_weight_tensor</c> in all but
/// a few values (under 2 %; about 0.7 % on these files), each within four ulps or 1/128 of its row's RMS: the Hadamard sums are exact
/// here and float32 matrix products there, so about 0.1 % of the first rotation's F16 values round the other way, and the second
/// rotation spreads each such ulp over 128 outputs (measured at most 0.4 % of the row RMS). Layers 0 and 15 and the lm_head of the Llama checkpoints, every module
/// of the cuts. Skips when the checkpoints are absent.
/// </summary>
public sealed class Exl3ImportTests(ITestOutputHelper output)
{
    private static readonly string Quant = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/quant/exl3");

    [Theory]
    [InlineData("Llama-3.2-1B-Instruct-exl3-4.0bpw", 29)]
    [InlineData("Llama-3.2-1B-Instruct-exl3-2.0bpw", 29)]
    [InlineData("MiniCPM5-1B-exl3-2.50bpw-cut", 29)]
    [InlineData("LFM2.5-8B-A1B-exl3-2.10bpw_mul1-cut", 40)]
    public void ReconstructedWeightsEqualTheReference(string name, int count)
    {
        string dir = Path.Combine(Quant, name);
        string reference = Path.Combine(dir, "sharplight-reference", "dense.safetensors");
        if (!File.Exists(reference))
        {
            Assert.Skip("checkpoint not present");
        }

        using var checkpoint = SafetensorsCheckpoint.Open(dir);
        using var expected = SafetensorsFile.Open(reference);
        var resolved = HfExl3Weights.Resolve(checkpoint.Tensors);
        Assert.Equal(count, expected.Tensors.Count);
        long values = 0;
        long differences = 0;
        foreach (var (tensorName, want) in expected.Tensors)
        {
            var wantInfo = want.ToWeightInfo();
            var a = new byte[wantInfo.Source.ByteLength];
            wantInfo.Source.Read(0, a);
            if (tensorName.EndsWith(".rotated", StringComparison.Ordinal))
            {
                var decoder = HfExl3Weights.CreateDecoder(tensorName[..^".rotated".Length], checkpoint.Tensors);
                Assert.Equal([decoder.Height, decoder.Width], want.Shape);
                var block = new Half[decoder.Height * HfExl3Decoder.HadamardSize];
                var got = new Half[decoder.Height * (long)decoder.Width];
                for (int b = 0; b < decoder.Width / HfExl3Decoder.HadamardSize; b++)
                {
                    decoder.ReconstructRotated(b, block);
                    for (int k = 0; k < decoder.Height; k++)
                    {
                        block.AsSpan(k * HfExl3Decoder.HadamardSize, HfExl3Decoder.HadamardSize)
                            .CopyTo(got.AsSpan(k * decoder.Width + b * HfExl3Decoder.HadamardSize));
                    }
                }

                int first = a.AsSpan().CommonPrefixLength(MemoryMarshal.AsBytes(got.AsSpan()));
                Assert.True(first == a.Length, $"{tensorName}: first difference at byte {first}");
                continue;
            }

            var gotInfo = resolved[tensorName].ToWeightInfo();
            Assert.Equal(wantInfo.Shape.ToString(), gotInfo.Shape.ToString());
            Assert.Equal(wantInfo.Type, gotInfo.Type);
            var b2 = new byte[gotInfo.Source.ByteLength];
            gotInfo.Source.Read(0, b2);
            var x = MemoryMarshal.Cast<byte, Half>(a);
            var y = MemoryMarshal.Cast<byte, Half>(b2);
            int length = (int)want.Shape[1];
            for (int row = 0; row < x.Length / length; row++)
            {
                double sum = 0;
                for (int i = row * length; i < (row + 1) * length; i++)
                {
                    sum += (double)x[i] * (double)x[i];
                }

                double bound = Math.Sqrt(sum / length) / 128;
                for (int i = row * length; i < (row + 1) * length; i++)
                {
                    if (x[i] != y[i])
                    {
                        differences++;
                        double delta = Math.Abs((double)x[i] - (double)y[i]);
                        Assert.True(delta <= bound || delta <= 4 * Ulp(x[i]), $"{tensorName}: element {i} is {y[i]}, exllamav3 {x[i]}");
                    }
                }
            }

            values += x.Length;
        }

        output.WriteLine($"{name}: {differences} of {values} dense values differ from exllamav3");
        Assert.True(differences < values / 50, $"{differences} of {values} dense values differ");
        Assert.DoesNotContain(resolved.Keys, key => key.EndsWith(".trellis", StringComparison.Ordinal) || key.EndsWith(".svh", StringComparison.Ordinal));
    }

    private static double Ulp(Half value) => (double)BitConverter.UInt16BitsToHalf((ushort)(BitConverter.HalfToUInt16Bits(Half.Abs(value)) + 1)) - (double)Half.Abs(value);
}
