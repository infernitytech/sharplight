using System.Runtime.InteropServices;
using Sharplight.Import.Safetensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// ExLlamaV3 checkpoints (turboderp Llama-3.2-1B-Instruct EXL3 at 4.0 and 2.0 bits per weight with a 6-bit lm_head, 3INST codebook;
/// cuts of MiniCPM5-1B 2.50 bpw (MCG codebook, 3 / 6 bits) and LFM2.5-8B-A1B 2.10 bpw mul1 (MUL1 codebook, 2 / 3 / 4 bits, experts)
/// made with tools/truncate-hf-remote.py): the rotated weights the decoder reconstructs must equal exllamav3's own <c>reconstruct</c>
/// kernel, and the dense F16 weights its <c>get_weight_tensor</c>, bit for bit (tools/exl3-reference-dense.py).
/// Layers 0 and 15 and the lm_head of the Llama checkpoints, every module of the cuts. Skips when the checkpoints are absent.
/// </summary>
public sealed class Exl3ImportTests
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
        using var config = HfConfig.Load(dir);
        var resolved = HfExl3Weights.Resolve(config, checkpoint.Tensors);
        Assert.Equal(count, expected.Tensors.Count);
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
            int difference = a.AsSpan().CommonPrefixLength(b2);
            Assert.True(difference == a.Length, $"{tensorName}: first difference at byte {difference}");
        }

        Assert.DoesNotContain(resolved.Keys, key => key.EndsWith(".trellis", StringComparison.Ordinal) || key.EndsWith(".svh", StringComparison.Ordinal));
    }
}
