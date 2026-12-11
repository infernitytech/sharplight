using Sharplight.Audio;
using Xunit;

namespace Sharplight.Core.Tests.Audio;

/// <summary><see cref="StreamingAudioResampler"/> (#2873): pieces of any size, then <see cref="StreamingAudioResampler.Flush"/>, give the whole-buffer resampler's samples bit for bit.</summary>
public sealed class StreamingAudioResamplerTests
{
    [Theory]
    [InlineData(48000, 16000)]
    [InlineData(44100, 16000)]
    [InlineData(24000, 16000)]
    [InlineData(8000, 16000)]
    [InlineData(22050, 16000)]
    public void Pieces_of_any_size_give_the_whole_buffer_samples(int from, int to)
    {
        var random = new Random(from + to);
        var input = new float[(from * 3 / 2) + 17];
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = (MathF.Sin(i * 0.05f) * 0.5f) + ((float)random.NextDouble() - 0.5f) * 0.2f;
        }

        var expected = AudioResampler.Resample(input, 1, from, to);
        var resampler = new StreamingAudioResampler(from, to);
        for (int round = 0; round < 2; round++)
        {
            var output = new List<float>();
            int[] sizes = [1, 2, 7, 100, 511, 512, 513, 3000, 0, 33];
            for (int offset = 0, k = 0; offset < input.Length; k++)
            {
                int size = Math.Min(sizes[k % sizes.Length], input.Length - offset);
                Assert.True(resampler.OutputFor(size) <= resampler.MaxOutput(size));
                var piece = new float[resampler.MaxOutput(size)];
                int predicted = resampler.OutputFor(size);
                int written = resampler.Push(input.AsSpan(offset, size), piece);
                Assert.Equal(predicted, written);
                output.AddRange(piece.AsSpan(0, written));
                offset += size;
            }

            var tail = new float[resampler.FlushLength];
            output.AddRange(tail.AsSpan(0, resampler.Flush(tail)));
            // Flush starts over, so the second round is the same audio again.
            Assert.Equal(expected, output.ToArray());
        }
    }
}
