using Sharplight.Audio;

namespace Sharplight.AudioModels.Tests;

/// <summary>
/// The Higgs Audio v2 tokenizer (the <c>audio_tokenizer</c> folder of OmniVoice) against transformers' <c>HiggsAudioV2TokenizerModel</c> (reference from
/// <c>tools/audio-reference/reference_higgs_audio_tokenizer.py</c>): token-exact codes of the 8 codebooks (the encoder: resampling, HuBERT, the semantic and acoustic encoders and
/// the quantizer) and decoded audio to a relative RMS of 1e-4, on 10 s of jfk.wav. A code may instead be the reference's runner-up entry when the two
/// squared distances lie within <see cref="NearTie"/> of each other (relative): jfk frame 11 of codebook 4 is such a tie (410 vs 520 at 1.8e-6, #1559),
/// which float32 rounding in the encoder decides either way; the later codebooks of that frame then quantize a different residual and are not compared.
/// </summary>
public class HiggsAudioCodecTests
{
    private const string Model = "higgs-audio-v2-tokenizer";

    /// <summary>The largest relative squared-distance gap (runner-up − best) / best at which a code may be the runner-up; the next-closest tie on jfk is 6.4e-5.</summary>
    private const float NearTie = 1e-5f;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Codes_and_audio_match_the_reference(bool gpu)
    {
        AudioModels.Require(AudioModels.Model(Model), AudioModels.Reference("higgs_codes.i32"), AudioModels.Reference("higgs_codes_alt.i32"),
            AudioModels.Reference("higgs_codes_gap.f32"), AudioModels.Reference("mimi_in.f32"));
        using var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(Model));
        using var codec = AudioModels.Client<IAudioCodec>(model);
        Assert.Equal(24000, codec.SampleRate);
        Assert.Equal(960, codec.SamplesPerFrame);
        Assert.Equal(8, codec.CodebookCount);
        var input = new AudioBuffer(AudioModels.Floats("mimi_in.f32"), 24000);

        using var codes = await codec.EncodeAsync(input, cancellationToken: TestContext.Current.CancellationToken);
        var expected = AudioModels.Ints("higgs_codes.i32");
        var runnerUp = AudioModels.Ints("higgs_codes_alt.i32");
        var gap = AudioModels.Floats("higgs_codes_gap.f32");
        Assert.Equal(expected.Length, codes.Values.Length);
        int frames = codes.Frames;
        Assert.Equal(expected.Length, codes.Codebooks * frames);
        var actual = codes.Values.Span;
        int wrong = 0;
        int ties = 0;
        var details = new List<string>();
        for (int t = 0; t < frames; t++)
        {
            for (int q = 0; q < codes.Codebooks; q++)
            {
                int i = q * frames + t;
                if (actual[i] == expected[i])
                {
                    continue;
                }

                details.Add($"codebook {q} frame {t}: {actual[i]} vs {expected[i]} (runner-up {runnerUp[i]}, gap {gap[i]:E2})");
                if (actual[i] == runnerUp[i] && gap[i] < NearTie)
                {
                    ties++;
                    break; // the later codebooks of this frame quantize a different residual
                }

                wrong++;
            }
        }

        ParityReport.Write($"Higgs Audio tokenizer {(gpu ? "vulkan" : "cpu")}: {wrong} of {expected.Length} codes differ, {ties} near-tie flips"
            + (details.Count > 0 ? $" ({string.Join("; ", details)})" : ""));
        Assert.True(wrong == 0, $"{wrong} of {expected.Length} codes differ: {string.Join("; ", details)}");

        // The decoder on the reference codes, so that a near-tie flip in the encoder does not show up as a decoder error.
        var decoded = await codec.DecodeAsync(new CodecCodes(codes.Codebooks, frames, expected), TestContext.Current.CancellationToken);
        var reference = AudioModels.Floats("higgs_dec.f32");
        Assert.Equal(reference.Length, decoded.Samples.Length);
        double error = AudioModels.RelativeRms(decoded.Samples.Span, reference);
        ParityReport.Write($"Higgs Audio tokenizer {(gpu ? "vulkan" : "cpu")}: decoded audio relative RMS {error:E2}");
        Assert.True(error < 1e-4, $"relative RMS {error}");
    }
}
