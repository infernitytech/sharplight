using Sharplight.Audio;

namespace Sharplight.AudioModels.Tests;

/// <summary>
/// Seeds became 64-bit in 0.3: a seed within the 32-bit range must reproduce the audio of the releases with 32-bit seeds. Those releases drew the initial noise
/// and the stochastic sampler's step noise from one <c>new Random(seed)</c> (Box-Muller, <see cref="AudioNoise"/>) and Stable Audio 3's decoder dither from
/// <c>new Random(seed · 31 + 17)</c>. The test rebuilds those 32-bit streams itself and checks that a run from the 64-bit seed is bit-identical to the run from
/// the rebuilt noise, so it holds for any weights of the tiny models (they are random and regenerated per machine, #1538) instead of comparing against hashes
/// recorded with one machine's weights.
/// </summary>
public class SeedCompatibilityTests
{
    private const int Steps = 3;

    [Theory]
    [InlineData("tiny-random-stable-audio", "diffusers", 12345L)]
    [InlineData("tiny-random-stable-audio", "diffusers", -7L)]
    [InlineData("tiny-random-stable-audio-3", "small", 12345L)]
    [InlineData("tiny-random-stable-audio-3", "small", -7L)]
    public async Task Int32_seeds_generate_the_audio_of_32_bit_seeds(string model, string variant, long seed)
    {
        string path = Path.Combine(AudioModels.Model(model), variant);
        AudioModels.Require(path);
        using var loaded = AudioModels.Load(AudioModels.Open(false), path);
        using var generator = AudioModels.Client<IAudioGenerator>(loaded);
        var request = new AudioGenerationRequest { Prompt = "a dog barking twice in a quiet room", NegativePrompt = "music, noise", Duration = TimeSpan.FromSeconds(0.4) };
        var seeded = new AudioGenerationOptions { Steps = Steps, Seed = seed };
        var token = TestContext.Current.CancellationToken;

        var latents = await generator.GenerateLatentsAsync(request, seeded, token);
        var result = await generator.GenerateAsync(request, seeded, token);
        Assert.Equal(seed, result.Seed);
        Assert.Equal(408, result.Audio.Samples.Length);

        // The 32-bit release's draws: the initial noise, then one array per step (models with a deterministic sampler ignore the step noise). The decoder dither
        // still comes from the seed; Dither_seeds_are_the_32_bit_ones covers its derivation.
        int count = latents.Values.Length;
        var random = new Random((int)seed);
        var initial = new float[count];
        AudioNoise.Fill(random, initial);
        var stepNoise = new ReadOnlyMemory<float>[Steps];
        for (int step = 0; step < Steps; step++)
        {
            var noise = new float[count];
            AudioNoise.Fill(random, noise);
            stepNoise[step] = noise;
        }

        var rebuilt = seeded with { InitialNoise = initial, StepNoise = stepNoise };
        var expectedLatents = await generator.GenerateLatentsAsync(request, rebuilt, token);
        var expected = await generator.GenerateAsync(request, rebuilt, token);
        Assert.Equal(Bits(expectedLatents.Values.Span), Bits(latents.Values.Span));
        Assert.Equal(Bits(expected.Audio.Samples.Span), Bits(result.Audio.Samples.Span));
    }

    [Theory]
    [InlineData(12345L)]
    [InlineData(-7L)]
    [InlineData(int.MaxValue)]
    [InlineData(int.MinValue)]
    public void Dither_seeds_are_the_32_bit_ones(long seed)
    {
        int narrow = (int)seed;
        Assert.Equal(unchecked((narrow * 31) + 17), FlowAudioDiffusionClient.DitherSeed(seed));
    }

    private static uint[] Bits(ReadOnlySpan<float> values)
    {
        var bits = new uint[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            bits[i] = BitConverter.SingleToUInt32Bits(values[i]);
        }

        return bits;
    }
}
