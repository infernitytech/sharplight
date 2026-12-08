using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// MiniMax H3's sampler over its two sigma schedules (<see cref="MiniMaxH3Stepper"/>) and the preparation of a request's media
/// (<see cref="MiniMaxH3Media"/>); no model files.
/// </summary>
public sealed class MiniMaxH3SamplingTests
{
    [Theory]
    [InlineData(8)]
    [InlineData(5)]
    [InlineData(2)]
    public void BothStreamsWalkTheirOwnScheduleToTheCleanLatents(int points)
    {
        var stepper = new MiniMaxH3Stepper(points, 12f, 3f);
        Assert.Equal(points - 1, stepper.Evaluations);
        Assert.Equal(MiniMaxH3Schedule.Sigmas(points, 12f), stepper.VideoSigmas);
        Assert.Equal(MiniMaxH3Schedule.Sigmas(points, 3f), stepper.AudioSigmas);
        Assert.Equal((1f, 0f), (stepper.VideoSigmas[0], stepper.VideoSigmas[^1]));
        Assert.Equal((1f, 0f), (stepper.AudioSigmas[0], stepper.AudioSigmas[^1]));

        // A denoiser that knows the data exactly predicts noise − data: every stream ends at its data, whatever its schedule.
        float[] data = [0.25f, -1.5f, 3f];
        float[] noise = [1f, 0.5f, -2f];
        float[] audioData = [2f, -0.75f];
        float[] audioNoise = [-0.3f, 1.25f];
        var latent = (float[])noise.Clone();
        var audio = (float[])audioNoise.Clone();
        var velocity = noise.Zip(data, (n, d) => n - d).ToArray();
        var audioVelocity = audioNoise.Zip(audioData, (n, d) => n - d).ToArray();
        for (int i = 0; i < stepper.Evaluations; i++)
        {
            // The streams are at their own noise levels during the run: x = (1 − σ) · data + σ · noise.
            for (int k = 0; k < data.Length; k++)
            {
                Assert.Equal(((1 - stepper.VideoSigmas[i]) * data[k]) + (stepper.VideoSigmas[i] * noise[k]), latent[k], 1e-5f);
            }

            for (int k = 0; k < audioData.Length; k++)
            {
                Assert.Equal(((1 - stepper.AudioSigmas[i]) * audioData[k]) + (stepper.AudioSigmas[i] * audioNoise[k]), audio[k], 1e-5f);
            }

            stepper.Step(i, velocity, latent, audioVelocity, audio);
        }

        Assert.Equal(data, latent, (a, b) => Math.Abs(a - b) < 1e-5f);
        Assert.Equal(audioData, audio, (a, b) => Math.Abs(a - b) < 1e-5f);
    }

    [Fact]
    public void TimestepsCarryBothLevelsAndTheConditioningLevels()
    {
        var stepper = new MiniMaxH3Stepper(8, 12f, 3f);
        // The first evaluation: everything generated is pure noise; conditioning video rows sit at σ = 0.001, conditioning audio is clean.
        Assert.Equal([1000f, 1000f, 1f, 0f], stepper.Timesteps(0), (a, b) => Math.Abs(a - b) < 1e-3f);
        for (int i = 1; i < stepper.Evaluations; i++)
        {
            float[] timesteps = stepper.Timesteps(i);
            Assert.Equal(stepper.VideoSigmas[i] * 1000f, timesteps[0], 1e-3f);
            Assert.Equal(stepper.AudioSigmas[i] * 1000f, timesteps[1], 1e-3f);
            // The shift of 12 keeps the video noisier than the audio at every inner step.
            Assert.True(timesteps[0] > timesteps[1], $"step {i}: video {timesteps[0]}, audio {timesteps[1]}");
            Assert.Equal(1f, timesteps[2], 1e-3f);
            Assert.Equal(0f, timesteps[3]);
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => stepper.Timesteps(stepper.Evaluations));
        Assert.Throws<ArgumentOutOfRangeException>(() => stepper.Step(-1, [], [], [], []));
        Assert.Throws<ArgumentException>(() => stepper.Step(0, new float[2], new float[3], [], []));
    }

    [Fact]
    public void ConditioningLatentsAreNoisedToTheAugmentationLevel()
    {
        float[] latent = [1f, -2f, 0.5f];
        MiniMaxH3Stepper.NoiseCondition(latent, [10f, 10f, -10f]);
        Assert.Equal([0.999f + 0.01f, -1.998f + 0.01f, 0.4995f - 0.01f], latent, (a, b) => Math.Abs(a - b) < 1e-5f);
        Assert.Throws<ArgumentException>(() => MiniMaxH3Stepper.NoiseCondition(latent, new float[2]));
    }

    [Theory]
    // The released canvas rule (short edge 768, at most 768 · 1344 pixels, multiples of 32): values of diffusers' resolve_canvas_size.
    [InlineData(16, 9, 768, 1344)]
    [InlineData(9, 16, 1344, 768)]
    [InlineData(1, 1, 768, 768)]
    [InlineData(4, 3, 768, 1024)]
    [InlineData(21, 9, 672, 1536)]
    [InlineData(4, 1, 512, 2016)]
    public void TheCanvasFollowsTheAspectRatio(int aspectWidth, int aspectHeight, int height, int width)
        => Assert.Equal((height, width), MiniMaxH3Media.CanvasSize(aspectWidth, aspectHeight, 32, 768, 768 * 1344));

    [Fact]
    public void ReferencePicturesGetAShortEdgeOfTheirOwn()
    {
        Assert.Equal((2048, 2048), MiniMaxH3Media.ReferenceImageSize(512, 512, 32, 2048));
        Assert.Equal((2048, 3648), MiniMaxH3Media.ReferenceImageSize(1920, 1080, 32, 2048));
        Assert.Equal((3072, 2048), MiniMaxH3Media.ReferenceImageSize(4000, 6000, 32, 2048));
        Assert.Throws<ArgumentException>(() => MiniMaxH3Media.ReferenceImageSize(100, 500, 32, 2048));
        Assert.Throws<ArgumentException>(() => MiniMaxH3Media.CanvasSize(9, 2, 32, 768, 768 * 1344));
    }

    [Fact]
    public void ReferenceVideosAreHeldOrDroppedOntoTheFrameRate()
    {
        Assert.Equal([0, 1, 2, 3], MiniMaxH3Media.ResampleFrames(6, 24, 24, 4));
        // 12 → 24 frames per second: every frame twice; 48 → 24: every second frame (slots ⌊i / 2 + ½⌋).
        Assert.Equal([0, 0, 1, 1, 2, 2], MiniMaxH3Media.ResampleFrames(3, 12, 24, 100));
        Assert.Equal([0, 2, 4], MiniMaxH3Media.ResampleFrames(6, 48, 24, 100));
        // 30 → 24: 5 frames fill 4 slots.
        Assert.Equal([0, 1, 3, 4], MiniMaxH3Media.ResampleFrames(5, 30, 24, 100));
        Assert.Throws<ArgumentException>(() => MiniMaxH3Media.ResampleFrames(5, 0, 24, 100));
    }

    [Fact]
    public void ASecondKeyframeIsCoverCropped()
    {
        // A 4 × 2 picture whose columns are 0, 80, 160, 240 covers a 2 × 2 canvas at its own size: the two middle columns remain.
        var pixels = new byte[4 * 2 * 3];
        for (int i = 0; i < 8; i++)
        {
            pixels.AsSpan(i * 3, 3).Fill((byte)(i % 4 * 80));
        }

        using var image = new RgbImage(4, 2, pixels);
        byte[] cropped = MiniMaxH3Media.CoverCrop(image, 2, 2);
        Assert.Equal([80, 80, 80, 160, 160, 160, 80, 80, 80, 160, 160, 160], cropped);
        Assert.Equal(pixels, MiniMaxH3Media.CoverCrop(image, 4, 2));
        Assert.Equal(8 * 6 * 3, MiniMaxH3Media.Stretch(image, 8, 6).Length);

        var planar = new float[3 * 2 * 4];
        MiniMaxH3Media.WriteFrame(cropped, planar, 1, 2, 4);
        Assert.Equal([0f, 0f, 0f, 0f, 80 / 255f, 160 / 255f, 80 / 255f, 160 / 255f], planar[..8]);
    }

    [Fact]
    public void ReferenceSoundBecomesTwoPaddedChannels()
    {
        // Mono at the VAE's rate: both channels carry it, cut to the generated length, zero-padded to whole latents.
        using var mono = new AudioBuffer(Enumerable.Range(1, 100).Select(i => i / 100f).ToArray(), 1600, 1);
        var (channels, latents) = MiniMaxH3Media.StereoChannels(mono, 1600, 0.05, 40);
        Assert.Equal(2, latents);
        Assert.Equal(80, channels[0].Length);
        Assert.Equal(channels[0], channels[1]);
        Assert.Equal(0.8f, channels[0][79], 1e-6f);

        var (padded, paddedLatents) = MiniMaxH3Media.StereoChannels(mono, 1600, 10, 40);
        Assert.Equal(3, paddedLatents);
        Assert.Equal(1f, padded[1][99], 1e-6f);
        Assert.Equal(0f, padded[1][100]);

        using var stereo = new AudioBuffer(new float[] { 0.1f, -0.1f, 0.2f, -0.2f }, 1600, 2);
        var (split, _) = MiniMaxH3Media.StereoChannels(stereo, 1600, 1, 40);
        Assert.Equal((0.2f, -0.2f), (split[0][1], split[1][1]));
        using var surround = new AudioBuffer(new float[6], 1600, 3);
        Assert.Throws<ArgumentException>(() => MiniMaxH3Media.StereoChannels(surround, 1600, 1, 40));
    }
}
