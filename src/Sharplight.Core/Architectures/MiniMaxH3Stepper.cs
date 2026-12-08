namespace Sharplight.Architectures;

/// <summary>
/// The sampler of a MiniMax H3 run: the generated video and the generated audio step down their own sigma schedules
/// (<see cref="MiniMaxH3Schedule.Sigmas"/> with the video's and the audio's shift) over one step index, with an Euler update along the
/// denoiser's outputs. Those are noise − data (the engine's flow convention), so a step is x += (σ_next − σ) · v per stream with its own
/// σ; the last step of each stream ends at σ = 0, the clean latents. Conditioning rows are graph inputs of their own and are never
/// stepped.
/// </summary>
internal sealed class MiniMaxH3Stepper
{
    private readonly float[] _video;
    private readonly float[] _audio;

    /// <summary>Creates the stepper of a run.</summary>
    /// <param name="points">Points of the sigma grid, the terminal 0 included (the reference's <c>num_inference_steps</c>; at least 2).</param>
    /// <param name="shift">The video stream's shift.</param>
    /// <param name="audioShift">The audio stream's shift.</param>
    public MiniMaxH3Stepper(int points, float shift, float audioShift)
    {
        _video = MiniMaxH3Schedule.Sigmas(points, shift);
        _audio = MiniMaxH3Schedule.Sigmas(points, audioShift);
    }

    /// <summary>The video stream's sigmas, from 1 down to 0.</summary>
    public IReadOnlyList<float> VideoSigmas => _video;

    /// <summary>The audio stream's sigmas, from 1 down to 0.</summary>
    public IReadOnlyList<float> AudioSigmas => _audio;

    /// <summary>
    /// Denoiser evaluations of the run: one less than the grid has points (the reference walks both schedules together, so a schedule
    /// that lost points to single-precision collisions under its shift bounds the other).
    /// </summary>
    public int Evaluations => Math.Min(_video.Length, _audio.Length) - 1;

    /// <summary>The denoiser's <c>timestep</c> input of evaluation <paramref name="index"/> (<see cref="MiniMaxH3Schedule.Timesteps"/>).</summary>
    /// <param name="index">The evaluation, from 0.</param>
    public float[] Timesteps(int index)
    {
        Check(index);
        return MiniMaxH3Schedule.Timesteps(_video[index], _audio[index]);
    }

    /// <summary>Applies evaluation <paramref name="index"/>'s predictions to both streams.</summary>
    /// <param name="index">The evaluation, from 0.</param>
    /// <param name="prediction">The denoiser's video output (noise − data), in the layout of <paramref name="latent"/>.</param>
    /// <param name="latent">The generated video latents, updated in place.</param>
    /// <param name="audioPrediction">The denoiser's audio output (noise − data), in the layout of <paramref name="audioLatent"/>.</param>
    /// <param name="audioLatent">The generated audio latents, updated in place.</param>
    public void Step(int index, ReadOnlySpan<float> prediction, Span<float> latent, ReadOnlySpan<float> audioPrediction, Span<float> audioLatent)
    {
        Check(index);
        Euler(_video[index + 1] - _video[index], prediction, latent);
        Euler(_audio[index + 1] - _audio[index], audioPrediction, audioLatent);
    }

    /// <summary>
    /// A conditioning latent at its noise augmentation level, as the reference presents keyframes and reference pictures / videos:
    /// t · x + (1 − t) · noise in single precision with t = <see cref="MiniMaxH3Schedule.ConditionLevel"/>.
    /// </summary>
    /// <param name="latent">The clean conditioning latents, noised in place.</param>
    /// <param name="noise">Standard normal noise of the same length.</param>
    /// <param name="level">The level t.</param>
    public static void NoiseCondition(Span<float> latent, ReadOnlySpan<float> noise, float level = MiniMaxH3Schedule.ConditionLevel)
    {
        if (noise.Length != latent.Length)
        {
            throw new ArgumentException($"The noise has {noise.Length} values; the conditioning latents have {latent.Length}.", nameof(noise));
        }

        float rest = 1f - level;
        for (int i = 0; i < latent.Length; i++)
        {
            latent[i] = (level * latent[i]) + (rest * noise[i]);
        }
    }

    private static void Euler(float delta, ReadOnlySpan<float> prediction, Span<float> latent)
    {
        if (prediction.Length != latent.Length)
        {
            throw new ArgumentException($"The prediction has {prediction.Length} values; the latents have {latent.Length}.", nameof(prediction));
        }

        for (int i = 0; i < latent.Length; i++)
        {
            latent[i] += delta * prediction[i];
        }
    }

    private void Check(int index)
    {
        if ((uint)index >= (uint)Evaluations)
        {
            throw new ArgumentOutOfRangeException(nameof(index), index, $"The run has {Evaluations} evaluations.");
        }
    }
}
