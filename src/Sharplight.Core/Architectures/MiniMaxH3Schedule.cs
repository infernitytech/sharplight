namespace Sharplight.Architectures;

/// <summary>
/// The noise levels of a MiniMax H3 run. Video and audio step down the same uniform grid under different shifts (12 and 3 for the
/// released checkpoints), σ' = shift · σ / (1 + (shift − 1) · σ); conditioning rows stay at their noise augmentation level.
/// </summary>
internal static class MiniMaxH3Schedule
{
    /// <summary>The noise augmentation level of conditioning video rows: they are presented at t = 0.999 (σ = 0.001) at the least.</summary>
    public const float ConditionLevel = 0.999f;

    /// <summary>
    /// The sigma schedule: <paramref name="points"/> uniform points from 1 to 0 pushed through the shift in single precision, consecutive
    /// duplicates collapsed. The last point is 0, so the schedule drives one model evaluation less than it has points.
    /// </summary>
    /// <param name="points">Grid points, the terminal 0 included (at least 2).</param>
    /// <param name="shift">The stream's shift.</param>
    public static float[] Sigmas(int points, float shift)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(points, 2);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(shift);
        var sigmas = new List<float>(points);
        for (int i = 0; i < points; i++)
        {
            // torch.linspace: from the start in the first half, from the end in the second.
            float step = -1f / (points - 1);
            float value = i < points / 2 ? 1f + step * i : 0f - step * (points - 1 - i);
            float shifted = shift * value / (1f + (shift - 1f) * value);
            if (sigmas.Count == 0 || sigmas[^1] != shifted)
            {
                sigmas.Add(shifted);
            }
        }

        return [.. sigmas];
    }

    /// <summary>
    /// The denoiser's timestep input (σ · 1000 per timestep class, see <see cref="MiniMaxH3TransformerGraphBuilder"/>): the generated
    /// video and audio at their own levels, conditioning video rows at the lower of the video's level and the augmentation level,
    /// conditioning audio rows clean.
    /// </summary>
    /// <param name="videoSigma">σ of the generated video.</param>
    /// <param name="audioSigma">σ of the generated audio.</param>
    /// <param name="conditionLevel">The t the conditioning video rows are noised to.</param>
    public static float[] Timesteps(float videoSigma, float audioSigma, float conditionLevel = ConditionLevel)
        => [videoSigma * 1000f, audioSigma * 1000f, Math.Min(videoSigma, 1f - conditionLevel) * 1000f, 0f];
}
