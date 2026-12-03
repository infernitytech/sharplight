namespace Sharplight.ThreeD;

/// <summary>
/// Settings of diffusion shape models (Hunyuan3D, TRELLIS; <see cref="MeshGenerationCapabilities.SupportsDenoising"/>); <see langword="null"/> takes the model's
/// default (<see cref="MeshGenerationDefaults"/>).
/// </summary>
public sealed record MeshDiffusionOptions
{
    /// <summary>Denoising steps.</summary>
    public int? Steps { get; init; }

    /// <summary>Classifier-free guidance scale.</summary>
    public float? GuidanceScale { get; init; }

    /// <summary>Fixes the noise; <see langword="null"/> is random (the seed used is <see cref="MeshGenerationResult.Seed"/>).</summary>
    public long? Seed { get; init; }
}
