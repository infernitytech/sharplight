namespace Sharplight.ThreeD;

/// <summary>The values an <see cref="IMeshGenerator"/> uses for the settings a request leaves unset.</summary>
/// <param name="Steps">The denoising steps used when <see cref="MeshDiffusionOptions.Steps"/> is not set (for example 50 for Hunyuan3D, 5 for its
/// consistency-distilled turbo models); null when the model does not denoise or does not say.</param>
/// <param name="GuidanceScale">The guidance scale used when <see cref="MeshDiffusionOptions.GuidanceScale"/> is not set; null when it does not apply.</param>
/// <param name="Resolution">The grid resolution (cells per side) used when <see cref="MeshGenerationOptions.Resolution"/> is not set; null when it does not
/// apply (point clouds) or the model does not say.</param>
public sealed record MeshGenerationDefaults(int? Steps = null, float? GuidanceScale = null, int? Resolution = null);
