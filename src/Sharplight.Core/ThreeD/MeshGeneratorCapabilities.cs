namespace Sharplight.ThreeD;

/// <summary>What an <see cref="IMeshGenerator"/> takes and produces.</summary>
/// <param name="AcceptsImage">The model takes an input image (image-to-3D, reconstruction).</param>
/// <param name="AcceptsPrompt">The model takes a text prompt (text-to-3D, or a prompt that guides an image).</param>
/// <param name="Output">Whether the result is a triangle mesh or a point cloud.</param>
/// <param name="HasColors">The result carries vertex colours.</param>
/// <param name="Denoises">The model denoises in steps (diffusion: Hunyuan3D, TRELLIS), so <see cref="MeshGenerationOptions.Steps"/>, <see cref="MeshGenerationOptions.GuidanceScale"/>
/// and <see cref="MeshGenerationOptions.Seed"/> apply.</param>
/// <param name="MaxImages">The most views one request may carry in <see cref="MeshGenerationRequest.Images"/> (1 for single-image models; multi-view
/// reconstruction models such as VGGT take several and also implement <see cref="ISceneReconstructor"/>).</param>
public sealed record MeshGeneratorCapabilities(bool AcceptsImage, bool AcceptsPrompt, MeshOutputKind Output, bool HasColors = true, bool Denoises = false,
    int MaxImages = 1);
