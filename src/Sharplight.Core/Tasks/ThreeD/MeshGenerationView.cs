using Sharplight.Vision;

namespace Sharplight.ThreeD;

/// <summary>One input view of a <see cref="MeshGenerationRequest"/>: an image with an optional cut-out and, for multi-view shape models, the side it shows.</summary>
/// <param name="Image">The view, ideally one object on a plain background.</param>
/// <param name="ForegroundAlpha">
/// The object's cut-out from <paramref name="Image"/> as an 8-bit alpha channel: one byte per pixel, row-major (<c>Width · Height</c> entries), 0 for background,
/// 255 for the object, values in between for partly covered pixels (hair, soft edges). Typically the matte of a background-removal model
/// (BiRefNet / RMBG, <see cref="Vision.SemanticSegmentationResult.Alpha"/>) or the alpha channel of an RGBA file. Image-to-3D models that cut the object out use it
/// instead of their own background removal (when <see cref="MeshGenerationOptions.RemoveBackground"/> is not off); empty lets the model find the background
/// itself. Reconstruction models (VGGT) ignore it.
/// </param>
/// <param name="Side">
/// The side of the object this view shows, for multi-view shape models (Hunyuan3D-2mv); each side at most once. <see langword="null"/> in every view takes the
/// views as <see cref="ObjectSide.Front"/>, <see cref="ObjectSide.Left"/>, <see cref="ObjectSide.Back"/>, <see cref="ObjectSide.Right"/> in request order.
/// Reconstruction models (VGGT) and single-image models ignore it.
/// </param>
public sealed record MeshGenerationView(ImageInput Image, ReadOnlyMemory<byte> ForegroundAlpha = default, ObjectSide? Side = null);
