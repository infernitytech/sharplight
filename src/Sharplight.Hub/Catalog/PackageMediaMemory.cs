namespace Sharplight.Hub.Catalog;

/// <summary>
/// The workspace of a multimodal chat model's media towers beside its decoder (<see cref="CatalogPackageInspector.MeasureMedia"/>, #2758): the vision
/// encoder's activations for an image of the engine's default image token budget, the audio tower's for its longest clip, and the media embedding rows
/// of a prompt pass on the multimodal decode graph. An engine holds one of each tower, encoding one image or clip at a time, so they count once per
/// loaded model (as <c>ChatEngineBuilder.MediaFootprint</c>, #2333); the towers' weights are in the package's weight bytes already.
/// </summary>
/// <param name="VisionActivationBytes">Activations of the vision encoder (0 without one).</param>
/// <param name="AudioActivationBytes">Activations of the audio tower (0 without one).</param>
/// <param name="RowBytes">The media embedding rows of a prompt pass on the multimodal decode graph.</param>
public sealed record PackageMediaMemory(long VisionActivationBytes, long AudioActivationBytes, long RowBytes)
{
    /// <summary>The bytes the manifest's overhead adds for the towers.</summary>
    public long Bytes => VisionActivationBytes + AudioActivationBytes + RowBytes;
}
