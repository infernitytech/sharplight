namespace Sharplight.AndroidSample;

/// <summary>A model file of the sample: its name on the device, where to download it and its SHA-256.</summary>
/// <param name="FileName">The file name in the app's model folder.</param>
/// <param name="Url">The download address.</param>
/// <param name="Sha256">The expected SHA-256 as lower-case hex.</param>
/// <param name="Description">What the model is, for the screen.</param>
internal sealed record ModelFile(string FileName, string Url, string Sha256, string Description);
