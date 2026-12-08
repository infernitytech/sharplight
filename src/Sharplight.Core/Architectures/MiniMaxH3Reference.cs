namespace Sharplight.Architectures;

/// <summary>The geometry of one reference block of a MiniMax H3 request (reference-to-video checkpoints), in the order of the request.</summary>
/// <param name="Kind">What the block holds.</param>
/// <param name="Frames">Latent frames of a picture (1) or video; 0 for audio.</param>
/// <param name="LatentHeight">Latent height of a picture or video (its own size, not the generated video's); 0 for audio.</param>
/// <param name="LatentWidth">Latent width of a picture or video; 0 for audio.</param>
/// <param name="AudioFrames">Audio latents per stereo channel of an audio clip or of a video's soundtrack; 0 without audio.</param>
internal sealed record MiniMaxH3Reference(MiniMaxH3ReferenceKind Kind, int Frames, int LatentHeight, int LatentWidth, int AudioFrames);
