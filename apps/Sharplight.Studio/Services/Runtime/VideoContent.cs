namespace Sharplight.Studio.Services.Runtime;

/// <summary>A video attached to a chat message.</summary>
/// <param name="Data">The encoded file (MP4, WebM, ...).</param>
/// <param name="MediaType">The media type (<c>video/mp4</c>), or null when unknown.</param>
internal sealed record VideoContent(byte[] Data, string? MediaType);
