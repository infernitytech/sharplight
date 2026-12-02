namespace Sharplight.Studio.Services.Runtime;

/// <summary>A recording attached to a chat message.</summary>
/// <param name="Data">The encoded file (a WAV file).</param>
/// <param name="Format">The container format the engine decodes (<c>wav</c>).</param>
internal sealed record AudioContent(byte[] Data, string Format);
