namespace Sharplight.Hub;

/// <summary>The server answered a range request with the whole file: download it over a single connection instead.</summary>
internal sealed class RangesNotSupportedException() : Exception("the server ignores byte ranges");
