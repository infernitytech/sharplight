namespace Sharplight.Studio.Services.CodingTools;

/// <summary>A coding tool's configuration could not be read or written; the message says which file and why.</summary>
internal sealed class CodingToolException(string message, Exception? inner = null) : Exception(message, inner);
