using Sharplight.Runtime;

namespace Sharplight.Studio.Services.Maintenance;

/// <summary>A model file that was rewritten as a fresh copy (#946).</summary>
/// <param name="Path">The file.</param>
/// <param name="Before">Its layout before.</param>
/// <param name="After">Its layout now, or null when it could not be measured.</param>
internal sealed record DefragmentedFile(string Path, FileFragmentation Before, FileFragmentation? After);
