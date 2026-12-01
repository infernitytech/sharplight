namespace Sharplight.Import.Gguf;

/// <summary>
/// Tensor data was read that is not there: the file is checked (<see cref="GgufSupport.Validate"/>) or sized
/// (<see cref="GgufImporter.OpenHeader(string)"/>) from its start alone.
/// </summary>
internal sealed class GgufHeaderOnlyDataException : InvalidOperationException
{
    /// <summary>Creates the exception for the tensor whose data was read.</summary>
    /// <param name="tensor">The tensor's GGUF name.</param>
    public GgufHeaderOnlyDataException(string tensor)
        : base($"The data of tensor '{tensor}' is not available: only the start of the file is there.")
    {
    }
}
