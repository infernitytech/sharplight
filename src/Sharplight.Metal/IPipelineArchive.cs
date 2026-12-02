namespace Sharplight.Metal;

/// <summary>
/// A binary archive of compute pipelines that pipelines can be added to and that serializes to bytes (<see cref="MetalBinaryArchive"/>; a
/// fake in tests). Not thread-safe.
/// </summary>
internal interface IPipelineArchive : IDisposable
{
    /// <summary>Compiles the pipeline of <paramref name="function"/> into the archive.</summary>
    /// <exception cref="InvalidOperationException">The pipeline could not be added.</exception>
    public void Add(nint function);

    /// <summary>The archive's serialized bytes.</summary>
    /// <exception cref="InvalidOperationException">The archive could not be serialized.</exception>
    public byte[] Serialize();
}
