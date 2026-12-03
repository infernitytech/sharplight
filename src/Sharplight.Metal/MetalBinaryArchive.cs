using Sharplight.Metal.Interop;
using Sharplight.Storage;

namespace Sharplight.Metal;

/// <summary>
/// An <c>MTLBinaryArchive</c>: the GPU machine code of compute pipelines for one GPU family and OS build, the device stage of the Metal
/// provider. Archives are created from and serialized to files, so stored bytes pass through a temporary file that lives as long as the
/// archive (Metal may read it lazily), in the cache folder of the active storage mode (<see cref="StorageLayout"/>, <c>metal</c>). Not thread-safe for adding pipelines; pipeline creation may use it from any thread.
/// Adding pipelines makes Metal create a work directory (in the first add that compiles, else in the serialization) that it never deletes; the archive finds it and deletes it when it is
/// disposed (<see cref="GpuArchiverWorkDirectories"/>, #1072).
/// </summary>
internal sealed unsafe class MetalBinaryArchive : IPipelineArchive
{
    private readonly string? _file;
    private readonly StorageLayout? _storage;
    private readonly ArchiveWorkDirectoryLog? _log;
    private bool _searching = true;

    private MetalBinaryArchive(nint handle, string? file, StorageLayout? storage, ArchiveWorkDirectoryLog? log)
    {
        Handle = handle;
        _file = file;
        _storage = storage;
        _log = log;
    }

    /// <summary>The Metal work directory created for the archive's pipelines, deleted at <see cref="Dispose"/> (null before an add or when it was not found).</summary>
    public string? WorkDirectory { get; private set; }

    /// <summary>The retained <c>MTLBinaryArchive</c>.</summary>
    public nint Handle { get; private set; }

    /// <summary>A new, empty archive.</summary>
    /// <exception cref="InvalidOperationException">Metal could not create the archive.</exception>
    /// <param name="device">The <c>MTLDevice</c>.</param>
    /// <param name="storage">The storage layout whose cache folder holds the temporary files.</param>
    /// <param name="log">Notes what became of the archive's Metal work directory (optional).</param>
    public static MetalBinaryArchive CreateEmpty(nint device, StorageLayout? storage, ArchiveWorkDirectoryLog? log = null) => Create(device, null, storage, log) ?? throw new InvalidOperationException("Metal could not create a binary archive.");

    /// <summary>The archive serialized in <paramref name="data"/>, or null when Metal rejects it (damaged, other GPU or OS build).</summary>
    public static MetalBinaryArchive? Load(nint device, ReadOnlySpan<byte> data, StorageLayout? storage)
    {
        string file = TemporaryFile(storage);
        File.WriteAllBytes(file, data.ToArray());
        var archive = Create(device, file, storage, null);
        if (archive is null)
        {
            File.Delete(file);
        }

        return archive;
    }

    private static MetalBinaryArchive? Create(nint device, string? file, StorageLayout? storage, ArchiveWorkDirectoryLog? log)
    {
        using var pool = AutoreleasePool.Push();
        nint descriptor = Foundation.New("MTLBinaryArchiveDescriptor");
        try
        {
            if (file is not null)
            {
                ObjCRuntime.SendVoid(descriptor, Selectors.SetUrl, Foundation.FileUrl(file));
            }

            nint error = 0;
            nint handle = ObjCRuntime.Send(device, Selectors.NewBinaryArchiveWithDescriptor, descriptor, &error);
            return handle == 0 ? null : new MetalBinaryArchive(handle, file, storage, log);
        }
        finally
        {
            Foundation.Release(descriptor);
        }
    }

    /// <summary>Compiles the pipeline of <paramref name="function"/> into the archive.</summary>
    /// <exception cref="InvalidOperationException">Metal could not add the pipeline.</exception>
    public void Add(nint function) => Track(() => AddPipeline(function));

    /// <summary>
    /// Runs an add or the serialization, finding the work directory Metal creates for the archive while it was not found yet: in the first add
    /// that compiles, or in the serialization when every pipeline was in Metal's compiler cache (possibly also in an operation that fails).
    /// </summary>
    private void Track(Action operation)
    {
        if (!_searching)
        {
            operation();
            return;
        }

        GpuArchiverWorkDirectories.Attribute(operation, (directory, ambiguous) =>
        {
            if (directory is not null)
            {
                WorkDirectory = directory;
                _searching = false;
            }
            else if (ambiguous)
            {
                _searching = false;
                _log?.OnUnattributed();
            }
        });
    }

    private void AddPipeline(nint function)
    {
        using var pool = AutoreleasePool.Push();
        nint descriptor = Foundation.New("MTLComputePipelineDescriptor");
        try
        {
            ObjCRuntime.SendVoid(descriptor, Selectors.SetComputeFunction, function);
            nint error = 0;
            if (ObjCRuntime.SendBool(Handle, Selectors.AddComputePipelineFunctionsWithDescriptor, descriptor, &error) == 0)
            {
                throw new InvalidOperationException("Metal could not add a pipeline to the binary archive: " + Foundation.ErrorText(error, "unknown error"));
            }
        }
        finally
        {
            Foundation.Release(descriptor);
        }
    }

    /// <summary>The archive's serialized bytes.</summary>
    /// <exception cref="InvalidOperationException">Metal could not serialize the archive.</exception>
    public byte[] Serialize()
    {
        string file = TemporaryFile(_storage);
        try
        {
            Track(() =>
            {
                using var pool = AutoreleasePool.Push();
                nint error = 0;
                if (ObjCRuntime.SendBool(Handle, Selectors.SerializeToUrl, Foundation.FileUrl(file), &error) == 0)
                {
                    throw new InvalidOperationException("Metal could not serialize the binary archive: " + Foundation.ErrorText(error, "unknown error"));
                }
            });
            return File.ReadAllBytes(file);
        }
        finally
        {
            File.Delete(file);
        }
    }

    private static string TemporaryFile(StorageLayout? storage)
    {
        string directory = Path.Combine((storage ?? StorageLayout.Resolve(StorageEnvironment.Process)).CacheDirectory, "metal");
        Directory.CreateDirectory(directory);
        return Path.Combine(directory, $"archive-{Guid.NewGuid():N}.metallib");
    }

    public void Dispose()
    {
        Foundation.Release(Handle);
        Handle = 0;
        if (WorkDirectory is { } directory)
        {
            WorkDirectory = null;
            if (GpuArchiverWorkDirectories.Delete(directory))
            {
                _log?.OnDeleted(directory);
            }
            else
            {
                _log?.OnUndeleted();
            }
        }

        if (_file is not null)
        {
            File.Delete(_file);
        }
    }
}
