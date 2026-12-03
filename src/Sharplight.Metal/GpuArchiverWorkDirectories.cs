using Sharplight.Metal.Interop;

namespace Sharplight.Metal;

/// <summary>
/// Metal's work directories of binary archives (#1072). The first add to an <c>MTLBinaryArchive</c> that compiles
/// (<c>addComputePipelineFunctionsWithDescriptor:error:</c>), or its serialization when every pipeline was in Metal's compiler cache, creates a <c>gpuarchiver-XXXXXX</c> directory (0.5-2.5 MB: an LMDB
/// <c>PersistentState</c>, the pipeline descriptors, AIR and GPU code) under
/// <c>$(getconf DARWIN_USER_CACHE_DIR)[&lt;bundle id&gt;/]com.apple.gpuarchiver</c>, which <c>serializeToURL:error:</c> reads, and which
/// Metal never deletes: not when the archive is released, not when the device is, not when the process exits (macOS 27.2, Apple M6).
/// Loading an archive, creating pipelines with or without archives and plain compiles create none. So each archive the provider writes
/// finds its directory here and deletes it once it is released.
/// </summary>
/// <remarks>
/// The directory has a random name and no process holds it open, so it is found by listing the folder before and after each add to an
/// archive and its serialization until it appeared (Metal creates it in the first add that compiles, or in the serialization when every
/// pipeline was in its compiler cache). These operations are serialized in this process for that; another process (all bundle-less programs share
/// the folder, all <c>dotnet x.dll</c> programs share <c>com.microsoft.dotnet.dotnet/</c>'s) can still create one in the same moment.
/// Then nothing is deleted: a directory of another process's live archive must survive until that archive is serialized.
/// <c>tools/infra/disk-guard.sh</c> removes such leftovers on the fleet's Mac.
/// </remarks>
internal static class GpuArchiverWorkDirectories
{
    private static readonly Lock s_lock = new();
    private static readonly Lazy<string?> s_folder = new(ResolveFolder);
    private static FolderListing? s_listing;

    /// <summary>The folder Metal puts this process's archive work directories in, or null when it cannot be determined.</summary>
    public static string? Folder => s_folder.Value;

    /// <summary>
    /// Runs <paramref name="operation"/>, an add to or the serialization of an archive whose work directory was not found yet, and then calls
    /// <paramref name="found"/> with the work directory it created (null when there was none or it could not be told apart from another
    /// process's) and whether that was the reason. <paramref name="found"/> is also called when <paramref name="operation"/> throws (Metal may
    /// have created the directory anyway); the exception is passed on afterwards.
    /// </summary>
    public static void Attribute(Action operation, Action<string?, bool> found)
    {
        if (Folder is not { } folder)
        {
            operation();
            found(null, false);
            return;
        }

        lock (s_lock)
        {
            var before = Listing(folder);
            try
            {
                operation();
            }
            finally
            {
                string? created = null;
                bool ambiguous = false;
                var after = Listing(folder);
                if (!ReferenceEquals(after, before))
                {
                    foreach (string directory in after.Names)
                    {
                        if (!before.Names.Contains(directory))
                        {
                            if (created is not null)
                            {
                                ambiguous = true;
                                created = null;
                                break;
                            }

                            created = directory;
                        }
                    }
                }

                found(created is null ? null : Path.Combine(folder, created), ambiguous);
            }
        }
    }

    /// <summary>Deletes a work directory found by <see cref="Attribute"/>; whether it is gone. Never throws.</summary>
    public static bool Delete(string directory)
    {
        try
        {
            Directory.Delete(directory, recursive: true);
            return true;
        }
        catch (DirectoryNotFoundException)
        {
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>
    /// The folder's <c>gpuarchiver-*</c> entries; listed again only when the folder's modification time changed (most adds create nothing, and
    /// the folder may hold thousands of other processes' entries). Called under the lock.
    /// </summary>
    private static FolderListing Listing(string folder)
    {
        DateTime modified;
        try
        {
            modified = Directory.GetLastWriteTimeUtc(folder);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            modified = default;
        }

        if (s_listing is { } cached && cached.Modified == modified && modified != default)
        {
            return cached;
        }

        var names = new HashSet<string>(StringComparer.Ordinal);
        try
        {
            foreach (string path in Directory.EnumerateDirectories(folder, "gpuarchiver-*"))
            {
                names.Add(Path.GetFileName(path));
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Not created yet (the first archive of this program creates it).
        }

        s_listing = new FolderListing(modified, names);
        return s_listing;
    }

    private static string? ResolveFolder()
    {
        if (!OperatingSystem.IsMacOS() || LibSystem.ConfString(LibSystem.DarwinUserCacheDir) is not { Length: > 0 } cache)
        {
            return null;
        }

        string? bundleId;
        using (AutoreleasePool.Push())
        {
            nint bundle = ObjCRuntime.Send(ObjCRuntime.GetClass("NSBundle"), Selectors.MainBundle);
            bundleId = bundle == 0 ? null : Foundation.ToManaged(ObjCRuntime.Send(bundle, Selectors.BundleIdentifier));
        }

        return string.IsNullOrEmpty(bundleId)
            ? Path.Combine(cache, "com.apple.gpuarchiver")
            : Path.Combine(cache, bundleId, "com.apple.gpuarchiver");
    }
}
