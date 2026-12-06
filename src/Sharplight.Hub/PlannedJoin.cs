using Sharplight.Hub.Catalog;

namespace Sharplight.Hub;

/// <summary>
/// A file a catalog install joins from downloaded parts (<see cref="CatalogFileJoin"/>): the later parts are appended to the first,
/// which is then renamed to <see cref="Into"/>, and the parts are deleted. Peak extra disk is the size of the later parts. Every step
/// can be interrupted: <see cref="Resume"/> cuts a half-appended first part back to its own size, and a finished <see cref="Into"/>
/// (it only appears through the final rename) makes the parts unnecessary.
/// </summary>
/// <param name="Into">The joined file's local path.</param>
/// <param name="Parts">The parts' local paths and sizes, in byte order.</param>
internal sealed record PlannedJoin(string Into, IReadOnlyList<(string Path, long Size)> Parts)
{
    /// <summary>The joined file's size: the sum of the parts.</summary>
    public long Size => Parts.Sum(part => part.Size);

    /// <summary>Whether <see cref="Into"/> exists with the joined size (the parts need not be downloaded again).</summary>
    public bool IsDone => File.Exists(Into) && new FileInfo(Into).Length == Size;

    /// <summary>The disk space the join still needs beyond the parts: the later parts' size while they are appended.</summary>
    public long ExtraBytes => IsDone ? 0 : Parts.Skip(1).Sum(part => part.Size);

    /// <summary>The joins of a catalog file set whose files are stored under <paramref name="directory"/>.</summary>
    public static IEnumerable<PlannedJoin> Of(CatalogFileSet set, string directory)
    {
        var sizes = set.Files.ToDictionary(file => file.Path, file => file.Size, StringComparer.Ordinal);
        return (set.Join ?? []).Select(join => new PlannedJoin(RepoPath.ToLocal(directory, join.Into),
            [.. join.Parts.Select(part => (RepoPath.ToLocal(directory, part), sizes.TryGetValue(part, out long size) ? size
                : throw new HubException($"Join '{join.Into}' names '{part}', which is not a file of {set.Repository}.")))]));
    }

    /// <summary>
    /// Repairs the state an interrupted join left before the parts are downloaded: a finished join drops leftover parts, a joined
    /// file of the wrong size is deleted, and a first part with appended bytes is cut back to its own size.
    /// </summary>
    public void Resume()
    {
        if (IsDone)
        {
            DeleteParts();
            return;
        }

        if (File.Exists(Into))
        {
            File.Delete(Into);
        }

        var (first, size) = Parts[0];
        if (File.Exists(first) && new FileInfo(first).Length > size)
        {
            using var stream = new FileStream(first, FileMode.Open, FileAccess.Write, FileShare.None);
            stream.SetLength(size);
        }
    }

    /// <summary>Joins the downloaded parts into <see cref="Into"/> (nothing to do when <see cref="IsDone"/>).</summary>
    /// <param name="cancellationToken">Cancels the copy; the next install resumes from the downloaded parts.</param>
    public async Task RunAsync(CancellationToken cancellationToken)
    {
        if (!IsDone)
        {
            var (first, size) = Parts[0];
            var output = new FileStream(first, FileMode.Open, FileAccess.Write, FileShare.None, 1 << 20, FileOptions.Asynchronous);
            await using (output.ConfigureAwait(false))
            {
                output.SetLength(size);
                output.Seek(size, SeekOrigin.Begin);
                foreach (var (path, _) in Parts.Skip(1))
                {
                    var input = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, FileOptions.Asynchronous | FileOptions.SequentialScan);
                    await using (input.ConfigureAwait(false))
                    {
                        await input.CopyToAsync(output, 1 << 22, cancellationToken).ConfigureAwait(false);
                    }
                }

                if (output.Length != Size)
                {
                    throw new HubException($"Joining {Path.GetFileName(Into)} gave {output.Length} bytes instead of {Size}.");
                }

                output.Flush(flushToDisk: true);
            }

            File.Move(first, Into, overwrite: true);
        }

        DeleteParts();
    }

    private void DeleteParts()
    {
        foreach (var (path, _) in Parts.Where(part => File.Exists(part.Path)))
        {
            File.Delete(path);
        }
    }
}
