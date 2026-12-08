using System.Diagnostics;
using System.Security.Cryptography;
using Sharplight.Embeddings;
using Sharplight.Studio.Services.Documents;
using Sharplight.Studio.Services.Imaging;
using Sharplight.Studio.Services.Search;

namespace Sharplight.Studio.ViewModels.Search;

/// <summary>
/// Builds and updates the index of a folder. Files whose size and modification time match the previous index are kept; a file with another
/// time is hashed and encoded again only when its content changed; new files are added and files that are gone are dropped. Progress is
/// checkpointed, so a cancelled or crashed run resumes where it stopped: the next run finds the finished files unchanged. A model that encodes
/// page images (<see cref="ISearchEncoder.EncodesImages"/>) also indexes the image files, one vector set per file, and indexes PDFs by
/// their rendered pages (one vector set per page, <see cref="IndexedChunk.IsPageImage"/>) where PDFium is available
/// (<see cref="PdfPageRenderer"/>); without it PDFs are indexed by their text. Word-processing documents and presentations (DOCX, PPTX, ODT, ODP,
/// DOC, PPT, RTF) are indexed by their pages the same way where LibreOffice is installed too (<see cref="OfficePageConverter"/>, #2171): their
/// layout carries meaning their text loses. Formats the parser does not read (ODT, ODP, DOC, PPT, RTF) are only listed then; a conversion that
/// fails leaves a format the parser reads indexed by its text.
/// </summary>
/// <param name="parser">Reads the documents.</param>
internal sealed class SearchIndexer(IDocumentParser parser)
{
    /// <summary>The most documents one folder indexes.</summary>
    public const int MaxFiles = 5000;

    /// <summary>The most passages one document contributes.</summary>
    public const int MaxChunksPerFile = 4000;

    /// <summary>The largest image file indexed.</summary>
    public const long MaxImageBytes = 64L << 20;

    /// <summary>The most pages of one PDF (or converted document) indexed as images.</summary>
    public const int MaxPdfPages = 500;

    /// <summary>The largest document indexed only by its pages (a format the parser does not read, converted by LibreOffice).</summary>
    public const long MaxConvertedBytes = 256L << 20;

    /// <summary>The longest text of a rendered page kept as its passage (shown in the results, matched by keyword searches).</summary>
    public const int MaxPageTextCharacters = 4000;

    private const int BatchSize = 16;
    private const int CheckpointFiles = 25;
    private static readonly TimeSpan s_checkpointInterval = TimeSpan.FromSeconds(30);
    private static readonly TimeSpan s_cheapCheckpoint = TimeSpan.FromMilliseconds(250);
    private static readonly HashSet<string> s_skippedFolders = new(StringComparer.OrdinalIgnoreCase) { ".git", ".hg", ".svn", "node_modules" };

    /// <summary>Brings the index of <paramref name="folder"/> up to date.</summary>
    /// <param name="folder">The folder.</param>
    /// <param name="previous">The stored index of the folder, or null. It is reused only for the same model and passage settings.</param>
    /// <param name="modelId">The embedding model's id.</param>
    /// <param name="embedder">The embedding model.</param>
    /// <param name="documentPrompt">The embedder's prompt for documents, or null.</param>
    /// <param name="chunkCharacters">The passage length.</param>
    /// <param name="overlapCharacters">The passage overlap.</param>
    /// <param name="report">Progress (fraction or null, text).</param>
    /// <param name="checkpoint">Called with the index so far every few files and when the run is cancelled; may store it.</param>
    /// <param name="cancellationToken">Cancels the run (after a last checkpoint).</param>
    public Task<IndexUpdate> UpdateAsync(string folder, SearchIndex? previous, string modelId, ITextEmbedder embedder, string? documentPrompt,
        int chunkCharacters, int overlapCharacters, Action<double?, string> report, Action<SearchIndex>? checkpoint, CancellationToken cancellationToken)
        => UpdateAsync(folder, previous, modelId, new DenseSearchEncoder(embedder, documentPrompt, null), chunkCharacters, overlapCharacters, report, checkpoint, cancellationToken);

    /// <summary>Brings the index of <paramref name="folder"/> up to date with a dense, sparse or late-interaction model.</summary>
    /// <param name="folder">The folder.</param>
    /// <param name="previous">The stored index of the folder, or null. It is reused only for the same model, vectors and passage settings.</param>
    /// <param name="modelId">The model's id.</param>
    /// <param name="encoder">Encodes the passages.</param>
    /// <param name="chunkCharacters">The passage length.</param>
    /// <param name="overlapCharacters">The passage overlap.</param>
    /// <param name="report">Progress (fraction or null, text).</param>
    /// <param name="checkpoint">Called with the index so far every few files and when the run is cancelled; may store it.</param>
    /// <param name="cancellationToken">Cancels the run (after a last checkpoint).</param>
    public async Task<IndexUpdate> UpdateAsync(string folder, SearchIndex? previous, string modelId, ISearchEncoder encoder,
        int chunkCharacters, int overlapCharacters, Action<double?, string> report, Action<SearchIndex>? checkpoint, CancellationToken cancellationToken)
    {
        folder = Path.TrimEndingDirectorySeparator(Path.GetFullPath(folder));
        bool reusable = previous is not null && previous.ModelId == modelId && previous.Vectors == encoder.Vectors
            && previous.ChunkCharacters == chunkCharacters && previous.OverlapCharacters == overlapCharacters;
        var state = new Dictionary<string, (IndexedFile File, List<IndexedChunk> Chunks)>(StringComparer.Ordinal);
        if (reusable)
        {
            foreach (var file in previous!.Files)
            {
                state[file.Path] = (file, []);
            }

            foreach (var chunk in previous.Chunks)
            {
                if (state.TryGetValue(Relative(folder, chunk.File), out var entry))
                {
                    entry.Chunks.Add(chunk);
                }
            }
        }

        report(null, "Listing documents");
        var disk = await Task.Run(() => List(folder, encoder.EncodesImages), cancellationToken).ConfigureAwait(false);
        var present = disk.Select(entry => entry.Relative).ToHashSet(StringComparer.Ordinal);
        int removed = 0;
        foreach (string gone in state.Keys.Where(path => !present.Contains(path)).ToList())
        {
            state.Remove(gone);
            removed++;
        }

        int added = 0, changed = 0, unchanged = 0, failed = 0, sinceCheckpoint = 0;
        var clock = Stopwatch.StartNew();
        TimeSpan lastCheckpoint = TimeSpan.Zero, checkpointCost = TimeSpan.Zero;
        try
        {
            for (int i = 0; i < disk.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                double fraction = (double)i / Math.Max(1, disk.Count);
                string counter = $"{i + 1} of {disk.Count} documents";
                report(fraction, counter);
                var (path, relative, info) = disk[i];
                bool known = state.TryGetValue(relative, out var old);

                // A PDF or document indexed by its text before (an older index, or PDFium / LibreOffice was missing then) is rendered now.
                bool stale = known && old.File.Error.Length == 0 && WantsPageImages(encoder, path) && !old.Chunks.Any(chunk => chunk.IsPageImage);
                if (known && !stale && old.File.Size == info.Length && old.File.ModifiedTicks == info.LastWriteTimeUtc.Ticks)
                {
                    unchanged++;
                    continue;
                }

                var outcome = await IndexFileAsync(path, relative, info, known && !stale ? old : null, encoder, chunkCharacters, overlapCharacters,
                    (page, pages) => report(fraction, $"{counter}, page {page} of {pages}"), cancellationToken).ConfigureAwait(false);
                state[relative] = (outcome.File, outcome.Chunks);
                if (outcome.File.Error.Length > 0)
                {
                    failed++;
                }

                if (!known)
                {
                    added++;
                }
                else if (outcome.Reembedded || stale)
                {
                    changed++;
                }
                else
                {
                    unchanged++;
                }

                sinceCheckpoint++;

                // A checkpoint writes the whole index (page images: gigabytes for thousands), so an expensive one waits ten times its cost.
                var since = clock.Elapsed - lastCheckpoint;
                if (checkpoint is not null && (sinceCheckpoint >= CheckpointFiles || since > s_checkpointInterval)
                    && (checkpointCost < s_cheapCheckpoint || since > 10 * checkpointCost))
                {
                    var started = clock.Elapsed;
                    checkpoint(Build(folder, modelId, encoder, chunkCharacters, overlapCharacters, state));
                    sinceCheckpoint = 0;
                    lastCheckpoint = clock.Elapsed;
                    checkpointCost = lastCheckpoint - started;
                }
            }
        }
        catch (OperationCanceledException)
        {
            checkpoint?.Invoke(Build(folder, modelId, encoder, chunkCharacters, overlapCharacters, state));
            throw;
        }

        var index = Build(folder, modelId, encoder, chunkCharacters, overlapCharacters, state);
        return new IndexUpdate(index, added, changed, removed, unchanged, failed);
    }

    private static string Relative(string folder, string path) => Path.GetRelativePath(folder, path).Replace('\\', '/');

    private List<(string Path, string Relative, FileInfo Info)> List(string folder, bool images)
    {
        var options = new EnumerationOptions { RecurseSubdirectories = true, IgnoreInaccessible = true, AttributesToSkip = FileAttributes.System | FileAttributes.ReparsePoint };
        return [.. Directory.EnumerateFiles(folder, "*", options)
            .Where(path => parser.CanParse(path) || (images && (ImageFiles.IsImage(path) || (OfficePageConverter.IsConvertible(path) && DocumentPages.CanRender(path)))))
            .Select(path => (Path: path, Relative: Relative(folder, path)))
            .Where(entry => !entry.Relative.Split('/').SkipLast(1).Any(s_skippedFolders.Contains))
            .Order(Comparer<(string Path, string Relative)>.Create((a, b) => string.CompareOrdinal(a.Relative, b.Relative)))
            .Take(MaxFiles)
            .Select(entry => (entry.Path, entry.Relative, new FileInfo(entry.Path)))];
    }

    /// <summary>Whether <paramref name="path"/> is indexed by its rendered pages: a model that encodes page images, and a PDF with PDFium on this machine
    /// or a document or presentation with PDFium and LibreOffice (<see cref="DocumentPages.CanRender"/>).</summary>
    private static bool WantsPageImages(ISearchEncoder encoder, string path) => encoder.EncodesImages && DocumentPages.CanRender(path);

    private async Task<(IndexedFile File, List<IndexedChunk> Chunks, bool Reembedded)> IndexFileAsync(string path, string relative, FileInfo info, (IndexedFile File, List<IndexedChunk> Chunks)? old,
        ISearchEncoder encoder, int chunkCharacters, int overlapCharacters, Action<int, int> pageReport, CancellationToken cancellationToken)
    {
        long ticks = info.LastWriteTimeUtc.Ticks;
        bool isImage = encoder.EncodesImages && ImageFiles.IsImage(path);
        long maxBytes = isImage ? MaxImageBytes : parser.CanParse(path) ? parser.MaxBytes(path) : MaxConvertedBytes;
        if (info.Length > maxBytes)
        {
            return (new IndexedFile(relative, info.Length, ticks, "", $"Larger than {maxBytes >> 20} MB"), [], false);
        }

        try
        {
            string hash = await HashAsync(path, cancellationToken).ConfigureAwait(false);
            if (old is { } known && known.File.Hash == hash && known.File.Error.Length == 0)
            {
                return (known.File with { Size = info.Length, ModifiedTicks = ticks }, known.Chunks, false);
            }

            if (isImage)
            {
                var image = await Task.Run(() => ImageFiles.Read(path), cancellationToken).ConfigureAwait(false);
                var encoded = await encoder.EncodeImageAsync(image, cancellationToken).ConfigureAwait(false);
                var page = new IndexedChunk(path, 0, Path.GetFileName(path), encoded.Dense) { Sparse = encoded.Sparse, Tokens = encoded.Tokens is { } rows ? SearchIndex.ToHalf(rows) : null };
                return (new IndexedFile(relative, info.Length, ticks, hash), [page], true);
            }

            if (WantsPageImages(encoder, path))
            {
                string? pdf = null;
                try
                {
                    pdf = await DocumentPages.PdfAsync(path, cancellationToken).ConfigureAwait(false);
                }
                catch (Exception failure) when ((failure is IOException or InvalidDataException) && !PdfPageRenderer.IsPdf(path) && parser.CanParse(path))
                {
                    // LibreOffice cannot convert it: the parser still reads its text (below).
                }

                if (pdf is not null)
                {
                    var pages = await IndexPagesAsync(path, pdf, encoder, pageReport, cancellationToken).ConfigureAwait(false);
                    return (new IndexedFile(relative, info.Length, ticks, hash), pages, true);
                }
            }

            var sections = await Task.Run(() => parser.Parse(path, cancellationToken), cancellationToken).ConfigureAwait(false);
            var pieces = Cut(sections, chunkCharacters, overlapCharacters);
            var chunks = new List<IndexedChunk>(pieces.Count);
            for (int start = 0; start < pieces.Count; start += BatchSize)
            {
                var batch = pieces.Skip(start).Take(BatchSize).ToList();
                string[] texts = [.. batch.Select(piece => piece.Heading.Length > 0 && !piece.Text.StartsWith(piece.Heading, StringComparison.Ordinal) ? piece.Heading + "\n" + piece.Text : piece.Text)];
                var vectors = await encoder.EncodeDocumentsAsync(texts, cancellationToken).ConfigureAwait(false);
                for (int j = 0; j < batch.Count; j++)
                {
                    var vector = vectors[j];
                    chunks.Add(new IndexedChunk(path, batch[j].Start, batch[j].Text, vector.Dense, batch[j].Page, batch[j].Line, batch[j].Heading)
                    {
                        Sparse = vector.Sparse,
                        Tokens = vector.Tokens is { } tokens ? SearchIndex.ToHalf(tokens) : null,
                    });
                }
            }

            return (new IndexedFile(relative, info.Length, ticks, hash), chunks, true);
        }
        catch (Exception failure) when (failure is IOException or NotSupportedException or UnauthorizedAccessException or InvalidDataException)
        {
            return (new IndexedFile(relative, info.Length, ticks, "", failure.Message), [], false);
        }
    }

    /// <summary>Renders the pages of a PDF and encodes each as an image; a page's passage text is its extracted text, or the file name.</summary>
    /// <param name="path">The indexed file (a PDF, or a document converted to <paramref name="pdf"/>).</param>
    /// <param name="pdf">The PDF holding the file's pages.</param>
    /// <param name="encoder">The visual model.</param>
    /// <param name="pageReport">Progress (page, pages).</param>
    /// <param name="cancellationToken">Cancels the run.</param>
    private async Task<List<IndexedChunk>> IndexPagesAsync(string path, string pdf, ISearchEncoder encoder, Action<int, int> pageReport, CancellationToken cancellationToken)
    {
        var texts = await Task.Run(() => PageTexts(pdf, cancellationToken), cancellationToken).ConfigureAwait(false);
        using var document = await Task.Run(() => PdfPageRenderer.Open(pdf), cancellationToken).ConfigureAwait(false);
        int count = Math.Min(document.PageCount, MaxPdfPages);
        var chunks = new List<IndexedChunk>(count);
        for (int index = 0; index < count; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int page = index + 1;
            pageReport(page, count);
            var image = await Task.Run(() => document.Render(index), cancellationToken).ConfigureAwait(false);
            var encoded = await encoder.EncodeImageAsync(image, cancellationToken).ConfigureAwait(false);
            string text = texts.TryGetValue(page, out string? pageText) && pageText.Length > 0 ? pageText : Path.GetFileName(path);
            chunks.Add(new IndexedChunk(path, 0, text, encoded.Dense, page)
            {
                IsPageImage = true,
                Sparse = encoded.Sparse,
                Tokens = encoded.Tokens is { } rows ? SearchIndex.ToHalf(rows) : null,
            });
        }

        return chunks;
    }

    /// <summary>The extracted text of each page (1-based), capped; empty when the parser cannot read the file (scans are rendered anyway).</summary>
    private Dictionary<int, string> PageTexts(string path, CancellationToken cancellationToken)
    {
        try
        {
            return parser.Parse(path, cancellationToken)
                .Where(section => section.Page > 0)
                .GroupBy(section => section.Page)
                .ToDictionary(group => group.Key, group =>
                {
                    string text = string.Join("\n", group.Select(section => section.Text)).Trim();
                    return text.Length > MaxPageTextCharacters ? text[..MaxPageTextCharacters] : text;
                });
        }
        catch (Exception failure) when (failure is IOException or InvalidDataException or NotSupportedException or UnauthorizedAccessException)
        {
            return [];
        }
    }

    private static List<Piece> Cut(IReadOnlyList<DocumentSection> sections, int chunkCharacters, int overlapCharacters)
    {
        var pieces = new List<Piece>();
        foreach (var section in sections)
        {
            foreach (var chunk in TextChunker.Split(section.Text, chunkCharacters, overlapCharacters))
            {
                int line = section.Line > 0 ? section.Line + section.Text.AsSpan(0, Math.Min(chunk.Start, section.Text.Length)).Count('\n') : 0;
                pieces.Add(new Piece(chunk.Start, chunk.Text, section.Page, line, section.Heading));
                if (pieces.Count >= MaxChunksPerFile)
                {
                    return pieces;
                }
            }
        }

        return pieces;
    }

    private static async Task<string> HashAsync(string path, CancellationToken cancellationToken)
    {
        await using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 16, useAsync: true);
        return Convert.ToHexString(await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false)).ToLowerInvariant();
    }

    private static SearchIndex Build(string folder, string modelId, ISearchEncoder encoder, int chunkCharacters, int overlapCharacters, Dictionary<string, (IndexedFile File, List<IndexedChunk> Chunks)> state)
    {
        var ordered = state.OrderBy(pair => pair.Key, StringComparer.Ordinal).Select(pair => pair.Value).ToList();
        return new SearchIndex(folder, modelId, ordered.Count(entry => entry.File.Error.Length == 0), [.. ordered.SelectMany(entry => entry.Chunks)])
        {
            Files = [.. ordered.Select(entry => entry.File)],
            ChunkCharacters = chunkCharacters,
            OverlapCharacters = overlapCharacters,
            Vectors = encoder.Vectors,
            TokenDimensions = encoder.Vectors == IndexVectors.MultiVector ? encoder.Dimensions : 0,
        };
    }

    private sealed record Piece(int Start, string Text, int Page, int Line, string Heading);
}
