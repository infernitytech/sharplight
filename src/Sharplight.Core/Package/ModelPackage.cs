using System.Buffers;
using System.Buffers.Binary;
using System.Text;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Package;

/// <summary>
/// Sharplight's native single-file model format (<c>.slm</c>): a built model (Sharplight IR graphs, states, properties, tokenizer
/// metadata, weights) from any source format, plus any number of optional precompiled artifact sets (device code and driver
/// binaries for any providers). Built to be memory mapped: weights are stored contiguously at 64 KiB-aligned offsets and read in
/// place, artifacts are served straight from the mapping.
/// </summary>
/// <remarks>
/// <para>Layout (little endian):</para>
/// <code>
/// header   (64 B)  magic "SHARPLM\0", u32 version, u32 header size, u64 section-table offset, u32 section count
/// sections         DEFN (Sharplight IR), DESC (model description JSON, optional), BILD (build record, optional), WIDX (weight index), WDAT (weight bytes),
///                  WLAY / WACT / WCBK (facts and codebook forms of weights, optional), ATCH (one per attachment, optional), ARTS (one per artifact set)
/// table            per section: u32 kind, u32 name length, u64 offset, u64 length, UTF-8 name
/// </code>
/// <para>An artifact set is a descriptor (string → string: provider, tier, kind and provider-defined keys, see
/// <see cref="ArtifactDescriptorKeys"/>) plus entries (key → bytes). Loading consults the sets that match a device's
/// <see cref="IComputeDevice.ArtifactTargets"/> and skips the others, so a package may carry code for several device profiles and
/// binaries for several device/driver pairs, or none at all.</para>
/// <para>The section table is written last, so sets compiled later (another GPU, a newer driver) are appended with
/// <see cref="PackageTools.AddArtifacts"/> without rewriting the weights; superseded sets become dead space that <see cref="PackageTools.Compact"/>
/// removes. The model part of version 1 files stays readable; their kernel sets (KSET sections) are skipped like an unknown section kind and
/// dropped by the next rewrite (they only held recompilable kernels).
/// Version 3 stores the IR in DEFN layout 2 (section name <c>ir.2</c>: control-flow subgraphs and data-dependent symbols); a DEFN
/// section with an empty name has the layout of versions 1 and 2.</para>
/// <para>Weights are stored in their canonical source types (layout transforms a device needs are cheap and applied during
/// upload), so one file serves every device; only artifact sets are device specific. <see cref="Inspect"/> reads a
/// package's structure without loading it; <see cref="PackageTools"/> converts, edits and precompiles packages.</para>
/// </remarks>
public static class ModelPackage
{
    /// <summary>File extension of model packages, including the dot.</summary>
    public const string Extension = ".slm";
    /// <summary>Format version written by <see cref="Save"/> and every other write; versions 1 to this one can be opened.</summary>
    public const int Version = 3;
    internal static ReadOnlySpan<byte> Magic => "SHARPLM\0"u8;
    internal const int HeaderSize = 64;
    internal const long WeightAlignment = 64 * 1024;
    /// <summary>Name of the DESC section.</summary>
    internal const string DescriptionSectionName = "model.json";

    /// <summary>
    /// Writes a built model (<paramref name="definition"/>: all graphs, states, properties, tokenizer metadata and
    /// every weight the graphs use) and the precompiled artifact sets <paramref name="artifacts"/> (e.g. from
    /// <c>TaskModel.Artifacts.Export()</c>) to a new package file. Works for any source format (GGUF, Hugging Face,
    /// ONNX, ...): loading a package needs neither the original importer nor an architecture adapter.
    /// </summary>
    /// <param name="path">Destination file; written through a temporary file, so an existing file is replaced atomically.</param>
    /// <param name="definition">The built model; its weights are read and copied into the package.</param>
    /// <param name="artifacts">Artifact sets to store; may be empty (sets without entries are skipped).</param>
    /// <param name="progress">Receives the weight copy progress, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels between weights; the destination is left as it was.</param>
    /// <exception cref="IOException">The destination is the package the definition's weights are read from.</exception>
    /// <exception cref="InvalidDataException">Two weights share a name, or a weight has a symbolic shape or a source of the wrong size.</exception>
    public static void Save(string path, ModelDefinition definition, IEnumerable<ArtifactSet> artifacts, IProgress<PackageProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (definition.OwnedResources.OfType<PackageFile>().Any(f => Path.GetFullPath(f.Path) == Path.GetFullPath(path)))
        {
            throw new IOException($"Cannot overwrite the package being read ({path}); use PackageTools.AddArtifacts to store new artifact sets.");
        }

        WriteReplacing(path, fs =>
        {
            fs.Write(new byte[HeaderSize]);
            var sections = new List<PackageSection>();

            sections.Add(PackageWriter.WriteSection(fs, PackageSectionKind.Definition, DefinitionCodec.SectionName, w => DefinitionCodec.Write(w, definition)));
            if (definition.Description is { } description)
            {
                description.Validate(definition);
                sections.Add(PackageWriter.WriteSection(fs, PackageSectionKind.Description, DescriptionSectionName,
                    w => w.Write(Encoding.UTF8.GetBytes(description.ToJson()))));
            }

            if (definition.BuildRecord is { } buildRecord)
            {
                sections.Add(PackageWriter.WriteSection(fs, PackageSectionKind.BuildRecord, "", w => BuildRecordCodec.Write(w, buildRecord)));
            }

            // Every weight of the definition plus any the graphs reference beyond it (e.g. auxiliary files).
            var byName = new Dictionary<string, WeightInfo>(definition.Weights, StringComparer.Ordinal);
            foreach (var g in definition.Graphs.Values.SelectMany(DefinitionCodec.WithSubgraphs))
            {
                foreach (var v in g.Weights)
                {
                    if (byName.TryGetValue(v.Weight!.Name, out var known) ? !ReferenceEquals(known, v.Weight) && !SameWeight(known, v.Weight) : false)
                    {
                        throw new InvalidDataException($"Two different weights are named '{v.Weight.Name}'.");
                    }
                    else
                    {
                        byName.TryAdd(v.Weight.Name, v.Weight);
                    }
                }
            }
            // Merged weights ('a+b+c', #1214 / #1526) whose members are stored are views: the reader resolves them from the members.
            foreach (var name in byName.Keys.Where(n => n.Contains('+') && !definition.Weights.ContainsKey(n)).ToList())
            {
                if (Graph.Optimization.NarrowProductMerging.Resolve(name, m => m.Contains('+') ? null : byName.GetValueOrDefault(m)) is { } resolved
                    && SameLayout(resolved, byName[name]))
                {
                    byName.Remove(name);
                }
            }

            var codebooks = WeightCodebookCodec.Entries(byName.Values);
            foreach (var tensor in codebooks.SelectMany(w => w.Codebook!.Tensors))
            {
                if (byName.TryGetValue(tensor.Name, out var known) && !SameWeight(known, tensor))
                {
                    throw new InvalidDataException($"Two different weights are named '{tensor.Name}'.");
                }

                byName.TryAdd(tensor.Name, tensor);
            }

            // Weights decoded from their codebook form are stored as that form only.
            // Weight index needs the data offsets: lay the data out first, after the (sized) index.
            var weights = byName.Values.Where(w => !WeightCodebookCodec.IsDecoded(w)).OrderBy(w => w.Name, StringComparer.Ordinal).ToList();
            var described = byName.Values.OrderBy(w => w.Name, StringComparer.Ordinal).ToList();
            var index = new MemoryStream();
            long dataStart = 0;
            var offsets = new long[weights.Count];
            {
                // Index size does not depend on offset values, so write it once with zeros to measure.
                WeightIndexCodec.Write(new BinaryWriter(index, Encoding.UTF8, leaveOpen: true), weights, offsets);
                long indexOffset = PackageWriter.Align(fs.Position, PackageWriter.SectionAlignment);
                dataStart = PackageWriter.Align(indexOffset + index.Length, WeightAlignment);
                long pos = dataStart;
                for (int i = 0; i < weights.Count; i++)
                {
                    offsets[i] = pos;
                    pos = PackageWriter.Align(pos + weights[i].ByteSize, WeightAlignment);
                }
                index.SetLength(0);
                WeightIndexCodec.Write(new BinaryWriter(index, Encoding.UTF8, leaveOpen: true), weights, offsets);
                PackageWriter.Pad(fs, indexOffset);
                index.Position = 0;
                index.CopyTo(fs);
                sections.Add(new PackageSection(PackageSectionKind.WeightIndex, "", indexOffset, index.Length));
            }

            long total = weights.Sum(w => w.ByteSize);
            long written = 0;
            long nextLog = 0;
            var buf = ArrayPool<byte>.Shared.Rent(16 << 20);
            try
            {
                for (int i = 0; i < weights.Count; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    PackageWriter.Pad(fs, offsets[i]);
                    CopyWeight(weights[i], fs, buf);
                    written += weights[i].ByteSize;
                    if (progress is not null && written >= nextLog)
                    {
                        progress.Report(new PackageProgress($"  weights {written / 1e9:F1}/{total / 1e9:F1} GB") { Completed = written, Total = total });
                        nextLog += 4L << 30;
                    }
                }
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(buf);
            }
            // Without weights nothing was padded to dataStart: the (empty) data section starts where the index ends.
            long dataEnd = fs.Position;
            long dataOffset = weights.Count == 0 ? dataEnd : dataStart;
            sections.Add(new PackageSection(PackageSectionKind.WeightData, "", dataOffset, dataEnd - dataOffset));
            if (codebooks.Count > 0)
            {
                sections.Add(PackageWriter.WriteSection(fs, PackageSectionKind.WeightCodebooks, "", w => WeightCodebookCodec.Write(w, codebooks)));
            }

            if (WeightLayoutCodec.Applies(described))
            {
                sections.Add(PackageWriter.WriteSection(fs, PackageSectionKind.WeightLayout, "", w => WeightLayoutCodec.Write(w, described)));
            }

            if (WeightActivationCodec.Applies(described))
            {
                sections.Add(PackageWriter.WriteSection(fs, PackageSectionKind.WeightActivations, "", w => WeightActivationCodec.Write(w, described)));
            }

            sections.AddRange(WriteAttachments(fs, definition.Attachments));

            sections.AddRange(WriteArtifactSets(fs, artifacts));
            PackageWriter.WriteTable(fs, sections);
        });
    }

    /// <summary>
    /// Appends artifact sets to an existing package without rewriting anything else; a stored set with the same descriptor is
    /// replaced (its bytes become dead space, see <see cref="Compact"/>); retired sections (version 1 kernel sets) are dropped from the table. Safe while the package is open for reading in this or
    /// another process: existing bytes are never modified except the header's table pointer, which is switched last. The package
    /// is written as <see cref="Version"/> afterwards.
    /// </summary>
    /// <remarks>
    /// Crash-safe: the new sets and section table are appended and flushed to disk before the 64-byte header (within the first disk
    /// sector, written in one call) switches to the new table, so an interruption at any point leaves a package that opens with its old
    /// or its new content, never a mix. Bytes appended before an interruption are dead space; when the write fails with an exception the
    /// file is truncated back to its original length, so it is byte for byte what it was.
    /// </remarks>
    /// <param name="path">The existing package.</param>
    /// <param name="artifacts">Sets to store; sets without entries are skipped.</param>
    /// <returns>The ids (section names) of the stored sets.</returns>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    internal static IReadOnlyList<string> AddArtifacts(string path, IEnumerable<ArtifactSet> artifacts)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete);
        var (_, sections) = ReadHeader(fs);
        long originalLength = fs.Length;
        bool switched = false;
        try
        {
            var list = sections.ToList();
            fs.Seek(0, SeekOrigin.End);
            var added = WriteArtifactSets(fs, artifacts);
            list.RemoveAll(s => s.IsRetired || (s.IsArtifactSet && added.Any(a => a.Name == s.Name)));
            list.AddRange(added);
            PackageWriter.WriteTable(fs, list, () => switched = true);
            return [.. added.Select(a => a.Name)];
        }
        catch when (!switched)
        {
            // The header still points at the old table: drop everything appended, so the file is exactly what it was.
            fs.SetLength(originalLength);
            throw;
        }
    }

    /// <summary>
    /// Reads every artifact set of a package into memory, oldest first, e.g. to store them again with a converted model (<see cref="Save"/>).
    /// Sets this version cannot decode (<see cref="PackageInfo.UnreadableArtifactSets"/>) are left out.
    /// </summary>
    /// <param name="path">The existing package.</param>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    public static IReadOnlyList<ArtifactSet> ReadArtifactSets(string path) => ReadArtifactSets(path, null);

    /// <summary>
    /// Reads the artifact sets whose id (section name) <paramref name="include"/> selects, or every set when it is null, into memory,
    /// oldest first (<see cref="ReadArtifactSets(string)"/>).
    /// </summary>
    internal static IReadOnlyList<ArtifactSet> ReadArtifactSets(string path, Func<string, bool>? include)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        var (_, sections) = ReadHeader(fs);
        var reader = new BinaryReader(fs, Encoding.UTF8, leaveOpen: true);
        var sets = new List<ArtifactSet>();
        foreach (var section in sections.Where(s => s.IsArtifactSet && (include is null || include(s.Name))))
        {
            fs.Seek(section.Offset, SeekOrigin.Begin);
            // A set this version cannot decode cannot be stored again either: it is left behind, as loads skip it.
            if (!ArtifactSetCodec.TryReadDirectory(reader, section, out var directory, out _))
            {
                continue;
            }

            var set = new ArtifactSet(directory!.Descriptor);
            foreach (var (key, offset, length) in directory!.Entries)
            {
                var bytes = new byte[length];
                fs.Seek(offset, SeekOrigin.Begin);
                fs.ReadExactly(bytes);
                set.Put(key, bytes);
            }

            sets.Add(set);
        }

        return sets;
    }

    /// <summary>
    /// Removes artifact sets from a package by rewriting only its section table; the removed bytes become dead space (see
    /// <see cref="Compact"/>). Safe while the package is open for reading.
    /// </summary>
    /// <param name="path">The existing package.</param>
    /// <param name="provider">Only sets of this provider, or <see langword="null"/> for every provider.</param>
    /// <param name="tier">Only sets of this tier (<see cref="ArtifactTiers"/>), or <see langword="null"/> for every tier.</param>
    /// <returns>The number of sets removed.</returns>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    internal static int Strip(string path, string? provider = null, string? tier = null)
        => RemoveArtifactSets(path, (_, descriptor) => (provider is null || ArtifactDescriptor.Get(descriptor, ArtifactDescriptorKeys.Provider) == provider)
            && (tier is null || ArtifactDescriptor.Get(descriptor, ArtifactDescriptorKeys.Tier) == tier));

    /// <summary>
    /// Removes the artifact sets <paramref name="remove"/> selects by rewriting only the section table, like <see cref="Strip"/>; e.g. the
    /// stale sets of <see cref="ArtifactCompatibility.StaleModelSets"/> (<c>sharplight-convert prune</c>).
    /// </summary>
    /// <param name="path">The existing package.</param>
    /// <param name="remove">Gets a set's id (section name, <see cref="ArtifactSetInfo.Id"/>) and descriptor (for a set this version cannot decode,
    /// what its id names: <see cref="UnreadableArtifactSetInfo.Descriptor"/>); true removes it.</param>
    /// <returns>The number of sets removed.</returns>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    internal static int RemoveArtifactSets(string path, Func<string, IReadOnlyDictionary<string, string>, bool> remove)
    {
        ArgumentNullException.ThrowIfNull(remove);
        using var fs = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete);
        var (_, sections) = ReadHeader(fs);
        var reader = new BinaryReader(fs, Encoding.UTF8, leaveOpen: true);
        var removed = new HashSet<PackageSection>();
        foreach (var section in sections.Where(s => s.IsArtifactSet))
        {
            fs.Seek(section.Offset, SeekOrigin.Begin);
            // Sets this version cannot decode are selected by what their id names (provider, tier, kind).
            var descriptor = ArtifactSetCodec.TryReadDirectory(reader, section, out var directory, out _)
                ? directory!.Descriptor
                : ArtifactSetCodec.DescriptorFromId(section);
            if (remove(section.Name, descriptor))
            {
                removed.Add(section);
            }
        }

        if (removed.Count > 0)
        {
            PackageWriter.WriteTable(fs, [.. sections.Where(s => !removed.Contains(s) && !s.IsRetired)]);
        }

        return removed.Count;
    }

    /// <summary>
    /// Checks a package's artifact sets (and the device's artifact store) against an opened device without reading entries: which sets it
    /// uses, which are stale and why, and what a load would compile (<see cref="ArtifactCompatibility"/>).
    /// </summary>
    /// <param name="path">The package.</param>
    /// <param name="device">An opened device.</param>
    /// <param name="includeStore">Whether to check the device's artifact store too.</param>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    public static ArtifactCompatibilityReport CheckArtifacts(string path, IComputeDevice device, bool includeStore = true)
        => ArtifactCompatibility.Check(device, Inspect(path).ArtifactSets.Select(s => s.Descriptor), includeStore);

    /// <summary>
    /// Describes a package without loading it: the definition, weight index, attachments and artifact directories, but no weight bytes and
    /// no artifact entry bytes. For viewers and tools (<c>sharplight-convert info</c>, Studio's inspector). The file layout (header and
    /// section table) is not part of the result; its format is documented in docs/model-format.md.
    /// </summary>
    /// <param name="path">A package file (version 1 to <see cref="Version"/>).</param>
    /// <returns>A snapshot of the package; the file is closed again.</returns>
    /// <exception cref="InvalidDataException">The file is not a supported package or is damaged.</exception>
    public static PackageInfo Inspect(string path) => PackageStructureReader.Read(path);

    /// <summary>
    /// The kind tags of every section kind the format defines, in kind-number order: <c>DEFN</c>, <c>WIDX</c>, <c>WDAT</c>,
    /// <c>ARTS</c>, <c>DESC</c>, <c>ATCH</c>, <c>WLAY</c>, <c>WACT</c>, <c>WCBK</c> and <c>BILD</c>. A <see cref="PackageSectionInfo.Kind"/> that is not in this list is a section of a
    /// newer format version or a retired one (version 1 kernel sets, kind 4), shown as its number, which readers skip.
    /// </summary>
    internal static IReadOnlyList<string> SectionKinds { get; } =
        [.. Enum.GetValues<PackageSectionKind>().Where(kind => kind != PackageSectionKind.RetiredKernelSet).Select(kind => new PackageSection(kind, "", 0, 0).Tag)];


    /// <summary>
    /// Rewrites a package without dead space (superseded or stripped artifact sets, retired sections, old section tables). The model part (definition,
    /// weight index and weights) is copied byte for byte, so weight offsets do not change; live artifact sets are packed after it.
    /// The file is replaced atomically; readers that have it open keep reading the old file.
    /// </summary>
    /// <param name="path">The existing package.</param>
    /// <param name="cancellationToken">Cancels between sections; the file is left as it was.</param>
    /// <returns>The number of bytes the file shrank by.</returns>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    internal static long Compact(string path, CancellationToken cancellationToken)
    {
        long before = new FileInfo(path).Length;
        using (var source = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
        {
            var (_, all) = ReadHeader(source);
            IReadOnlyList<PackageSection> sections = [.. all.Where(s => !s.IsRetired)];
            long modelEnd = sections.Where(s => !s.IsArtifactSet).Select(s => s.Offset + s.Length).DefaultIfEmpty(HeaderSize).Max();
            WriteReplacing(path, fs =>
            {
                Copy(source, 0, modelEnd, fs);
                var compacted = new List<PackageSection>(sections.Count);
                foreach (var s in sections)
                {
                    if (s.Offset + s.Length <= modelEnd)
                    {
                        compacted.Add(s);
                        continue;
                    }

                    // Artifact sections only hold section-relative offsets, so they move as a block.
                    cancellationToken.ThrowIfCancellationRequested();
                    compacted.Add(PackageWriter.WriteSection(fs, s.Kind, s.Name, w =>
                    {
                        w.Flush();
                        Copy(source, s.Offset, s.Length, fs);
                    }));
                }

                PackageWriter.WriteTable(fs, compacted);
            });
        }

        return before - new FileInfo(path).Length;
    }

    /// <summary>Writes <paramref name="path"/> through a temporary file that replaces it only when <paramref name="write"/> succeeded.</summary>
    private static void WriteReplacing(string path, Action<FileStream> write)
    {
        var tmp = path + ".tmp";
        try
        {
            using (var fs = new FileStream(tmp, FileMode.Create, FileAccess.ReadWrite, FileShare.None, 1 << 20))
            {
                write(fs);
            }
            File.Move(tmp, path, overwrite: true);
        }
        catch
        {
            try
            {
                File.Delete(tmp);
            }
            catch (Exception)
            {
                // Best effort: the original failure is the one worth reporting.
            }

            throw;
        }
    }

    private static void Copy(FileStream source, long offset, long length, Stream destination)
    {
        var buffer = ArrayPool<byte>.Shared.Rent(16 << 20);
        try
        {
            source.Seek(offset, SeekOrigin.Begin);
            for (long done = 0; done < length;)
            {
                int n = source.Read(buffer, 0, (int)Math.Min(buffer.Length, length - done));
                if (n == 0)
                {
                    throw new InvalidDataException("Package section lies outside the file.");
                }

                destination.Write(buffer, 0, n);
                done += n;
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    /// <summary>Writes each attachment as an ATCH section at a 64 KiB-aligned offset, so it can be read in place from the mapping.</summary>
    private static List<PackageSection> WriteAttachments(FileStream fs, IReadOnlyDictionary<string, IWeightSource> attachments)
    {
        var written = new List<PackageSection>(attachments.Count);
        if (attachments.Count == 0)
        {
            return written;
        }

        var buf = new byte[1 << 20];
        foreach (var (name, source) in attachments.OrderBy(a => a.Key, StringComparer.Ordinal))
        {
            if (string.IsNullOrEmpty(name))
            {
                throw new InvalidDataException("Attachment names must not be empty.");
            }

            long start = PackageWriter.Align(fs.Position, WeightAlignment);
            PackageWriter.Pad(fs, start);
            CopySource(source, source.ByteLength, fs, buf);
            written.Add(new PackageSection(PackageSectionKind.Attachment, name, start, source.ByteLength));
        }

        return written;
    }

    private static List<PackageSection> WriteArtifactSets(FileStream fs, IEnumerable<ArtifactSet> artifacts)
    {
        var written = new List<PackageSection>();
        foreach (var set in artifacts.Where(a => a.Entries.Count > 0))
        {
            var section = ArtifactSetCodec.Write(fs, set);
            written.RemoveAll(s => s.Name == section.Name);
            written.Add(section);
        }

        return written;
    }

    // ---- writing ---------------------------------------------------------------------------------------

    /// <summary>Whether two weights have the same type, shape and storage layout (so one can stand for the other).</summary>
    private static bool SameLayout(WeightInfo a, WeightInfo b)
        => a.Type == b.Type && a.Shape.Equals(b.Shape) && a.ScaleRowBlock == b.ScaleRowBlock && a.Codebook is null && b.Codebook is null
           && (ReferenceEquals(a.InputOrder, b.InputOrder) || (a.InputOrder is not null && b.InputOrder is not null && a.InputOrder.AsSpan().SequenceEqual(b.InputOrder)));

    private static bool SameWeight(WeightInfo a, WeightInfo b) => ReferenceEquals(a.Source, b.Source) && a.Type == b.Type && a.Shape.Equals(b.Shape);

    private static void CopyWeight(WeightInfo w, FileStream fs, byte[] buf)
    {
        long size = w.ByteSize;
        if (w.Source.ByteLength < size)
        {
            throw new InvalidDataException($"Weight {w.Name}: source has {w.Source.ByteLength} bytes, expected {size}.");
        }

        CopySource(w.Source, size, fs, buf);

        // A derived weight (dequantized, repacked, fused) is not needed again: drop it so a conversion holds one at a time.
        w.Source.Release();
    }

    private static unsafe void CopySource(IWeightSource source, long size, FileStream fs, byte[] buf)
    {
        nint ptr = source.TryGetPointer();
        for (long done = 0; done < size;)
        {
            int n = (int)Math.Min(buf.Length, size - done);
            if (ptr != 0)
            {
                fs.Write(new ReadOnlySpan<byte>((byte*)ptr + done, n));
            }
            else
            {
                source.Read(done, buf.AsSpan(0, n));
                fs.Write(buf, 0, n);
            }
            done += n;
        }
    }

    // ---- reading ---------------------------------------------------------------------------------------

    internal static (int Version, IReadOnlyList<PackageSection> Sections) ReadHeader(Stream s)
    {
        Span<byte> h = stackalloc byte[HeaderSize];
        s.Seek(0, SeekOrigin.Begin);
        s.ReadExactly(h);
        if (!h[..8].SequenceEqual(Magic))
        {
            throw new InvalidDataException("Not a Sharplight package (bad magic).");
        }

        int version = BinaryPrimitives.ReadInt32LittleEndian(h[8..]);
        if (version < 1 || version > Version)
        {
            throw new InvalidDataException($"Unsupported Sharplight package version {version} (supported: 1 to {Version}).");
        }

        long table = BinaryPrimitives.ReadInt64LittleEndian(h[16..]);
        int count = BinaryPrimitives.ReadInt32LittleEndian(h[24..]);
        s.Seek(table, SeekOrigin.Begin);
        var r = new BinaryReader(s, Encoding.UTF8, leaveOpen: true);
        var sections = new List<PackageSection>(count);
        for (int i = 0; i < count; i++)
        {
            var kind = (PackageSectionKind)r.ReadUInt32();
            int nameLen = r.ReadInt32();
            long off = r.ReadInt64();
            long len = r.ReadInt64();
            sections.Add(new PackageSection(kind, Encoding.UTF8.GetString(r.ReadBytes(nameLen)), off, len));
        }
        return (version, sections);
    }

    /// <summary>True when <paramref name="path"/> is a file starting with the package magic.</summary>
    public static bool IsPackage(string path)
    {
        if (!File.Exists(path))
        {
            return false;
        }

        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            Span<byte> m = stackalloc byte[8];
            return fs.Read(m) == 8 && m.SequenceEqual(Magic);
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }
}
