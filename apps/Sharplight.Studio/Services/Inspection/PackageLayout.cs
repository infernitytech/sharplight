using System.Buffers.Binary;
using System.Globalization;
using System.Text;

namespace Sharplight.Studio.Services.Inspection;

/// <summary>
/// The file layout of a package for the inspector's Sections tab: the header and the section table, read with the format of
/// docs/model-format.md (64-byte header: magic <c>SHARPLM\0</c>, u32 version, u32 header size, u64 table offset, u32 section count;
/// table entries: u32 kind, u32 name length, u64 offset, u64 length, UTF-8 name). The engine's <c>PackageInfo</c> describes the model,
/// not the layout.
/// </summary>
/// <param name="FileSize">File size in bytes.</param>
/// <param name="Version">Format version from the header.</param>
/// <param name="HeaderLength">Bytes of the header at offset 0.</param>
/// <param name="TableOffset">Absolute offset of the section table.</param>
/// <param name="TableLength">Length of the section table in bytes.</param>
/// <param name="Sections">The section table in file-table order.</param>
internal sealed record PackageLayout(long FileSize, int Version, int HeaderLength, long TableOffset, long TableLength, IReadOnlyList<PackageLayoutSection> Sections)
{
    /// <summary>Bytes of the header.</summary>
    public const int HeaderSize = 64;

    private const int EntryBytes = 24;

    private static readonly byte[] s_magic = "SHARPLM\0"u8.ToArray();

    /// <summary>Four-character tags of the section kinds, by kind number (index 0 and the retired kind 4 have none).</summary>
    private static readonly string?[] s_tags = [null, "DEFN", "WIDX", "WDAT", null, "ARTS", "DESC", "ATCH", "WLAY", "WACT", "WCBK", "BILD"];

    /// <summary>The tag of every section kind the format defines, in kind-number order.</summary>
    public static IReadOnlyList<string> KnownKinds { get; } = [.. s_tags.OfType<string>()];

    /// <summary>The section of an artifact set (ARTS, named by the set id), or null.</summary>
    public PackageLayoutSection? ArtifactSet(string id) => Sections.FirstOrDefault(s => s.Kind == "ARTS" && s.Name == id);

    /// <summary>Reads the header and section table of a package.</summary>
    /// <exception cref="InvalidDataException">The file is not a package or its table is damaged.</exception>
    /// <exception cref="IOException">The file cannot be read.</exception>
    public static PackageLayout Read(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        long fileSize = fs.Length;
        if (fileSize < HeaderSize)
        {
            throw new InvalidDataException("Not a Sharplight package (shorter than its header).");
        }

        Span<byte> header = stackalloc byte[HeaderSize];
        fs.ReadExactly(header);
        if (!header[..8].SequenceEqual(s_magic))
        {
            throw new InvalidDataException("Not a Sharplight package (bad magic).");
        }

        int version = BinaryPrimitives.ReadInt32LittleEndian(header[8..]);
        int headerLength = BinaryPrimitives.ReadInt32LittleEndian(header[12..]);
        long tableOffset = BinaryPrimitives.ReadInt64LittleEndian(header[16..]);
        int count = BinaryPrimitives.ReadInt32LittleEndian(header[24..]);
        if (tableOffset < HeaderSize || tableOffset > fileSize || count < 0 || count > (fileSize - tableOffset) / EntryBytes)
        {
            throw new InvalidDataException("The package's section table lies outside the file.");
        }

        fs.Seek(tableOffset, SeekOrigin.Begin);
        using var reader = new BinaryReader(fs, Encoding.UTF8, leaveOpen: true);
        var sections = new List<PackageLayoutSection>(count);
        for (int i = 0; i < count; i++)
        {
            uint kind = reader.ReadUInt32();
            int nameLength = reader.ReadInt32();
            long offset = reader.ReadInt64();
            long length = reader.ReadInt64();
            if (nameLength < 0 || nameLength > fileSize - fs.Position)
            {
                throw new InvalidDataException("A section name of the package lies outside the file.");
            }

            var name = Encoding.UTF8.GetString(reader.ReadBytes(nameLength));
            if (offset < 0 || length < 0 || offset > fileSize - length)
            {
                throw new InvalidDataException($"Package section {Tag(kind)} '{name}' lies outside the file.");
            }

            sections.Add(new PackageLayoutSection(Tag(kind), name, offset, length));
        }

        return new PackageLayout(fileSize, version, headerLength > 0 ? headerLength : HeaderSize, tableOffset, fs.Position - tableOffset, sections);
    }

    /// <summary>The tag of a kind number, or the number for kinds this version does not define (and the retired kind 4).</summary>
    public static string Tag(uint kind) => kind < s_tags.Length && s_tags[kind] is { } tag ? tag : kind.ToString(CultureInfo.InvariantCulture);
}
