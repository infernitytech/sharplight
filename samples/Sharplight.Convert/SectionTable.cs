using System.Buffers.Binary;
using System.Globalization;
using System.Text;

namespace Sharplight.Convert;

/// <summary>
/// The section table of a package for <c>info</c>, read with the format of docs/model-format.md: a 64-byte header (magic
/// <c>SHARPLM\0</c>, u32 version, u32 header size, u64 table offset, u32 section count) and table entries (u32 kind, u32 name length,
/// u64 offset, u64 length, UTF-8 name). <c>ModelPackage.Inspect</c> describes the model, not the file layout.
/// </summary>
internal static class SectionTable
{
    private const int HeaderSize = 64;
    private const int EntryBytes = 24;

    private static readonly string?[] s_tags = [null, "DEFN", "WIDX", "WDAT", null, "ARTS", "DESC", "ATCH", "WLAY", "WACT", "WCBK", "BILD"];

    /// <summary>Reads the section table in file-table order.</summary>
    /// <exception cref="InvalidDataException">The file is not a package or its table is damaged.</exception>
    public static IReadOnlyList<SectionEntry> Read(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        long fileSize = fs.Length;
        if (fileSize < HeaderSize)
        {
            throw new InvalidDataException("Not a Sharplight package (shorter than its header).");
        }

        Span<byte> header = stackalloc byte[HeaderSize];
        fs.ReadExactly(header);
        if (!header[..8].SequenceEqual("SHARPLM\0"u8))
        {
            throw new InvalidDataException("Not a Sharplight package (bad magic).");
        }

        long tableOffset = BinaryPrimitives.ReadInt64LittleEndian(header[16..]);
        int count = BinaryPrimitives.ReadInt32LittleEndian(header[24..]);
        if (tableOffset < HeaderSize || tableOffset > fileSize || count < 0 || count > (fileSize - tableOffset) / EntryBytes)
        {
            throw new InvalidDataException("The section table lies outside the file.");
        }

        fs.Seek(tableOffset, SeekOrigin.Begin);
        using var reader = new BinaryReader(fs, Encoding.UTF8, leaveOpen: true);
        var sections = new List<SectionEntry>(count);
        for (int i = 0; i < count; i++)
        {
            uint kind = reader.ReadUInt32();
            int nameLength = reader.ReadInt32();
            long offset = reader.ReadInt64();
            long length = reader.ReadInt64();
            if (nameLength < 0 || nameLength > fileSize - fs.Position)
            {
                throw new InvalidDataException("A section name lies outside the file.");
            }

            string tag = kind < s_tags.Length && s_tags[kind] is { } known ? known : kind.ToString(CultureInfo.InvariantCulture);
            sections.Add(new SectionEntry(tag, Encoding.UTF8.GetString(reader.ReadBytes(nameLength)), offset, length));
        }

        return sections;
    }
}
