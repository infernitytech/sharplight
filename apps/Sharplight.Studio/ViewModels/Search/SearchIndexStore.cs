using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace Sharplight.Studio.ViewModels.Search;

/// <summary>
/// The index of a folder as a compact binary file in the page's directory: header (model, passage settings, what the passages store), the
/// file fingerprints, then every passage with its position and its encoding in 16-bit floats: the embedding (dense), the (index, weight)
/// pairs (sparse) or the token vectors (late interaction). Version 3 adds a flags byte per passage (1: a rendered PDF page,
/// <see cref="IndexedChunk.IsPageImage"/>); version 2 files (without it) and version 1 files (dense, written before sparse and late-interaction indexes) still load. Written to a temporary file and moved into place, so an
/// interrupted write never damages the last good index.
/// </summary>
internal static class SearchIndexStore
{
    private const int Magic = 0x58534C53;   // "SLSX"
    private const int Version = 3;
    private const byte PageImageFlag = 1;

    /// <summary>Where the index of <paramref name="folder"/> lives in <paramref name="directory"/>.</summary>
    /// <param name="directory">The page's directory.</param>
    /// <param name="folder">The indexed folder.</param>
    public static string PathFor(string directory, string folder)
    {
        string full = Path.TrimEndingDirectorySeparator(Path.GetFullPath(folder));
        string name = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(full)))[..16].ToLowerInvariant();
        return Path.Combine(directory, "indexes", name + ".slsx");
    }

    /// <summary>Writes <paramref name="index"/> to <paramref name="path"/>.</summary>
    /// <param name="path">The index file.</param>
    /// <param name="index">The index.</param>
    public static void Save(string path, SearchIndex index)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        string temporary = path + ".tmp";
        using (var stream = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None))
        using (var writer = new BinaryWriter(stream, Encoding.UTF8))
        {
            int dimensions = index.Vectors switch
            {
                IndexVectors.MultiVector => index.TokenDimensions,
                IndexVectors.Sparse => 0,
                _ => index.Chunks.Count == 0 ? 0 : index.Chunks[0].Vector.Length,
            };
            writer.Write(Magic);
            writer.Write(Version);
            writer.Write((int)index.Vectors);
            writer.Write(index.Folder);
            writer.Write(index.ModelId);
            writer.Write(index.ChunkCharacters);
            writer.Write(index.OverlapCharacters);
            writer.Write(dimensions);
            writer.Write(index.Files.Count);
            var positions = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var file in index.Files)
            {
                positions[file.Path] = positions.Count;
                writer.Write(file.Path);
                writer.Write(file.Size);
                writer.Write(file.ModifiedTicks);
                writer.Write(file.Hash);
                writer.Write(file.Error);
            }

            writer.Write(index.Chunks.Count);
            foreach (var chunk in index.Chunks)
            {
                string relative = Path.GetRelativePath(index.Folder, chunk.File).Replace('\\', '/');
                writer.Write(positions.GetValueOrDefault(relative, -1));
                writer.Write(chunk.Start);
                writer.Write(chunk.Page);
                writer.Write(chunk.Line);
                writer.Write(chunk.Heading);
                writer.Write(chunk.Text);
                writer.Write(chunk.IsPageImage ? PageImageFlag : (byte)0);
                WriteVectors(writer, index.Vectors, chunk, dimensions);
            }
        }

        File.Move(temporary, path, overwrite: true);
    }

    /// <summary>Reads an index; null when the file is missing, damaged or of another version.</summary>
    /// <param name="path">The index file.</param>
    public static SearchIndex? Load(string path)
    {
        if (!File.Exists(path))
        {
            return null;
        }

        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            using var reader = new BinaryReader(stream, Encoding.UTF8);
            if (reader.ReadInt32() != Magic)
            {
                return null;
            }

            int version = reader.ReadInt32();
            if (version is not (1 or 2 or Version))
            {
                return null;
            }

            var vectors = version == 1 ? IndexVectors.Dense : (IndexVectors)reader.ReadInt32();
            if (!Enum.IsDefined(vectors))
            {
                return null;
            }

            string folder = reader.ReadString();
            string model = reader.ReadString();
            int chunkCharacters = reader.ReadInt32();
            int overlapCharacters = reader.ReadInt32();
            int dimensions = reader.ReadInt32();
            int fileCount = reader.ReadInt32();
            var files = new List<IndexedFile>(fileCount);
            for (int i = 0; i < fileCount; i++)
            {
                files.Add(new IndexedFile(reader.ReadString(), reader.ReadInt64(), reader.ReadInt64(), reader.ReadString(), reader.ReadString()));
            }

            int chunkCount = reader.ReadInt32();
            var chunks = new List<IndexedChunk>(chunkCount);
            for (int c = 0; c < chunkCount; c++)
            {
                int file = reader.ReadInt32();
                int start = reader.ReadInt32();
                int page = reader.ReadInt32();
                int line = reader.ReadInt32();
                string heading = reader.ReadString();
                string text = reader.ReadString();
                byte flags = version >= 3 ? reader.ReadByte() : (byte)0;
                var chunk = ReadVectors(reader, vectors, dimensions, new IndexedChunk("", start, text, [], page, line, heading) { IsPageImage = (flags & PageImageFlag) != 0 });
                if (file < 0 || file >= files.Count)
                {
                    return null;
                }

                chunks.Add(chunk with { File = Path.Combine(folder, files[file].Path.Replace('/', Path.DirectorySeparatorChar)) });
            }

            return new SearchIndex(folder, model, files.Count(file => file.Error.Length == 0), chunks)
            {
                Files = files,
                ChunkCharacters = chunkCharacters,
                OverlapCharacters = overlapCharacters,
                Vectors = vectors,
                TokenDimensions = vectors == IndexVectors.MultiVector ? dimensions : 0,
            };
        }
        catch (Exception failure) when (failure is IOException or EndOfStreamException or InvalidDataException or FormatException or UnauthorizedAccessException or ArgumentException or OverflowException)
        {
            return null;
        }
    }

    private static void WriteVectors(BinaryWriter writer, IndexVectors vectors, IndexedChunk chunk, int dimensions)
    {
        switch (vectors)
        {
            case IndexVectors.Sparse:
                var sparse = chunk.Sparse;
                writer.Write(sparse?.Count ?? 0);
                for (int i = 0; i < (sparse?.Count ?? 0); i++)
                {
                    writer.Write(sparse!.Indices.Span[i]);
                    writer.Write((Half)sparse.Values.Span[i]);
                }

                break;
            case IndexVectors.MultiVector:
                var tokens = chunk.Tokens ?? [];
                writer.Write(dimensions == 0 ? 0 : tokens.Length / dimensions);
                writer.Write(MemoryMarshal.AsBytes(tokens.AsSpan(0, dimensions == 0 ? 0 : tokens.Length / dimensions * dimensions)));

                break;
            default:
                for (int i = 0; i < dimensions; i++)
                {
                    writer.Write(i < chunk.Vector.Length ? (Half)chunk.Vector[i] : (Half)0);
                }

                break;
        }
    }

    private static IndexedChunk ReadVectors(BinaryReader reader, IndexVectors vectors, int dimensions, IndexedChunk chunk)
    {
        switch (vectors)
        {
            case IndexVectors.Sparse:
            {
                int count = reader.ReadInt32();
                var indices = new int[count];
                var values = new float[count];
                for (int i = 0; i < count; i++)
                {
                    indices[i] = reader.ReadInt32();
                    values[i] = (float)reader.ReadHalf();
                }

                return chunk with { Sparse = new Sharplight.Llm.Embeddings.SparseVector(indices, values) };
            }

            case IndexVectors.MultiVector:
            {
                int rows = reader.ReadInt32();
                var tokens = new Half[checked(rows * dimensions)];
                reader.ReadExactly(MemoryMarshal.AsBytes(tokens.AsSpan()));

                return chunk with { Tokens = tokens };
            }

            default:
            {
                var vector = new float[dimensions];
                for (int i = 0; i < dimensions; i++)
                {
                    vector[i] = (float)reader.ReadHalf();
                }

                return chunk with { Vector = SearchIndex.Normalize(vector) };
            }
        }
    }
}
