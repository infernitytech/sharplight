using System.Buffers.Binary;
using System.Globalization;
using System.Text;

namespace Sharplight.ThreeD;

/// <summary>
/// Writes a <see cref="Mesh3D"/> as binary PLY (vertices with normals and colours, triangles; readable back with <see cref="ReadPly(Stream)"/>), Wavefront OBJ
/// (with the common <c>v x y z r g b</c> vertex-colour extension) or binary glTF 2.0 (<c>.glb</c>: one mesh, triangles or points, <c>COLOR_0</c> when there are
/// colours), the formats 3D viewers and tools open.
/// </summary>
public static class MeshFiles
{
    private const uint GlbMagic = 0x46546C67;   // "glTF"
    private const uint JsonChunk = 0x4E4F534A;  // "JSON"
    private const uint BinChunk = 0x004E4942;   // "BIN\0"

    /// <summary>Writes <paramref name="mesh"/> as binary little-endian PLY.</summary>
    /// <param name="mesh">The mesh.</param>
    /// <param name="stream">Where to write.</param>
    public static void WritePly(Mesh3D mesh, Stream stream)
    {
        ArgumentNullException.ThrowIfNull(mesh);
        ArgumentNullException.ThrowIfNull(stream);
        var header = new StringBuilder();
        header.Append("ply\nformat binary_little_endian 1.0\ncomment written by Sharplight\n");
        header.Append(CultureInfo.InvariantCulture, $"element vertex {mesh.VertexCount}\nproperty float x\nproperty float y\nproperty float z\n");
        ReadOnlySpan<float> positions = mesh.Positions.Span;
        ReadOnlySpan<float> normals = mesh.Normals.Span;
        ReadOnlySpan<byte> colors = mesh.Colors.Span;
        ReadOnlySpan<int> indices = mesh.Indices.Span;
        if (!normals.IsEmpty)
        {
            header.Append("property float nx\nproperty float ny\nproperty float nz\n");
        }

        if (!colors.IsEmpty)
        {
            header.Append("property uchar red\nproperty uchar green\nproperty uchar blue\n");
        }

        header.Append(CultureInfo.InvariantCulture, $"element face {mesh.TriangleCount}\nproperty list uchar int vertex_indices\nend_header\n");
        stream.Write(Encoding.ASCII.GetBytes(header.ToString()));

        int stride = 12 + (normals.IsEmpty ? 0 : 12) + (colors.IsEmpty ? 0 : 3);
        var buffer = new byte[stride];
        for (int i = 0; i < mesh.VertexCount; i++)
        {
            int at = 0;
            for (int axis = 0; axis < 3; axis++, at += 4)
            {
                BinaryPrimitives.WriteSingleLittleEndian(buffer.AsSpan(at), positions[(3 * i) + axis]);
            }

            if (!normals.IsEmpty)
            {
                for (int axis = 0; axis < 3; axis++, at += 4)
                {
                    BinaryPrimitives.WriteSingleLittleEndian(buffer.AsSpan(at), normals[(3 * i) + axis]);
                }
            }

            if (!colors.IsEmpty)
            {
                buffer[at] = colors[3 * i];
                buffer[at + 1] = colors[(3 * i) + 1];
                buffer[at + 2] = colors[(3 * i) + 2];
            }

            stream.Write(buffer);
        }

        var face = new byte[13];
        face[0] = 3;
        for (int t = 0; t < mesh.TriangleCount; t++)
        {
            for (int corner = 0; corner < 3; corner++)
            {
                BinaryPrimitives.WriteInt32LittleEndian(face.AsSpan(1 + (4 * corner)), indices[(3 * t) + corner]);
            }

            stream.Write(face);
        }
    }

    /// <summary>
    /// Reads a PLY file (ASCII or binary little-endian): the vertex element's <c>x y z</c>, optional <c>nx ny nz</c> and <c>red green blue</c> (uchar), and the
    /// face element's index lists (polygons are fanned into triangles). Other properties and elements are skipped.
    /// </summary>
    /// <param name="stream">The file.</param>
    /// <exception cref="InvalidDataException">The file is not a PLY file this reader understands.</exception>
    public static Mesh3D ReadPly(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        var reader = new PlyReader(stream);
        return reader.Read();
    }

    /// <summary>Reads PLY bytes (see <see cref="ReadPly(Stream)"/>).</summary>
    /// <param name="bytes">The file's bytes.</param>
    public static Mesh3D ReadPly(byte[] bytes)
    {
        using var stream = new MemoryStream(bytes, writable: false);
        return ReadPly(stream);
    }

    /// <summary>Writes <paramref name="mesh"/> as Wavefront OBJ text (<c>.obj</c>) (vertex colours as <c>v x y z r g b</c> with 0-1 values, normals as <c>vn</c>).</summary>
    /// <param name="mesh">The mesh.</param>
    /// <param name="stream">Where to write (UTF-8 without byte-order mark; the stream stays open).</param>
    public static void WriteObj(Mesh3D mesh, Stream stream)
    {
        ArgumentNullException.ThrowIfNull(mesh);
        ArgumentNullException.ThrowIfNull(stream);
        using var writer = new StreamWriter(stream, new UTF8Encoding(false), 4096, leaveOpen: true);
        var culture = CultureInfo.InvariantCulture;
        writer.Write("# written by Sharplight\n");
        ReadOnlySpan<float> positions = mesh.Positions.Span;
        ReadOnlySpan<float> normals = mesh.Normals.Span;
        ReadOnlySpan<byte> colors = mesh.Colors.Span;
        ReadOnlySpan<int> indices = mesh.Indices.Span;
        for (int i = 0; i < mesh.VertexCount; i++)
        {
            string position = string.Create(culture, $"v {positions[3 * i]:R} {positions[(3 * i) + 1]:R} {positions[(3 * i) + 2]:R}");
            writer.Write(position);
            if (!colors.IsEmpty)
            {
                writer.Write(string.Create(culture, $" {colors[3 * i] / 255.0:0.####} {colors[(3 * i) + 1] / 255.0:0.####} {colors[(3 * i) + 2] / 255.0:0.####}"));
            }

            writer.Write('\n');
        }

        if (!normals.IsEmpty)
        {
            for (int i = 0; i < mesh.VertexCount; i++)
            {
                writer.Write(string.Create(culture, $"vn {normals[3 * i]:R} {normals[(3 * i) + 1]:R} {normals[(3 * i) + 2]:R}\n"));
            }
        }

        bool withNormals = !normals.IsEmpty;
        for (int t = 0; t < mesh.TriangleCount; t++)
        {
            int a = indices[3 * t] + 1;
            int b = indices[(3 * t) + 1] + 1;
            int c = indices[(3 * t) + 2] + 1;
            writer.Write(withNormals
                ? string.Create(culture, $"f {a}//{a} {b}//{b} {c}//{c}\n")
                : string.Create(culture, $"f {a} {b} {c}\n"));
        }

        if (mesh.TriangleCount == 0 && mesh.VertexCount > 0)
        {
            // A point cloud: one point element over every vertex, so viewers that skip unreferenced vertices still show it.
            writer.Write("p");
            for (int i = 1; i <= mesh.VertexCount; i++)
            {
                writer.Write(string.Create(culture, $" {i}"));
            }

            writer.Write('\n');
        }
    }

    /// <summary>
    /// Writes <paramref name="mesh"/> as binary glTF 2.0: one buffer with positions (with their bounds, as glTF requires), normals, colours (unsigned bytes,
    /// normalized, RGBA) and 32-bit indices; a point cloud is one primitive of mode points.
    /// </summary>
    /// <param name="mesh">The mesh.</param>
    /// <param name="stream">Where to write.</param>
    public static void WriteGlb(Mesh3D mesh, Stream stream)
    {
        ArgumentNullException.ThrowIfNull(mesh);
        ArgumentNullException.ThrowIfNull(stream);
        var glb = GlbLayout.Of(mesh);
        byte[] file = System.Buffers.ArrayPool<byte>.Shared.Rent(glb.Size);
        try
        {
            glb.Write(file.AsSpan(0, glb.Size));
            stream.Write(file, 0, glb.Size);
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(file);
        }
    }

    /// <summary>
    /// The layout of a mesh's GLB file (#1531): its <see cref="Size"/> is known before anything is written, so <see cref="Write"/> can fill memory
    /// a caller placed (the C API's output allocator) without a stream or intermediate arrays.
    /// </summary>
    internal sealed class GlbLayout
    {
        private readonly Mesh3D _mesh;
        private readonly byte[] _json;
        private readonly int _jsonLength;
        private readonly int _binaryLength;

        private GlbLayout(Mesh3D mesh, byte[] json, int binaryLength)
        {
            _mesh = mesh;
            _json = json;
            _jsonLength = (json.Length + 3) & ~3;
            _binaryLength = binaryLength;
            Size = checked(12 + 8 + _jsonLength + 8 + binaryLength);
        }

        /// <summary>Bytes of the whole file.</summary>
        public int Size { get; }

        /// <summary>Lays out <paramref name="mesh"/>: the JSON chunk (views, accessors, bounds) and the binary chunk's length.</summary>
        public static GlbLayout Of(Mesh3D mesh)
        {
            ArgumentNullException.ThrowIfNull(mesh);
            int n = mesh.VertexCount;
            var views = new List<string>();
            var accessors = new List<string>();
            var attributes = new List<string>();
            var culture = CultureInfo.InvariantCulture;
            int binary = 0;

            // Every view is a multiple of 4 bytes (floats, RGBA, 32-bit indices), so they need no padding.
            int AddView(int length, int target)
            {
                views.Add(string.Create(culture, $"{{\"buffer\":0,\"byteOffset\":{binary},\"byteLength\":{length},\"target\":{target}}}"));
                binary = checked(binary + length);
                return views.Count - 1;
            }

            var (min, max) = mesh.GetBounds();
            int positions = AddView(checked(mesh.Positions.Length * 4), 34962);
            accessors.Add(string.Create(culture,
                $"{{\"bufferView\":{positions},\"componentType\":5126,\"count\":{n},\"type\":\"VEC3\",\"min\":[{min.X:R},{min.Y:R},{min.Z:R}],\"max\":[{max.X:R},{max.Y:R},{max.Z:R}]}}"));
            attributes.Add(string.Create(culture, $"\"POSITION\":{accessors.Count - 1}"));
            if (!mesh.Normals.IsEmpty)
            {
                int view = AddView(checked(mesh.Normals.Length * 4), 34962);
                accessors.Add(string.Create(culture, $"{{\"bufferView\":{view},\"componentType\":5126,\"count\":{n},\"type\":\"VEC3\"}}"));
                attributes.Add(string.Create(culture, $"\"NORMAL\":{accessors.Count - 1}"));
            }

            if (!mesh.Colors.IsEmpty)
            {
                // RGBA so every element is 4-byte aligned, as glTF requires of vertex attributes.
                int view = AddView(checked(n * 4), 34962);
                accessors.Add(string.Create(culture, $"{{\"bufferView\":{view},\"componentType\":5121,\"normalized\":true,\"count\":{n},\"type\":\"VEC4\"}}"));
                attributes.Add(string.Create(culture, $"\"COLOR_0\":{accessors.Count - 1}"));
            }

            string primitive = $"{{\"attributes\":{{{string.Join(',', attributes)}}}";
            if (mesh.TriangleCount > 0)
            {
                int view = AddView(checked(mesh.Indices.Length * 4), 34963);
                accessors.Add(string.Create(culture, $"{{\"bufferView\":{view},\"componentType\":5125,\"count\":{mesh.Indices.Length},\"type\":\"SCALAR\"}}"));
                primitive += string.Create(culture, $",\"indices\":{accessors.Count - 1},\"mode\":4");
            }
            else
            {
                primitive += ",\"mode\":0";
            }

            primitive += "}";
            string json = "{\"asset\":{\"version\":\"2.0\",\"generator\":\"Sharplight\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}],"
                + $"\"meshes\":[{{\"primitives\":[{primitive}]}}],"
                + $"\"buffers\":[{{\"byteLength\":{binary.ToString(culture)}}}],"
                + $"\"bufferViews\":[{string.Join(',', views)}],"
                + $"\"accessors\":[{string.Join(',', accessors)}]}}";
            return new GlbLayout(mesh, Encoding.UTF8.GetBytes(json), binary);
        }

        /// <summary>Writes the file into exactly <see cref="Size"/> bytes.</summary>
        public void Write(Span<byte> destination)
        {
            if (destination.Length != Size)
            {
                throw new ArgumentException($"The destination holds {destination.Length} bytes; the GLB file takes {Size}.", nameof(destination));
            }

            BinaryPrimitives.WriteUInt32LittleEndian(destination, GlbMagic);
            BinaryPrimitives.WriteUInt32LittleEndian(destination[4..], 2);
            BinaryPrimitives.WriteUInt32LittleEndian(destination[8..], (uint)Size);
            var at = destination[12..];
            BinaryPrimitives.WriteUInt32LittleEndian(at, (uint)_jsonLength);
            BinaryPrimitives.WriteUInt32LittleEndian(at[4..], JsonChunk);
            _json.CopyTo(at[8..]);
            at.Slice(8 + _json.Length, _jsonLength - _json.Length).Fill(0x20);
            at = at[(8 + _jsonLength)..];
            BinaryPrimitives.WriteUInt32LittleEndian(at, (uint)_binaryLength);
            BinaryPrimitives.WriteUInt32LittleEndian(at[4..], BinChunk);
            at = at[8..];

            at = WriteFloats(_mesh.Positions.Span, at);
            at = WriteFloats(_mesh.Normals.Span, at);
            if (!_mesh.Colors.IsEmpty)
            {
                ReadOnlySpan<byte> colors = _mesh.Colors.Span;
                int n = _mesh.VertexCount;
                for (int i = 0; i < n; i++)
                {
                    at[4 * i] = colors[3 * i];
                    at[(4 * i) + 1] = colors[(3 * i) + 1];
                    at[(4 * i) + 2] = colors[(3 * i) + 2];
                    at[(4 * i) + 3] = 255;
                }

                at = at[(4 * n)..];
            }

            if (_mesh.TriangleCount > 0)
            {
                ReadOnlySpan<int> indices = _mesh.Indices.Span;
                for (int i = 0; i < indices.Length; i++)
                {
                    BinaryPrimitives.WriteUInt32LittleEndian(at[(4 * i)..], (uint)indices[i]);
                }
            }
        }

        private static Span<byte> WriteFloats(ReadOnlySpan<float> values, Span<byte> at)
        {
            for (int i = 0; i < values.Length; i++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(at[(4 * i)..], values[i]);
            }

            return at[(4 * values.Length)..];
        }
    }
}
