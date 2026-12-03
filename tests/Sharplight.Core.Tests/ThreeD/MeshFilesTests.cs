using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Sharplight.Models;
using Sharplight.ThreeD;
using Xunit;

namespace Sharplight.Core.Tests.ThreeD;

/// <summary>The 3D task's mesh type and its files: validation, normals, bounds, PLY round trips (binary and ASCII), OBJ text and the binary glTF layout.</summary>
public sealed class MeshFilesTests
{
    /// <summary>A unit square in the XY plane as two counter-clockwise triangles, red to blue.</summary>
    private static Mesh3D Square() => new(
        new float[] { 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0 },
        new int[] { 0, 1, 2, 0, 2, 3 },
        new byte[] { 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255 });

    [Fact]
    public void Kind_IsTheStudioKindId()
        => Assert.Equal("3d-generation", ModelKinds.ThreeDGeneration);

    [Fact]
    public void Mesh_RejectsInconsistentArrays()
    {
        Assert.Throws<ArgumentException>(() => new Mesh3D(new float[] { 0, 0 }, ReadOnlyMemory<int>.Empty));
        Assert.Throws<ArgumentException>(() => new Mesh3D(new float[] { 0, 0, 0 }, new int[] { 0, 0 }));
        Assert.Throws<ArgumentException>(() => new Mesh3D(new float[] { 0, 0, 0 }, new int[] { 0, 0, 1 }));
        Assert.Throws<ArgumentException>(() => new Mesh3D(new float[] { 0, 0, 0 }, ReadOnlyMemory<int>.Empty, new byte[] { 1, 2 }));
        Assert.Throws<ArgumentException>(() => new Mesh3D(new float[] { 0, 0, 0 }, ReadOnlyMemory<int>.Empty, default, new float[] { 0, 0 }));
    }

    [Fact]
    public void Mesh_ComputesNormalsBoundsAndKind()
    {
        var square = Square();
        Assert.Equal(MeshOutputKind.TriangleMesh, square.Kind);
        Assert.Equal(4, square.VertexCount);
        Assert.Equal(2, square.TriangleCount);
        var (min, max) = square.GetBounds();
        Assert.Equal(new System.Numerics.Vector3(0, 0, 0), min);
        Assert.Equal(new System.Numerics.Vector3(1, 1, 0), max);
        var normals = square.WithNormals().Normals.ToArray();
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal([0f, 0f, 1f], normals[(3 * i)..((3 * i) + 3)]);
        }

        var cloud = new Mesh3D(new float[] { 1, 2, 3, 4, 5, 6 }, ReadOnlyMemory<int>.Empty);
        Assert.Equal(MeshOutputKind.PointCloud, cloud.Kind);
        Assert.Same(cloud, cloud.WithNormals());
    }

    [Fact]
    public void Ply_RoundTripsPositionsNormalsColorsAndTriangles()
    {
        var square = Square().WithNormals();
        var back = MeshFiles.ReadPly(ToPly(square));
        Assert.Equal(square.Positions.ToArray(), back.Positions.ToArray());
        Assert.Equal(square.Normals.ToArray(), back.Normals.ToArray());
        Assert.Equal(square.Colors.ToArray(), back.Colors.ToArray());
        Assert.Equal(square.Indices.ToArray(), back.Indices.ToArray());

        var cloud = MeshFiles.ReadPly(ToPly(new Mesh3D(new float[] { 1, 2, 3 }, ReadOnlyMemory<int>.Empty)));
        Assert.Equal([1f, 2f, 3f], cloud.Positions.ToArray());
        Assert.True(cloud.Indices.IsEmpty);
        Assert.True(cloud.Colors.IsEmpty);
    }

    [Fact]
    public void Ply_ReadsAsciiFiles_FansPolygons_AndSkipsUnknownProperties()
    {
        const string text = """
            ply
            format ascii 1.0
            comment a quad with an extra property
            element vertex 4
            property float x
            property float y
            property float z
            property float confidence
            property uchar red
            property uchar green
            property uchar blue
            element face 1
            property list uchar int vertex_indices
            end_header
            0 0 0 0.5 10 20 30
            1 0 0 0.5 10 20 30
            1 1 0 0.5 10 20 30
            0 1 0 0.5 10 20 30
            4 0 1 2 3
            """;
        var mesh = MeshFiles.ReadPly(Encoding.ASCII.GetBytes(text.Replace("\r", "", StringComparison.Ordinal) + "\n"));
        Assert.Equal(4, mesh.VertexCount);
        Assert.Equal([0, 1, 2, 0, 2, 3], mesh.Indices.ToArray());
        Assert.Equal((byte)20, mesh.Colors.Span[1]);

        Assert.Throws<InvalidDataException>(() => MeshFiles.ReadPly(Encoding.ASCII.GetBytes("obj\n")));
        Assert.Throws<InvalidDataException>(() => MeshFiles.ReadPly(Encoding.ASCII.GetBytes("ply\nformat binary_big_endian 1.0\nend_header\n")));
    }

    [Fact]
    public void Obj_WritesColoredVerticesNormalsAndOneBasedFaces()
    {
        string obj = ToObj(Square().WithNormals());
        string[] lines = obj.Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal("v 0 0 0 1 0 0", lines[1]);
        Assert.Equal(4, lines.Count(line => line.StartsWith("vn ", StringComparison.Ordinal)));
        Assert.Equal("f 1//1 2//2 3//3", lines[^2]);
        Assert.Equal("f 1//1 3//3 4//4", lines[^1]);
        Assert.EndsWith("p 1 2\n", ToObj(new Mesh3D(new float[] { 0, 0, 0, 1, 1, 1 }, ReadOnlyMemory<int>.Empty)), StringComparison.Ordinal);
    }

    [Fact]
    public void Glb_HasTheGltfLayout_WithBoundsColorsAndIndices()
    {
        byte[] glb = ToGlb(Square().WithNormals());
        Assert.Equal(0x46546C67u, BinaryPrimitives.ReadUInt32LittleEndian(glb));
        Assert.Equal(2u, BinaryPrimitives.ReadUInt32LittleEndian(glb.AsSpan(4)));
        Assert.Equal((uint)glb.Length, BinaryPrimitives.ReadUInt32LittleEndian(glb.AsSpan(8)));
        int jsonLength = BinaryPrimitives.ReadInt32LittleEndian(glb.AsSpan(12));
        Assert.Equal(0, jsonLength % 4);
        using var json = JsonDocument.Parse(glb.AsMemory(20, jsonLength));
        var root = json.RootElement;
        var primitive = root.GetProperty("meshes")[0].GetProperty("primitives")[0];
        Assert.Equal(4, primitive.GetProperty("mode").GetInt32());
        var attributes = primitive.GetProperty("attributes");
        Assert.True(attributes.TryGetProperty("NORMAL", out _));
        var accessors = root.GetProperty("accessors");
        var position = accessors[attributes.GetProperty("POSITION").GetInt32()];
        Assert.Equal(1, position.GetProperty("max")[1].GetSingle());
        var color = accessors[attributes.GetProperty("COLOR_0").GetInt32()];
        Assert.Equal("VEC4", color.GetProperty("type").GetString());
        Assert.True(color.GetProperty("normalized").GetBoolean());
        Assert.Equal(6, accessors[primitive.GetProperty("indices").GetInt32()].GetProperty("count").GetInt32());

        int binOffset = 20 + jsonLength;
        int binLength = BinaryPrimitives.ReadInt32LittleEndian(glb.AsSpan(binOffset));
        Assert.Equal(0x004E4942u, BinaryPrimitives.ReadUInt32LittleEndian(glb.AsSpan(binOffset + 4)));
        Assert.Equal(binLength, root.GetProperty("buffers")[0].GetProperty("byteLength").GetInt32());
        Assert.Equal(glb.Length, binOffset + 8 + binLength);
        foreach (var view in root.GetProperty("bufferViews").EnumerateArray())
        {
            Assert.Equal(0, view.GetProperty("byteOffset").GetInt32() % 4);
        }

        using var points = JsonDocument.Parse(PointsJson(ToGlb(new Mesh3D(new float[] { 0, 0, 0, 1, 1, 1 }, ReadOnlyMemory<int>.Empty))));
        var pointPrimitive = points.RootElement.GetProperty("meshes")[0].GetProperty("primitives")[0];
        Assert.Equal(0, pointPrimitive.GetProperty("mode").GetInt32());
        Assert.False(pointPrimitive.TryGetProperty("indices", out _));
    }

    private static byte[] Write(Mesh3D mesh, Action<Mesh3D, Stream> write)
    {
        using var stream = new MemoryStream();
        write(mesh, stream);
        return stream.ToArray();
    }

    private static byte[] ToPly(Mesh3D mesh) => Write(mesh, MeshFiles.WritePly);

    private static string ToObj(Mesh3D mesh) => Encoding.UTF8.GetString(Write(mesh, MeshFiles.WriteObj));

    private static byte[] ToGlb(Mesh3D mesh) => Write(mesh, MeshFiles.WriteGlb);

    private static ReadOnlyMemory<byte> PointsJson(byte[] glb) => glb.AsMemory(20, BinaryPrimitives.ReadInt32LittleEndian(glb.AsSpan(12)));
}
