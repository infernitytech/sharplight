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
        [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
        [0, 1, 2, 0, 2, 3],
        [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);

    [Fact]
    public void Kind_IsTheStudioKindId()
        => Assert.Equal("3d-generation", ModelKinds.ThreeDGeneration);

    [Fact]
    public void Mesh_RejectsInconsistentArrays()
    {
        Assert.Throws<ArgumentException>(() => new Mesh3D([0, 0], []));
        Assert.Throws<ArgumentException>(() => new Mesh3D([0, 0, 0], [0, 0]));
        Assert.Throws<ArgumentException>(() => new Mesh3D([0, 0, 0], [0, 0, 1]));
        Assert.Throws<ArgumentException>(() => new Mesh3D([0, 0, 0], [], [1, 2]));
        Assert.Throws<ArgumentException>(() => new Mesh3D([0, 0, 0], [], null, [0, 0]));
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
        var normals = square.WithNormals().Normals!;
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal([0f, 0f, 1f], normals[(3 * i)..((3 * i) + 3)]);
        }

        var cloud = new Mesh3D([1, 2, 3, 4, 5, 6], []);
        Assert.Equal(MeshOutputKind.PointCloud, cloud.Kind);
        Assert.Same(cloud, cloud.WithNormals());
    }

    [Fact]
    public void Ply_RoundTripsPositionsNormalsColorsAndTriangles()
    {
        var square = Square().WithNormals();
        var back = MeshFiles.ReadPly(MeshFiles.ToPly(square));
        Assert.Equal(square.Positions, back.Positions);
        Assert.Equal(square.Normals, back.Normals);
        Assert.Equal(square.Colors, back.Colors);
        Assert.Equal(square.Indices, back.Indices);

        var cloud = MeshFiles.ReadPly(MeshFiles.ToPly(new Mesh3D([1, 2, 3], [])));
        Assert.Equal([1f, 2f, 3f], cloud.Positions);
        Assert.Empty(cloud.Indices);
        Assert.Null(cloud.Colors);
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
        Assert.Equal([0, 1, 2, 0, 2, 3], mesh.Indices);
        Assert.Equal((byte)20, mesh.Colors![1]);

        Assert.Throws<InvalidDataException>(() => MeshFiles.ReadPly(Encoding.ASCII.GetBytes("obj\n")));
        Assert.Throws<InvalidDataException>(() => MeshFiles.ReadPly(Encoding.ASCII.GetBytes("ply\nformat binary_big_endian 1.0\nend_header\n")));
    }

    [Fact]
    public void Obj_WritesColoredVerticesNormalsAndOneBasedFaces()
    {
        string obj = MeshFiles.ToObj(Square().WithNormals());
        string[] lines = obj.Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal("v 0 0 0 1 0 0", lines[1]);
        Assert.Equal(4, lines.Count(line => line.StartsWith("vn ", StringComparison.Ordinal)));
        Assert.Equal("f 1//1 2//2 3//3", lines[^2]);
        Assert.Equal("f 1//1 3//3 4//4", lines[^1]);
        Assert.EndsWith("p 1 2\n", MeshFiles.ToObj(new Mesh3D([0, 0, 0, 1, 1, 1], [])), StringComparison.Ordinal);
    }

    [Fact]
    public void Glb_HasTheGltfLayout_WithBoundsColorsAndIndices()
    {
        byte[] glb = MeshFiles.ToGlb(Square().WithNormals());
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

        using var points = JsonDocument.Parse(PointsJson(MeshFiles.ToGlb(new Mesh3D([0, 0, 0, 1, 1, 1], []))));
        var pointPrimitive = points.RootElement.GetProperty("meshes")[0].GetProperty("primitives")[0];
        Assert.Equal(0, pointPrimitive.GetProperty("mode").GetInt32());
        Assert.False(pointPrimitive.TryGetProperty("indices", out _));
    }

    private static ReadOnlyMemory<byte> PointsJson(byte[] glb) => glb.AsMemory(20, BinaryPrimitives.ReadInt32LittleEndian(glb.AsSpan(12)));
}
