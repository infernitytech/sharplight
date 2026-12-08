using System.Runtime.InteropServices;
using Sharplight.ThreeD;

namespace Sharplight.Native.Tests;

/// <summary>
/// Output buffers of meshes and embeddings (#1531, docs/c-api.md "Output buffers"): the mesh arrays and the GLB file go into the host's
/// allocator (the GLB written in place, byte for byte what <see cref="MeshFiles.WriteGlb"/> writes), and embeddings are written by the engine
/// straight into the reserved matrix.
/// </summary>
public sealed unsafe class NativeOutputMeshTests
{
    [Fact]
    public void Mesh_arrays_and_the_glb_go_into_the_host_allocator()
    {
        var mesh = Square().WithNormals();
        byte[] expected = Glb(mesh);
        using var arena = new TestArena(1 << 20);
        var allocator = arena.Allocator();
        var result = NativeGenerationResults.Mesh(mesh, 7, glb: true, TimeSpan.Zero, NativeOutput.Read(&allocator, "output"));
        try
        {
            Assert.Equal(5, arena.Calls); // positions, normals, indices, colours, GLB
            Assert.True(arena.Contains(result->Positions, mesh.Positions.Length * sizeof(float)));
            Assert.True(arena.Contains(result->Normals, mesh.Normals.Length * sizeof(float)));
            Assert.True(arena.Contains(result->Indices, mesh.Indices.Length * sizeof(int)));
            Assert.True(arena.Contains(result->Colors, mesh.Colors.Length));
            Assert.True(arena.Contains(result->Glb, expected.Length));
            Assert.True(new ReadOnlySpan<float>(result->Positions, mesh.Positions.Length).SequenceEqual(mesh.Positions.Span));
            Assert.True(new ReadOnlySpan<int>(result->Indices, mesh.Indices.Length).SequenceEqual(mesh.Indices.Span));
            Assert.Equal((nuint)expected.Length, result->GlbSize);
            Assert.True(new ReadOnlySpan<byte>(result->Glb, expected.Length).SequenceEqual(expected));
            Assert.Equal(7ul, result->Seed);
        }
        finally
        {
            NativeMemory.Free(result);
        }
    }

    [Fact]
    public void Without_an_allocator_the_mesh_stays_in_one_block()
    {
        var points = new Mesh3D(new float[] { 0, 0, 0, 1, 1, 1 }, ReadOnlyMemory<int>.Empty);
        var result = NativeGenerationResults.Mesh(points, 0, glb: true, TimeSpan.Zero, NativeOutput.None);
        try
        {
            Assert.Equal((nuint)0, result->TriangleCount);
            Assert.True(result->Indices == null && result->Normals == null && result->Colors == null);
            Assert.True(new ReadOnlySpan<byte>(result->Glb, (int)result->GlbSize).SequenceEqual(Glb(points)));
            Assert.Equal(Exports.MeshPointCloud, result->Flags);
        }
        finally
        {
            NativeMemory.Free(result);
        }

        var plain = NativeGenerationResults.Mesh(points, 0, glb: false, TimeSpan.Zero, NativeOutput.None);
        Assert.True(plain->Glb == null && plain->GlbSize == 0);
        NativeMemory.Free(plain);
    }

    [Fact]
    public void Embeddings_are_written_in_place()
    {
        using var arena = new TestArena(1 << 16);
        var allocator = arena.Allocator();
        float* seen = null;
        var result = NativeTaskResults.EmbeddingInto(2, 3, memory =>
        {
            using (var pin = memory.Pin())
            {
                seen = (float*)pin.Pointer;
            }

            new float[] { 1, 2, 3, 4, 5, 6 }.CopyTo(memory.Span);
            return [4, 5];
        }, System.Diagnostics.Stopwatch.GetTimestamp(), NativeOutput.Read(&allocator, "output"));
        try
        {
            Assert.Equal(1, arena.Calls);
            Assert.True(seen == result->Embeddings); // the engine wrote into the placed memory itself: no copy
            Assert.True(arena.Contains(result->Embeddings, 6 * sizeof(float)));
            Assert.Equal(new float[] { 1, 2, 3, 4, 5, 6 }, new ReadOnlySpan<float>(result->Embeddings, 6).ToArray());
            Assert.Equal(new[] { 4, 5 }, new ReadOnlySpan<int>(result->TokenCounts, 2).ToArray());
            Assert.Equal(9ul, result->TotalTokens);
            Assert.Equal(3u, result->Dimensions);
            Assert.Equal((nuint)2, result->Count);
        }
        finally
        {
            NativeMemory.Free(result);
        }

        // Without an allocator the engine writes into the result's own block.
        var own = NativeTaskResults.EmbeddingInto(1, 2, memory =>
        {
            memory.Span.Fill(0.5f);
            return [3];
        }, 0, NativeOutput.None);
        Assert.Equal(new float[] { 0.5f, 0.5f }, new ReadOnlySpan<float>(own->Embeddings, 2).ToArray());
        NativeMemory.Free(own);
    }

    [Fact]
    public void A_failed_embedding_has_no_result_and_the_host_keeps_its_memory()
    {
        using var arena = new TestArena(1 << 16);
        var allocator = arena.Allocator();
        var output = NativeOutput.Read(&allocator, "output");
        Assert.Throws<NotSupportedException>(() => NativeTaskResults.EmbeddingInto(2, 3, _ => throw new NotSupportedException(), 0, output));
        Assert.Equal(1, arena.Calls);

        arena.Refuse = true;
        bool ran = false;
        var refused = Assert.Throws<NativeApiException>(() => NativeTaskResults.EmbeddingInto(2, 3, _ =>
        {
            ran = true;
            return [];
        }, 0, output));
        Assert.Equal(NativeStatus.OutOfMemory, refused.Status);
        Assert.False(ran); // a refusal fails the call before the model runs
    }

    private static Mesh3D Square() => new(
        new float[] { 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0 },
        new[] { 0, 1, 2, 0, 2, 3 },
        new byte[] { 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255 });

    private static byte[] Glb(Mesh3D mesh)
    {
        using var stream = new MemoryStream();
        MeshFiles.WriteGlb(mesh, stream);
        return stream.ToArray();
    }
}
