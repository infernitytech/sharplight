using System.Numerics;
using Sharplight.ThreeD;
using Sharplight.Vision;
using Xunit;

namespace Sharplight.Core.Tests.ThreeD;

/// <summary>The host side of multi-view reconstruction: VGGT's camera decoding, unprojection, numpy's percentile, the request's views and the view fitting.</summary>
public sealed class ReconstructionTests
{
    [Fact]
    public void DecodeCamera_IdentityQuaternion_GivesTheReferenceFrame()
    {
        float fovH = 2 * MathF.Atan(0.5f);   // focal y = height
        float fovW = 2 * MathF.Atan(259f / 350f);   // focal x = 350
        var camera = MultiViewReconstructionClient.DecodeCamera([0, 0, 0, 0, 0, 0, 1, fovH, fovW], 518, 350);
        Assert.Equal([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], camera.Extrinsic.ToArray());
        Assert.Equal(350f, camera.FocalY, 3);
        Assert.Equal(350f, camera.FocalX, 3);
        Assert.Equal(0f, MultiViewReconstructionClient.DecodeCamera([0, 0, 0, 0, 0, 0, 1, fovH, -0.3f], 518, 350).PoseEncoding.Span[8]);   // the field of view's ReLU
        Assert.Equal((259f, 175f), (camera.PrincipalX, camera.PrincipalY));
        Assert.Equal(Vector3.Zero, camera.Center);
        var p = camera.Unproject(259f + 35f, 175f, 2f);
        Assert.Equal(0.2f, p.X, 5);
        Assert.Equal(2f, p.Z, 5);
    }

    [Fact]
    public void DecodeCamera_TurnedCamera_UnprojectsIntoTheWorld()
    {
        // 90° about y (x, y, z, w = 0, sin 45°, 0, cos 45°) and t = (1, 0, 0): camera = R · world + t.
        float s = MathF.Sqrt(0.5f);
        var camera = MultiViewReconstructionClient.DecodeCamera([1, 0, 0, 0, s, 0, s, 1f, 1f], 100, 100);
        var world = new Vector3(0.3f, -0.2f, 1.7f);
        var e = camera.Extrinsic.Span;
        var c = new Vector3((e[0] * world.X) + (e[1] * world.Y) + (e[2] * world.Z) + e[3], (e[4] * world.X) + (e[5] * world.Y) + (e[6] * world.Z) + e[7],
            (e[8] * world.X) + (e[9] * world.Y) + (e[10] * world.Z) + e[11]);
        float u = (c.X / c.Z * camera.FocalX) + camera.PrincipalX;
        float v = (c.Y / c.Z * camera.FocalY) + camera.PrincipalY;
        var back = camera.Unproject(u, v, c.Z);
        Assert.True(Vector3.Distance(world, back) < 1e-5f, $"{back} vs {world}");
        Assert.True(Vector3.Distance(camera.Center, camera.Unproject(camera.PrincipalX, camera.PrincipalY, 0)) < 1e-6f);
    }

    [Theory]
    [InlineData(50f, 2.5f)]
    [InlineData(0f, 1f)]
    [InlineData(90f, 3.7f)]
    public void Percentile_IsNumpysLinear(float percentile, float expected)
        => Assert.Equal(expected, MultiViewReconstructionClient.Percentile([4f, 1f, 3f, 2f], percentile), 5);

    [Fact]
    public void FromImage_IsOneViewWithItsCutOut()
    {
        var a = new ImageInput(1, 1, new byte[] { 1, 2, 3 });
        Assert.Empty(new MeshGenerationRequest().Views);
        var plain = Assert.Single(MeshGenerationRequest.FromImage(a).Views);
        Assert.Same(a, plain.Image);
        Assert.True(plain.ForegroundAlpha.IsEmpty);
        Assert.Null(plain.Side);
        var cut = Assert.Single(MeshGenerationRequest.FromImage(a, new byte[] { 255 }).Views);
        Assert.Equal([(byte)255], cut.ForegroundAlpha.ToArray());
    }

    [Fact]
    public void Prepare_CropsPadsAndEvensOutSizes()
    {
        var wide = new ImageInput(779, 520, new byte[779 * 520 * 3]);
        var tall = new ImageInput(300, 900, new byte[300 * 900 * 3]);
        var (crop, w, h) = MultiViewPreparation.Prepare([wide], ViewFit.Crop, 518, 14);
        Assert.Equal((518, 350), (w, h));
        Assert.Equal(518 * 350 * 3, crop[0].Length);
        // A tall view is cropped to the square, and the wide one padded with white to its height.
        var (both, w2, h2) = MultiViewPreparation.Prepare([wide, tall], ViewFit.Crop, 518, 14);
        Assert.Equal((518, 518), (w2, h2));
        Assert.Equal(255, both[0][0]);
        Assert.Equal(0, both[0][3 * 518 * 100]);
        var (pad, w3, h3) = MultiViewPreparation.Prepare([tall], ViewFit.Pad, 518, 14);
        Assert.Equal((518, 518), (w3, h3));
        Assert.Equal(255, pad[0][0]);
        Assert.Equal(0, pad[0][3 * ((518 * 200) + 259)]);
        var patches = MultiViewPreparation.Patches(pad, 518, 518, 14);
        Assert.Equal(37 * 37 * 588, patches.Length);
        Assert.Equal((1f - 0.485f) / 0.229f, patches[0], 5);
    }
}
