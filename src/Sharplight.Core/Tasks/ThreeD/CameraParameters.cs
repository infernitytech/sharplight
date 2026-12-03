using System.Numerics;

namespace Sharplight.ThreeD;

/// <summary>
/// A pinhole camera as a reconstruction model predicts it: the camera-from-world transform in OpenCV axes (x right, y down, z forward) and the intrinsics in
/// pixels of the view the model saw (principal point at the centre).
/// </summary>
/// <param name="Extrinsic">Row-major 3 x 4 [R | t]: camera = R · world + t.</param>
/// <param name="FocalX">Focal length along x in pixels.</param>
/// <param name="FocalY">Focal length along y in pixels.</param>
/// <param name="PrincipalX">Principal point x in pixels.</param>
/// <param name="PrincipalY">Principal point y in pixels.</param>
/// <param name="PoseEncoding">The model's own encoding (VGGT: translation, rotation quaternion x, y, z, w, vertical and horizontal field of view in radians).</param>
public sealed record CameraParameters(ReadOnlyMemory<float> Extrinsic, float FocalX, float FocalY, float PrincipalX, float PrincipalY, ReadOnlyMemory<float> PoseEncoding)
{
    /// <summary>The camera centre in world coordinates (−Rᵀ t).</summary>
    public Vector3 Center
    {
        get
        {
            var e = Extrinsic.Span;
            var t = new Vector3(e[3], e[7], e[11]);
            return -new Vector3((e[0] * t.X) + (e[4] * t.Y) + (e[8] * t.Z), (e[1] * t.X) + (e[5] * t.Y) + (e[9] * t.Z), (e[2] * t.X) + (e[6] * t.Y) + (e[10] * t.Z));
        }
    }

    /// <summary>The world position of pixel (<paramref name="u"/>, <paramref name="v"/>) at <paramref name="depth"/> along the camera's z axis.</summary>
    /// <param name="u">The pixel column (0 = the first column's centre, as VGGT's unprojection counts).</param>
    /// <param name="v">The pixel row.</param>
    /// <param name="depth">The depth.</param>
    public Vector3 Unproject(float u, float v, float depth)
    {
        var e = Extrinsic.Span;
        float x = ((u - PrincipalX) * depth / FocalX) - e[3];
        float y = ((v - PrincipalY) * depth / FocalY) - e[7];
        float z = depth - e[11];
        return new Vector3((e[0] * x) + (e[4] * y) + (e[8] * z), (e[1] * x) + (e[5] * y) + (e[9] * z), (e[2] * x) + (e[6] * y) + (e[10] * z));
    }
}
