using System.Numerics;

namespace Sharplight.Studio.ViewModels.ThreeD;

/// <summary>A point of the viewer's 3D overlay (<see cref="Controls.MeshViewer.Markers"/>): a tracked point unprojected into the scene.</summary>
/// <param name="Position">The position in the mesh's frame (+Y up).</param>
/// <param name="Color">The colour as <c>0xAARRGGBB</c>.</param>
internal sealed record MeshMarker(Vector3 Position, uint Color);
