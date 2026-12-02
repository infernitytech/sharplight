namespace Sharplight.ThreeD;

/// <summary>
/// Which side of an object a view shows, for multi-view image-to-3D models that know the views' directions (Hunyuan3D-2mv:
/// <see cref="MeshGenerationRequest.Sides"/>). The object turns about its vertical axis between them, in the order of the values.
/// </summary>
public enum ObjectSide
{
    /// <summary>The front: the view that sets the object's frame (the mesh faces +Z).</summary>
    Front,

    /// <summary>The object's left side: the front turned 90 degrees clockwise, seen from above (the authors' tag "left").</summary>
    Left,

    /// <summary>The back.</summary>
    Back,

    /// <summary>The object's right side: the front turned 270 degrees clockwise, seen from above (the authors' tag "right").</summary>
    Right,
}
