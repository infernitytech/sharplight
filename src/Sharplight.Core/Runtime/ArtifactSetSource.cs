namespace Sharplight.Runtime;

/// <summary>Where a stored artifact set lives.</summary>
public enum ArtifactSetSource
{
    /// <summary>Stored with the model (a package's ARTS sections).</summary>
    Model,

    /// <summary>In the device's per-user <see cref="ArtifactStore"/>.</summary>
    Store,
}
