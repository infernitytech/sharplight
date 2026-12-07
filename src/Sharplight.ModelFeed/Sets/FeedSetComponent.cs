namespace Sharplight.ModelFeed.Sets;

/// <summary>
/// One model of a <see cref="FeedModelSet"/>. The feed definition names the feed model, optionally a variant and the role; publication
/// resolves it against the channel's listed packages and fills <see cref="Package"/>, <see cref="Version"/>, <see cref="Size"/>,
/// <see cref="Memory"/> and <see cref="Requirements"/>.
/// </summary>
public sealed record FeedSetComponent
{
    /// <summary>The job of the model in the set (<see cref="FeedSetRoles"/>).</summary>
    public required string Role { get; init; }

    /// <summary>Feed model id (the package group, <see cref="PackageGroup.Id"/>).</summary>
    public required string Model { get; init; }

    /// <summary>Variant id within the model, or <see langword="null"/> for the model's recommended variant (as defined; <see cref="Package"/> names the resolved one).</summary>
    public string? Variant { get; init; }

    /// <summary>Offered with the set but not needed: a host installs it when the user (or the hardware) allows. Required components must all exist for the set to be listed.</summary>
    public bool Optional { get; init; }

    /// <summary>Why this model is in the set, for users.</summary>
    public string? Note { get; init; }

    /// <summary>Resolved package id (<c>&lt;model&gt;.&lt;variant&gt;</c>).</summary>
    public string? Package { get; init; }

    /// <summary>Latest listed version of <see cref="Package"/> in the channel at publication.</summary>
    public string? Version { get; init; }

    /// <summary>Display name of the model.</summary>
    public string? Name { get; init; }

    /// <summary>Package file bytes (download size).</summary>
    public long Size { get; init; }

    /// <summary>Memory the package needs on the set's device with one slot (<see cref="MemoryRequirement.TotalFor(int)"/>; the package size when the package names no figure).</summary>
    public long Memory { get; init; }

    /// <summary>The package's version requirements (host, engine, package format); memory and kernels stay in the package listing.</summary>
    public PackageRequirements? Requirements { get; init; }
}
