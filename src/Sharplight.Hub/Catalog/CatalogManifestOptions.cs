using Sharplight.ModelFeed;

namespace Sharplight.Hub.Catalog;

/// <summary>What the host that converted a catalog variant records in its manifest (<see cref="CatalogManifestFactory.Create"/>).</summary>
public sealed record CatalogManifestOptions
{
    /// <summary>The package id.</summary>
    public required string Id { get; init; }

    /// <summary>The package version.</summary>
    public required string Version { get; init; }

    /// <summary>Who packaged it.</summary>
    public required PackagePackager Packager { get; init; }

    /// <summary>The converting tool recorded in the provenance (<c>feedtool 0.6.1</c>, <c>sharplight-server</c>).</summary>
    public required string Tool { get; init; }

    /// <summary>The engine version that converted the package, or <see langword="null"/>; the manifest requires at least its major.minor.</summary>
    public string? EngineVersion { get; init; }

    /// <summary>Conversion time.</summary>
    public DateTimeOffset Built { get; init; }
}
