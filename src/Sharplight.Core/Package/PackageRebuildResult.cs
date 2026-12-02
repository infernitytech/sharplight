using Sharplight.Models;

namespace Sharplight.Package;

/// <summary>The result of <see cref="PackageRebuilder.Rebuild"/>.</summary>
/// <param name="PackagePath">The package that was written.</param>
/// <param name="Graphs">The number of rebuilt graphs.</param>
/// <param name="PreviousRecord">The build record the package had, or <see langword="null"/> (written before Sharplight stored one).</param>
/// <param name="Record">The build record of the rebuilt package.</param>
/// <param name="ArtifactSets">The number of artifact sets the written package holds.</param>
/// <param name="PackageBytes">Size of the written package in bytes.</param>
/// <param name="RebuildTime">Wall time of the rebuild and the optimization phase.</param>
/// <param name="SaveTime">Wall time of writing the package.</param>
public sealed record PackageRebuildResult(
    string PackagePath,
    int Graphs,
    ModelBuildRecord? PreviousRecord,
    ModelBuildRecord Record,
    int ArtifactSets,
    long PackageBytes,
    TimeSpan RebuildTime,
    TimeSpan SaveTime);
