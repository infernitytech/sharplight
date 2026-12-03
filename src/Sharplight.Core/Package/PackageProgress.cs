namespace Sharplight.Package;

/// <summary>
/// Progress of a <see cref="PackageTools"/> operation: a message, and for long writes the bytes done so far. Precompilation reports
/// <see cref="PrecompileProgress"/> (a subtype with the provider, device and stage) next to plain messages.
/// </summary>
/// <param name="Message">What is happening (e.g. <c>weights 1.2/4.0 GB</c>, <c>Keeping vulkan.code.spirv...</c>).</param>
public record PackageProgress(string Message)
{
    /// <summary>Work done so far (bytes written for weight copies), or 0 when the step has no measure.</summary>
    public long Completed { get; init; }

    /// <summary>Total work of the step (<see cref="Completed"/>'s unit), or 0 when unknown.</summary>
    public long Total { get; init; }

    /// <summary>Messages of the internal code paths that log through a callback, as reports to <paramref name="progress"/>.</summary>
    internal static Action<string>? Log(IProgress<PackageProgress>? progress)
        => progress is null ? null : message => progress.Report(new PackageProgress(message));
}
