using System.Globalization;
using Sharplight.ModelFeed.Resolution;

namespace Sharplight.ModelFeed.Sets;

/// <summary>
/// Picks the model set for a host: the first set of a purpose, in the listing's order of preference, whose required components fit the
/// hardware (GPU sets: their memory within all GPUs together and the largest component within the largest GPU; CPU sets: within system
/// memory), whose download fits the free disk and whose packages are all installable (<see cref="PackageCompatibility"/>). Pure.
/// </summary>
public static class FeedSetSelector
{
    /// <summary>How every set of <paramref name="purpose"/> fits, in listing order.</summary>
    /// <param name="listing">The channel's set listing.</param>
    /// <param name="purpose">The purpose (<see cref="FeedSetPurposes"/>).</param>
    /// <param name="hardware">What the host can give the models.</param>
    /// <param name="environment">What package requirements are checked against; <see langword="null"/> skips the check.</param>
    /// <returns>One fit per set.</returns>
    public static IReadOnlyList<FeedSetFit> Evaluate(FeedSetListing listing, string purpose, SetHardware hardware, CompatibilityEnvironment? environment = null)
    {
        ArgumentNullException.ThrowIfNull(listing);
        ArgumentNullException.ThrowIfNull(hardware);
        return [.. listing.For(purpose).Select(set => Evaluate(set, hardware, environment))];
    }

    /// <summary>The preferred set of <paramref name="purpose"/> that fits, or <see langword="null"/> when none does.</summary>
    /// <param name="listing">The channel's set listing.</param>
    /// <param name="purpose">The purpose (<see cref="FeedSetPurposes"/>).</param>
    /// <param name="hardware">What the host can give the models.</param>
    /// <param name="environment">What package requirements are checked against; <see langword="null"/> skips the check.</param>
    /// <returns>The fit of the chosen set.</returns>
    public static FeedSetFit? Choose(FeedSetListing listing, string purpose, SetHardware hardware, CompatibilityEnvironment? environment = null) =>
        Evaluate(listing, purpose, hardware, environment).FirstOrDefault(fit => fit.Fits);

    /// <summary>How one set fits.</summary>
    /// <param name="set">The set.</param>
    /// <param name="hardware">What the host can give the models.</param>
    /// <param name="environment">What package requirements are checked against; <see langword="null"/> skips the check.</param>
    /// <returns>The fit.</returns>
    public static FeedSetFit Evaluate(FeedModelSet set, SetHardware hardware, CompatibilityEnvironment? environment = null)
    {
        ArgumentNullException.ThrowIfNull(set);
        ArgumentNullException.ThrowIfNull(hardware);
        var reasons = new List<string>();
        if (environment is not null)
        {
            foreach (var component in set.Components.Where(component => !component.Optional))
            {
                foreach (var reason in PackageCompatibility.Check(component.Requirements, environment))
                {
                    reasons.Add($"{component.Package ?? component.Model} {reason}");
                }
            }
        }

        bool MemoryFits(long memory, long largest, List<string>? why)
        {
            if (set.Device == FeedSetDevices.Gpu)
            {
                if (hardware.GpuMemoryBytes <= 0)
                {
                    why?.Add("needs a GPU");
                    return false;
                }

                var fits = true;
                if (memory > hardware.GpuMemoryBytes)
                {
                    why?.Add($"needs {Gib(memory)} of GPU memory, {Gib(hardware.GpuMemoryBytes)} available");
                    fits = false;
                }

                if (largest > hardware.LargestGpuMemoryBytes)
                {
                    why?.Add($"its largest model needs {Gib(largest)} on one GPU, the largest GPU has {Gib(hardware.LargestGpuMemoryBytes)} available");
                    fits = false;
                }

                return fits;
            }

            if (memory > hardware.SystemMemoryBytes)
            {
                why?.Add($"needs {Gib(memory)} of system memory, {Gib(hardware.SystemMemoryBytes)} available");
                return false;
            }

            return true;
        }

        var memoryFits = MemoryFits(set.RequiredMemory, set.LargestComponentMemory, reasons);
        var download = set.Components.Where(component => !component.Optional && component.Package is not null && !hardware.Installed.Contains(component.Package))
            .DistinctBy(component => component.Package, StringComparer.Ordinal).Sum(component => component.Size);
        var allDownload = set.Components.Where(component => component.Package is not null && !hardware.Installed.Contains(component.Package))
            .DistinctBy(component => component.Package, StringComparer.Ordinal).Sum(component => component.Size);
        if (hardware.FreeDiskBytes is { } free && download > free)
        {
            reasons.Add($"needs {Gib(download)} of disk, {Gib(free)} free");
        }

        var fits = reasons.Count == 0 && memoryFits;
        var largestAll = set.Components.Select(component => component.Memory).DefaultIfEmpty(0).Max();
        var optionalFits = fits && MemoryFits(set.Memory, largestAll, null) && (hardware.FreeDiskBytes is not { } disk || allDownload <= disk)
            && (environment is null || set.Components.Where(component => component.Optional).All(component => PackageCompatibility.Check(component.Requirements, environment).Count == 0));
        return new FeedSetFit(set, fits, optionalFits, download, reasons);
    }

    private static string Gib(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / (1024.0 * 1024 * 1024):0.#} GiB");
}
