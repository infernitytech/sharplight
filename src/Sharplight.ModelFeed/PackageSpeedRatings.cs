namespace Sharplight.ModelFeed;

/// <summary>The closed speed scale of <see cref="PackageRatings.Speed"/>: how fast a package feels on hardware it fits comfortably.</summary>
public static class PackageSpeedRatings
{
    /// <summary>Very slow: server-class hardware or patience (very large models, long video generation).</summary>
    public const int VerySlow = 1;

    /// <summary>Slow: interactive only on a high-end GPU.</summary>
    public const int Slow = 2;

    /// <summary>Moderate: interactive on a mid-range GPU.</summary>
    public const int Moderate = 3;

    /// <summary>Fast: quick on a mid-range GPU, usable on a CPU.</summary>
    public const int Fast = 4;

    /// <summary>Very fast: instant on any device, CPUs included.</summary>
    public const int VeryFast = 5;

    /// <summary>Lowest value of the scale.</summary>
    public const int Min = VerySlow;

    /// <summary>Highest value of the scale.</summary>
    public const int Max = VeryFast;

    /// <summary>A short label for a speed rating (<c>very slow</c> .. <c>very fast</c>), or <see langword="null"/> outside the scale.</summary>
    /// <param name="speed">The rating.</param>
    /// <returns>The label.</returns>
    public static string? Label(int speed) => speed switch
    {
        VerySlow => "very slow",
        Slow => "slow",
        Moderate => "moderate",
        Fast => "fast",
        VeryFast => "very fast",
        _ => null,
    };
}
