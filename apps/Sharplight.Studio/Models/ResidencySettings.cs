namespace Sharplight.Studio.Models;

/// <summary>How models stay resident: memory reserve, limits, idle unloading and on-demand loading.</summary>
internal sealed record ResidencySettings
{
    /// <summary>
    /// Device memory kept free for other applications, in MiB (a model loads only when it fits with this to spare), or null (default) for each
    /// device's own figure (<see cref="ReserveFor"/>: the provider's <see cref="Sharplight.Runtime.DeviceInfo.PlacementReserveBytes"/>, 512 MiB on
    /// unified-memory Metal, else 1 GiB), as the engine's own loads and the hosting layer keep (#1297, #1333, #1334).
    /// </summary>
    [System.Text.Json.Serialization.JsonPropertyName("DeviceReserveMiB")]
    public int? ReserveMiB { get; init; }

    /// <summary>
    /// The settings file's former flat reserve (<c>ReserveMiB</c>, default 1024), read only so <see cref="Migrated"/> can carry a value the user
    /// changed into <see cref="ReserveMiB"/>; the old default 1024 becomes automatic. Never written.
    /// </summary>
    [System.Text.Json.Serialization.JsonPropertyName("ReserveMiB")]
    public int? LegacyReserveMiB { get; init; }

    /// <summary>The configured reserve in bytes, or null for each device's own figure.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public long? ReserveBytes => ReserveMiB is { } mib ? Math.Max(0, mib) * (1L << 20) : null;

    /// <summary>
    /// The memory kept free on a device: <see cref="ReserveMiB"/> when set, else the device's own figure when its provider reports one, else
    /// <see cref="Sharplight.Runtime.PlacementOptions.DefaultDeviceReserveBytes"/> (1 GiB).
    /// </summary>
    /// <param name="placementReserveBytes">The device's <see cref="Sharplight.Runtime.DeviceInfo.PlacementReserveBytes"/> (0 = none reported).</param>
    /// <returns>Bytes.</returns>
    public long ReserveFor(long placementReserveBytes)
        => ReserveBytes ?? (placementReserveBytes > 0 ? placementReserveBytes : Sharplight.Runtime.PlacementOptions.DefaultDeviceReserveBytes);

    /// <summary>These settings with an older settings file's flat reserve mapped to <see cref="ReserveMiB"/> (1024, the old default, becomes automatic).</summary>
    public ResidencySettings Migrated()
    {
        if (LegacyReserveMiB is not { } legacy)
        {
            return this;
        }

        return this with { ReserveMiB = ReserveMiB ?? (legacy == 1024 ? null : Math.Max(0, legacy)), LegacyReserveMiB = null };
    }

    /// <summary>At most this many models resident at once (0 = no limit); loading another evicts the least recently used idle one.</summary>
    public int MaxLoadedModels { get; init; }

    /// <summary>Unload models that served nothing for this many minutes (0 = never); they reload on their next request.</summary>
    public int IdleUnloadMinutes { get; init; }

    /// <summary>Models loaded by hand are pinned: never evicted or unloaded for idleness.</summary>
    public bool PinManualLoads { get; init; } = true;

    /// <summary>
    /// Fit estimates count only the memory that is free now (RAM and VRAM other applications hold taken off), not the installed memory
    /// (<see cref="Sharplight.Hosting.Fit.FitMemoryMode.Available"/>).
    /// </summary>
    public bool FitAvailableMemoryOnly { get; init; }

    /// <summary>Which memory fit estimates count as usable.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public Sharplight.Hosting.Fit.FitMemoryMode FitMemoryMode
        => FitAvailableMemoryOnly ? Sharplight.Hosting.Fit.FitMemoryMode.Available : Sharplight.Hosting.Fit.FitMemoryMode.Installed;

    /// <summary>A chat or API request naming a library model that is not resident loads it with the default load settings (ollama-style).</summary>
    public bool LoadOnDemand { get; init; }
}
