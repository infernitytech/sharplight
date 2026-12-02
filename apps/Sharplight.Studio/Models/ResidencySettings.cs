namespace Sharplight.Studio.Models;

/// <summary>How models stay resident: memory reserve, limits, idle unloading and on-demand loading.</summary>
internal sealed record ResidencySettings
{
    /// <summary>Device memory kept free for other applications, in MiB (a model loads only when it fits with this to spare).</summary>
    public int ReserveMiB { get; init; } = 1024;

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
