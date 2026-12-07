namespace Sharplight.Hip;

/// <summary>
/// The AMD GPU models the HIP provider builds profiles for without the GPU (<see cref="HipProvider.CreateKnownProfile"/>): RDNA 3 and
/// RDNA 4 (wave32) and AMD Instinct CDNA 2 / 3 / 4 (wave64). An MI250X lists as two devices (one per graphics compute die).
/// </summary>
internal static class HipKnownGpus
{
    /// <summary>Every known model.</summary>
    public static IReadOnlyList<HipKnownGpu> All { get; } =
    [
        new("rx-7900-xtx", "AMD Radeon RX 7900 XTX", "gfx1100", 96, 24),
        new("rx-7900-xt", "AMD Radeon RX 7900 XT", "gfx1100", 84, 20),
        new("radeon-pro-w7900", "AMD Radeon PRO W7900", "gfx1100", 96, 48),
        new("rx-7800-xt", "AMD Radeon RX 7800 XT", "gfx1101", 60, 16),
        new("rx-7600", "AMD Radeon RX 7600", "gfx1102", 32, 8),
        new("radeon-8060s", "AMD Radeon 8060S Graphics (Ryzen AI Max+ 395)", "gfx1151", 40, 128, Integrated: true),
        new("rx-9060-xt", "AMD Radeon RX 9060 XT", "gfx1200", 32, 16),
        new("rx-9070", "AMD Radeon RX 9070", "gfx1201", 56, 16),
        new("rx-9070-xt", "AMD Radeon RX 9070 XT", "gfx1201", 64, 16),
        new("radeon-ai-pro-r9700", "AMD Radeon AI PRO R9700", "gfx1201", 64, 32),
        new("mi210", "AMD Instinct MI210", "gfx90a", 104, 64),
        new("mi250x", "AMD Instinct MI250X", "gfx90a", 110, 64),
        new("mi300a", "AMD Instinct MI300A", "gfx942", 228, 128, Integrated: true),
        new("mi300x", "AMD Instinct MI300X", "gfx942", 304, 192),
        new("mi325x", "AMD Instinct MI325X", "gfx942", 304, 256),
        new("mi350x", "AMD Instinct MI350X", "gfx950", 256, 288),
        new("mi355x", "AMD Instinct MI355X", "gfx950", 256, 288),
    ];

    /// <summary>The model with <paramref name="id"/> (case-insensitive), or null.</summary>
    public static HipKnownGpu? Find(string id) => All.FirstOrDefault(g => string.Equals(g.Id, id, StringComparison.OrdinalIgnoreCase));
}
