namespace Sharplight.Hosting.Fit;

/// <summary>
/// One configuration of a model as the fit planner tries it: the load settings that change its footprint or where it goes, as
/// <see cref="FitSuggestions"/> varies them (not the hosted settings, <see cref="HostedModelSettings"/>). Hosts map their own
/// load options onto it and apply a suggestion's settings back.
/// </summary>
/// <param name="DeviceId">The device (a <see cref="FitDevice.Id"/>); null or an unknown id is the first device (the default).</param>
/// <param name="ContextLength">Context length per sequence in tokens.</param>
/// <param name="KvCacheType">KV cache element type: <c>f16</c>, <c>f32</c>, <c>q8_0</c>, <c>f8e4m3_b32</c> or <c>q4_0</c>.</param>
/// <param name="Slots">Concurrent sequences, each with a cache of its own.</param>
/// <param name="CpuOffload">Layers that do not fit the GPU run on the CPU.</param>
/// <param name="ExpertsOnDisk">With <paramref name="CpuOffload"/>: routed experts that fit neither the GPU nor system memory stay on disk.</param>
public sealed record FitConfiguration(string? DeviceId, int ContextLength, string KvCacheType = "f16", int Slots = 1, bool CpuOffload = false,
    bool ExpertsOnDisk = false);
