namespace Sharplight.Runtime;

/// <summary>What the compilations of one model did on one device (part of <see cref="ModelLoadStatistics"/>).</summary>
/// <param name="Device">The device's name (<see cref="DeviceInfo.Name"/>).</param>
/// <param name="Provider">The device's provider (<see cref="DeviceInfo.Provider"/>).</param>
/// <param name="Code">Kernels and pipelines of the model's compilations on the device.</param>
public sealed record DeviceLoadStatistics(string Device, string Provider, DeviceCodeStatistics Code);
