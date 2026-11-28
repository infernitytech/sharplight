namespace Sharplight.Runtime;

/// <summary>The result of <see cref="IOfflineDeviceCodeCompiler.CompileWithDeviceCodeAsync"/>: both tiers compiled for a profile.</summary>
/// <param name="Portable">The portable code (code tier).</param>
/// <param name="DeviceCode">The device code for the profile's architecture (binary tier).</param>
public sealed record OfflineCodeSets(PortableCodeSet Portable, DeviceCodeSet DeviceCode);
