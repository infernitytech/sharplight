using Sharplight.Runtime;

namespace Sharplight.Package;

/// <summary>
/// Progress of <see cref="PackageTools.PrecompileAsync"/> for one provider and device. The run's other messages (what was stored, why a device
/// failed) arrive as plain <see cref="PackageProgress"/>.
/// </summary>
/// <param name="Provider">The execution provider; empty for the final writing step.</param>
/// <param name="Device">The device (display name); empty for provider-level and writing steps.</param>
/// <param name="Stage">What is happening.</param>
/// <param name="Message">A short description (e.g. why a provider was skipped).</param>
/// <param name="Kernels">Kernel compilation progress during <see cref="PrecompileStage.Portable"/> (<see cref="LoadStage.Placing"/>,
/// <see cref="LoadStage.Compiling"/> with kernel counts; counts restart for every graph of the package), else <see langword="null"/>.</param>
public sealed record PrecompileProgress(string Provider, string Device, PrecompileStage Stage, string Message, LoadProgress? Kernels = null)
    : PackageProgress(Message);
