using Sharplight.Runtime;

namespace Sharplight.Hosting;

/// <summary>How <see cref="IModelHostManager.PrecompileAsync"/> precompiles a model.</summary>
public sealed class ModelPrecompileOptions
{
    /// <summary>
    /// Receives the progress: <see cref="LoadStage.Reading"/>, <see cref="LoadStage.Building"/>, <see cref="LoadStage.Placing"/>,
    /// <see cref="LoadStage.Compiling"/> (kernels, <see cref="LoadProgress.Cached"/> = found stored) and <see cref="LoadStage.DeviceCompiling"/>,
    /// per device. Reports come from worker threads. Null = none.
    /// </summary>
    public IProgress<LoadProgress>? Progress { get; init; }

    /// <summary>
    /// Writes both stages into the model's <c>.slm</c> package instead of the artifact store, as <c>sharplight-convert precompile</c> does;
    /// the model must be a package. Default: the artifact store (<see cref="IComputeDevice.ArtifactStore"/>), which works for every format.
    /// </summary>
    public bool StoreInPackage { get; init; }
}
