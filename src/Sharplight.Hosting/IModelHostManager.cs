using Sharplight.Hosting.Fit;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Hosting;

/// <summary>
/// Owns the <see cref="ModelHost"/> of an application and manages its models: registration from <see cref="HostedModelOptions"/>, load,
/// unload and removal, fit planning against the live device memory, and a status snapshot (free memory per device, loaded models, queue
/// depth, throughput) for health checks, dashboards and external cluster coordinators. Thread-safe.
/// </summary>
public interface IModelHostManager
{
    /// <summary>The model host: acquire leases on models from it (<see cref="ModelHost.AcquireAsync"/>).</summary>
    public ModelHost Host { get; }

    /// <summary>The devices models are placed on.</summary>
    public DeviceInventory Devices { get; }

    /// <summary>Registers a model; it loads on its first request, or now when it is not lazy and startup loading already happened.</summary>
    /// <param name="model">The model.</param>
    /// <returns>The effective settings it was registered with.</returns>
    /// <exception cref="ArgumentException">The model has no name or path, or no loader factory accepts it.</exception>
    /// <exception cref="InvalidOperationException">The name is already registered.</exception>
    public HostedModelSettings Register(HostedModelOptions model);

    /// <summary>The effective settings of a registered model, or null.</summary>
    /// <param name="name">The registered name.</param>
    public HostedModelSettings? Find(string name);

    /// <summary>Loads a model now (no-op when it is loaded).</summary>
    /// <param name="name">The registered name.</param>
    /// <param name="cancellationToken">Stops waiting.</param>
    /// <returns>A task that completes when the model is loaded.</returns>
    /// <exception cref="ModelNotFoundException">No model has this name.</exception>
    /// <exception cref="ModelDoesNotFitException">It cannot be made to fit.</exception>
    public Task LoadAsync(string name, CancellationToken cancellationToken = default);

    /// <summary>
    /// Cancels the model's load in progress (<see cref="ModelHost.CancelLoad"/>): it stops at its next check, releases what it allocated and
    /// leaves the model unloaded; requests waiting for it get <see cref="ModelLoadCanceledException"/>.
    /// </summary>
    /// <param name="name">The registered name.</param>
    /// <returns>Whether a load was in progress.</returns>
    public bool CancelLoad(string name);

    /// <summary>Unloads a model (it stays registered and reloads on demand); a load in progress is cancelled. See <see cref="ModelHost.UnloadAsync"/>.</summary>
    /// <param name="name">The registered name.</param>
    /// <param name="drainTimeout">How long running requests may take, or null for the host's default.</param>
    /// <param name="force">Cut running requests off after the timeout instead of throwing.</param>
    /// <param name="cancellationToken">Stops waiting.</param>
    /// <returns>False when it was not loaded.</returns>
    public Task<bool> UnloadAsync(string name, TimeSpan? drainTimeout = null, bool force = false, CancellationToken cancellationToken = default);

    /// <summary>Unloads a model and removes its registration.</summary>
    /// <param name="name">The registered name.</param>
    /// <param name="drainTimeout">How long running requests may take, or null for the host's default.</param>
    /// <param name="force">Cut running requests off after the timeout instead of throwing.</param>
    /// <param name="cancellationToken">Stops waiting.</param>
    /// <returns>False when it was not registered.</returns>
    public Task<bool> RemoveAsync(string name, TimeSpan? drainTimeout = null, bool force = false, CancellationToken cancellationToken = default);

    /// <summary>A snapshot of the devices, models and load.</summary>
    /// <returns>The status.</returns>
    public HostStatus GetStatus();

    /// <summary>
    /// Whether a model of <paramref name="footprint"/> would load on the devices <paramref name="device"/> names, against their live free
    /// memory, the reserve and the resident models (which the host may evict), as the host admits a load.
    /// </summary>
    /// <param name="footprint">The estimated footprint (e.g. <c>LlmModel.EstimateFootprint</c>).</param>
    /// <param name="device">The device specification (<see cref="DeviceSpecifications"/>); null = the default.</param>
    /// <param name="cpuOffload">Layers that do not fit may run on the CPU.</param>
    /// <param name="expertsOnDisk">Routed experts that do not fit host memory may stay on disk (with <paramref name="cpuOffload"/>).</param>
    /// <param name="memoryMode">
    /// Which memory counts as usable (<see cref="DeviceMemory.UsableBytes"/>, also for the <c>auto</c> device choice): the installed memory /
    /// capacity, or only what is free now; null = <see cref="ModelHostingOptions.FitMemory"/>.
    /// </param>
    /// <returns>The verdict and the figures behind it.</returns>
    public FitReport PlanFit(ModelFootprint footprint, string? device = null, bool cpuOffload = false, bool expertsOnDisk = false,
        FitMemoryMode? memoryMode = null);

    /// <summary>
    /// The same for a model that is not registered (and may not be downloaded): its footprint is read from its files with the settings it would be
    /// hosted with, and planned on its own device, CPU offload and experts-on-disk settings. Where
    /// the importer sizes a model from its start (<see cref="IModelImporter.OpenHeader"/>, e.g. GGUF) the start of every file is enough, so a partial
    /// download or the first megabytes of a file can be planned. No device is opened and nothing is registered.
    /// </summary>
    /// <param name="model">The model; <see cref="HostedModelOptions.Path"/> may name an incomplete file.</param>
    /// <param name="cancellationToken">Cancels reading the model.</param>
    /// <returns>The verdict and the figures behind it (<see cref="FitReport.Footprint"/> is the footprint read).</returns>
    /// <exception cref="ArgumentException">The model is invalid or no factory loads it.</exception>
    /// <exception cref="InvalidDataException">A file ends before the part that describes the model.</exception>
    /// <exception cref="NotSupportedException">No importer or architecture handles the model.</exception>
    public FitReport PlanFit(HostedModelOptions model, CancellationToken cancellationToken = default);

    /// <summary>
    /// The same as <see cref="PlanFit(HostedModelOptions, CancellationToken)"/> for opened sources instead of files, e.g. what an importer reads out of
    /// the first bytes of a download in memory. <see cref="HostedModelOptions.Path"/> only names the model.
    /// </summary>
    /// <param name="model">The model's settings.</param>
    /// <param name="sources">The model and its auxiliary sources; their resources are released.</param>
    /// <param name="cancellationToken">Cancels reading the model.</param>
    /// <returns>The verdict and the figures behind it.</returns>
    /// <exception cref="ArgumentException">The model is invalid or no factory loads it.</exception>
    /// <exception cref="NotSupportedException">No architecture handles the model.</exception>
    public FitReport PlanFit(HostedModelOptions model, ModelSourceSet sources, CancellationToken cancellationToken = default);

    /// <summary>
    /// Compiles a model for the devices it would load on, without loading or registering it, and stores both stages, the kernels (portable
    /// code) and the device code, where a later load of the model on these devices finds them: the artifact store, or the model's package
    /// (<see cref="ModelPrecompileOptions.StoreInPackage"/>). Works for every format the importers read (GGUF too). Uploads no weights;
    /// devices it had to open and the compilers' sessions are released before it returns (<see cref="Runtime.IExecutionProvider.TrimCompilers"/>).
    /// The devices are the ones <see cref="PlanFit(HostedModelOptions, CancellationToken)"/> names (for <c>auto</c>: chosen by the free memory now).
    /// </summary>
    /// <param name="model">The model with the settings it will be loaded with (context, slots, KV cache, device).</param>
    /// <param name="options">Progress and where to store, or null for the defaults.</param>
    /// <param name="cancellationToken">Cancels the compilation (also while kernels compile); stored code stays valid.</param>
    /// <returns>Counts per device.</returns>
    /// <exception cref="ArgumentException">The model is invalid, no factory loads it, or it is no package and <see cref="ModelPrecompileOptions.StoreInPackage"/> is set.</exception>
    /// <exception cref="NotSupportedException">The model's kind cannot be precompiled, its device is a remote worker, or no importer handles it.</exception>
    public Task<ModelPrecompileResult> PrecompileAsync(HostedModelOptions model, ModelPrecompileOptions? options = null, CancellationToken cancellationToken = default)
        => throw new NotSupportedException($"{GetType().Name} does not precompile models.");
}
