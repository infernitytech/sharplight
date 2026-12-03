using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>Memory and lifetime policy of a <see cref="ModelHost"/>.</summary>
public sealed class ModelHostOptions
{
    /// <summary>
    /// Bytes kept free in every memory pool for other applications (a model is only loaded when it fits with this much to spare), or null (default)
    /// for each pool's own estimate (<see cref="ReserveFor"/>: the device's <see cref="DeviceInfo.PlacementReserveBytes"/>, else 1 GiB).
    /// </summary>
    public long? ReserveBytes { get; set; }

    /// <summary>
    /// The bytes kept free in <paramref name="domain"/>: <see cref="ReserveBytes"/> when set, else the pool's
    /// <see cref="IMemoryDomain.PlacementReserveBytes"/> when it reports one, else <see cref="PlacementOptions.DefaultDeviceReserveBytes"/> (1 GiB).
    /// </summary>
    /// <param name="domain">The pool, or null for the default.</param>
    /// <returns>Bytes.</returns>
    public long ReserveFor(IMemoryDomain? domain)
        => ReserveBytes ?? (domain?.PlacementReserveBytes is > 0 and var reported ? reported : PlacementOptions.DefaultDeviceReserveBytes);
    /// <summary>At most this many models loaded at once (0 = no limit); loading another evicts the least recently used idle one.</summary>
    public int MaxLoadedModels { get; set; }
    /// <summary>Unload models that served nothing for this long (null = never).</summary>
    public TimeSpan? IdleTimeout { get; set; }
    /// <summary>How often the idle sweep runs.</summary>
    public TimeSpan IdleCheckInterval { get; set; } = TimeSpan.FromSeconds(10);
    /// <summary>How long an admin unload waits for running requests before it gives up (or cuts them off when forced).</summary>
    public TimeSpan UnloadDrainTimeout { get; set; } = TimeSpan.FromSeconds(30);
    /// <summary>Clock and timers (replace for deterministic tests).</summary>
    public TimeProvider Time { get; set; } = TimeProvider.System;
    /// <summary>Receives load / unload / eviction messages.</summary>
    public Action<string>? Log { get; set; }
    /// <summary>
    /// On-demand registration: called (outside the host's locks) for a name that is not registered when a model is acquired; a
    /// returned registration is registered under that name and loaded like any other (e.g. a model of a local store, ollama-style).
    /// Null, or a null result, keeps the name unknown (<see cref="ModelNotFoundException"/>). The registration's name must equal
    /// the requested one.
    /// </summary>
    public Func<string, ModelRegistration?>? Resolve { get; set; }
    /// <summary>
    /// Called (outside the host's locks) with the model's name after the host unloaded a model whose device was lost
    /// (<see cref="LoadedModel.DeviceLost"/>), before it is loaded again: the owner of the devices retires the lost one here
    /// (<see cref="Runtime.DevicePool.Retire"/>), so that the reload opens a new device. Exceptions are logged and otherwise ignored.
    /// </summary>
    public Action<string, Runtime.DeviceLostException>? DeviceLost { get; set; }
    /// <summary>
    /// Called (outside the host's locks) once per device when a device loss needs a process restart (<see cref="ModelHost.RestartRequired"/>,
    /// <see cref="Runtime.DeviceLostException.RequiresRestart"/>), e.g. to exit the process so that systemd / Kubernetes start it again.
    /// Exceptions are logged and otherwise ignored.
    /// </summary>
    public Action<Runtime.DeviceLostException>? RestartRequired { get; set; }
}
