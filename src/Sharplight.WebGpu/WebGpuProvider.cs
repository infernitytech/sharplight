using System.Collections.Concurrent;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.WebGpu.Interop;

namespace Sharplight.WebGpu;

/// <summary>
/// WebGPU execution provider (first part, #2093): the provider-neutral kernel library (Slang) compiled to WGSL, with pointers emulated
/// as storage buffer slots and byte offsets (<see cref="WgslSourceRewriter"/>), run through the standard webgpu.h C API. On the
/// desktop that is wgpu-native or Dawn (<see cref="WebGpuProviderOptions.LibraryPath"/>); browser WebAssembly (emdawnwebgpu) follows.
/// It lists the adapter the implementation offers (WebGPU has one per request: the high-performance one, or the fallback adapter with
/// <see cref="WebGpuProviderOptions.ForceFallbackAdapter"/>), compiles its kernels for the adapter's subgroups (native ones of a fixed size, logical ones where the size varies, none without
/// subgroup operations; #2131), and compiles models for a
/// WebGPU profile without a device (<see cref="CompilePortableAsync"/>).
/// </summary>
public sealed class WebGpuProvider : IExecutionProvider
{
    /// <summary>The provider name used in <see cref="DeviceInfo.Provider"/> and for <see cref="ExecutionProviderCatalog.TryFind"/>.</summary>
    public const string ProviderName = "webgpu";

    private const long DefaultMemoryBytes = 8L << 30;

    private static readonly ConcurrentDictionary<bool, Lazy<(WebGpuAdapterSummary? Summary, string? Error)>> s_adapters = new();

    private readonly WebGpuProviderOptions _options;

    /// <summary>A provider with <paramref name="options"/>.</summary>
    /// <param name="options">Provider options, or <see langword="null"/> for the defaults.</param>
    /// <exception cref="InvalidOperationException"><see cref="WebGpuProviderOptions.LibraryPath"/> differs from the library this process already loaded.</exception>
    public WebGpuProvider(WebGpuProviderOptions? options = null)
    {
        _options = options ?? new WebGpuProviderOptions();
        WebGpuLibrary.Configure(_options.LibraryPath);
    }

    /// <inheritdoc />
    public string Name => ProviderName;

    private long MemoryBytes => _options.MemoryBytes > 0 ? _options.MemoryBytes : DefaultMemoryBytes;

    /// <summary>The adapter of this process (opened once per fallback choice, then closed: only its description is kept).</summary>
    private (WebGpuAdapterSummary? Summary, string? Error) Adapter
    {
        get
        {
            var (summary, error) = s_adapters.GetOrAdd(_options.ForceFallbackAdapter,
                fallback => new Lazy<(WebGpuAdapterSummary?, string?)>(() => Describe(fallback))).Value;
            return (summary is null ? null : summary with { RequestedSubgroupSize = RequestedSubgroupSize }, error);
        }
    }

    // WebGpuProviderOptions.SubgroupSize, else SHARPLIGHT_WEBGPU_SUBGROUP_SIZE (a measurement override).
    private int? RequestedSubgroupSize => _options.SubgroupSize ?? FeatureToggles.ReadInt("SHARPLIGHT_WEBGPU_SUBGROUP_SIZE");

    private static (WebGpuAdapterSummary? Summary, string? Error) Describe(bool fallback)
    {
        try
        {
            if (!WebGpuContext.TryCreate(fallback, out var context, out string? error))
            {
                return (null, error);
            }

            using (context)
            {
                var (min, max) = context!.ProbeSubgroupSize();
                return (new WebGpuAdapterSummary(context.AdapterInfo, context.Limits, context.HasF16, context.HasSubgroups, min, max)
                {
                    PackedIntDot = context.HasPackedIntDot,
                }, null);
            }
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return (null, "webgpu.h library (wgpu-native or Dawn) not found: " + e.Message);
        }
        catch (WebGpuException e)
        {
            return (null, e.Message);
        }
    }

    /// <inheritdoc />
    public ProviderAvailability CheckAvailability()
    {
        var (summary, error) = Adapter;
        if (summary is null)
        {
            return ProviderAvailability.Unavailable(error ?? "No WebGPU adapter.");
        }

        return summary.Unsupported is { } why
            ? ProviderAvailability.Unavailable($"WebGPU adapter {summary.Name}: {why}.")
            : ProviderAvailability.Available($"{summary.Name} ({summary.Info.BackendType}), {summary.SubgroupDescription}");
    }

    /// <inheritdoc />
    /// <remarks>The adapter WebGPU offers (index 0) when the kernels can run on it; empty otherwise.</remarks>
    public IReadOnlyList<DeviceInfo> GetDevices()
        => Adapter.Summary is { Unsupported: null } summary ? [summary.ToDeviceInfo(0, MemoryBytes)] : [];

    /// <inheritdoc />
    public IComputeDevice OpenDevice(DeviceInfo device, DeviceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(device);
        if (device.Provider != Name)
        {
            throw new ArgumentException($"Device belongs to provider '{device.Provider}'.", nameof(device));
        }

        if (Adapter.Summary is not { Unsupported: null } summary || device.Index != 0)
        {
            throw new ArgumentException($"No usable WebGPU device {device.Index}: {(Adapter.Summary?.Unsupported ?? Adapter.Error ?? "no adapter")}.", nameof(device));
        }

        if (!WebGpuContext.TryCreate(_options.ForceFallbackAdapter, out var context, out string? error))
        {
            throw new InvalidOperationException("Could not open the WebGPU device: " + error);
        }

        try
        {
            return new WebGpuDevice(context!, summary, summary.ToDeviceInfo(0, MemoryBytes), options ?? new DeviceOptions(), _options.DisableUniformityAnalysis);
        }
        catch
        {
            context!.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    /// <remarks>WGSL source per kernel, compiled by the WebGPU implementation when the pipeline is created.</remarks>
    public string? PortableCodeFormat => WebGpuCodeGenerator.CodeFormat;

    /// <inheritdoc />
    public bool CanCompileFor(DeviceProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        return profile.Provider == Name && WebGpuCodeGenerator.TryParseCodeTarget(profile.CodeTarget, out _, out _, out _);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Runs the workload on a compile-only device of the profile, which lowers every segment and compiles its kernels to WGSL without a
    /// device or a WebGPU implementation. The kernels of the model are the entries <c>kernel/&lt;content hash&gt;</c>.
    /// </remarks>
    public Task<PortableCodeSet> CompilePortableAsync(PortableCompilationRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Target is not { } profile)
        {
            return Task.FromResult(PortableCodeSet.Empty(Name));
        }

        if (!CanCompileFor(profile))
        {
            throw new NotSupportedException($"The WebGPU provider generates WGSL for a code target wgsl_sg<N>_s<slots>; cannot compile for {profile}.");
        }

        return Task.Factory.StartNew(() =>
        {
            using var device = new WebGpuProfileDevice(profile, request.DeviceOptions ?? new DeviceOptions());
            var artifacts = new CompilationArtifacts(request.Stored);
            request.Workload(device, artifacts, cancellationToken);
            return artifacts.PortableCodeFor(device);
        }, cancellationToken, TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>Empty: WGSL is compiled by the WebGPU implementation when a pipeline is created.</remarks>
    public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(portable);
        return Task.FromResult(DeviceCodeSet.Empty(Name, device.Info.Name));
    }

    /// <inheritdoc />
    /// <remarks>Releases the global sessions of the idle Slang workers.</remarks>
    public void TrimCompilers() => SlangWorkerPool.Shared.Trim();

    /// <inheritdoc />
    /// <remarks>Does nothing: devices own their WebGPU objects.</remarks>
    public void Dispose()
    {
    }
}
