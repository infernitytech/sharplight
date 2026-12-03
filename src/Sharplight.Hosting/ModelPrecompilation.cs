using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Runtime;

namespace Sharplight.Hosting;

/// <summary>
/// One <see cref="IModelHostManager.PrecompileAsync"/>: per target device the portable stage on a compile-only device of its profile
/// (<see cref="IExecutionProvider.CompilePortableAsync"/>), then the device stage on the device itself, the inventory's when it is open,
/// else one opened for the call and closed again.
/// </summary>
/// <param name="context">The model's settings and services.</param>
/// <param name="factory">The model's loader factory.</param>
/// <param name="devices">The inventory.</param>
/// <param name="options">Progress and where to store.</param>
internal sealed class ModelPrecompilation(HostedModelLoadContext context, IHostedModelLoaderFactory factory, DeviceInventory devices, ModelPrecompileOptions options)
{
    /// <summary>Runs it for <paramref name="targets"/>.</summary>
    public async Task<ModelPrecompileResult> RunAsync(IReadOnlyList<HostDevice> targets, CancellationToken cancellationToken)
    {
        var settings = context.Settings;
        if (options.StoreInPackage && !ModelPackage.IsPackage(settings.Path))
        {
            throw new ArgumentException($"'{settings.Path}' is no .slm package; precompile it into the artifact store instead.", nameof(options));
        }

        var stopwatch = Stopwatch.StartNew();
        var loader = context.Services.GetRequiredService<ModelLoader>();
        var sources = loader.Open(settings.Path);
        var providers = new HashSet<IExecutionProvider>();
        try
        {
            var results = new List<DevicePrecompileCounts>();
            foreach (var target in targets)
            {
                providers.Add(target.Provider);
                results.Add(await CompileAsync(target, sources.Primary.Artifacts, cancellationToken).ConfigureAwait(false));
            }

            return new ModelPrecompileResult { Devices = results, Duration = stopwatch.Elapsed, StoredInPackage = options.StoreInPackage };
        }
        finally
        {
            foreach (var resource in sources.Auxiliary.Values.Prepend(sources.Primary).SelectMany(source => source.OwnedResources))
            {
                resource.Dispose();
            }

            foreach (var provider in providers)
            {
                provider.TrimCompilers();
            }
        }
    }

    private async Task<DevicePrecompileCounts> CompileAsync(HostDevice target, IArtifactSetStore? stored, CancellationToken cancellationToken)
    {
        var provider = target.Provider;
        var counts = new DevicePrecompileCounts { DeviceId = target.Id, DeviceName = target.Name };
        if (provider.PortableCodeFormat is null)
        {
            // Kernels built into the provider (the CPU): nothing to precompile.
            return counts;
        }

        var opened = devices.FindOpened(target);
        var own = opened is null ? provider.OpenDevice(target.Info, devices.OptionsFor(target)) : null;
        var device = opened ?? own!;
        try
        {
            var profile = device.CreateProfile();
            if (profile is null || !provider.CanCompileFor(profile))
            {
                return counts;
            }

            var fallback = context.Settings.CpuOffload && target.IsGpu && devices.Cpu is { } cpu ? new DeviceSlot { Device = devices.Open(cpu) } : null;
            IReadOnlyList<ArtifactSet> recorded = [];
            var request = new PortableCompilationRequest(profile, (compileDevice, artifacts, token) =>
            {
                factory.Compile(context, new DevicePlacement([new DeviceSlot { Device = compileDevice }], fallback), artifacts, options.Progress, token);
                recorded = artifacts.Recorded;
            })
            {
                Stored = stored,
                DeviceOptions = devices.OptionsFor(target),
            };
            var portableTime = Stopwatch.StartNew();
            var portable = await provider.CompilePortableAsync(request, cancellationToken).ConfigureAwait(false);
            portableTime.Stop();
            var code = recorded.FirstOrDefault(set => ArtifactDescriptor.Get(set.Descriptor, ArtifactDescriptorKeys.Tier) == ArtifactTiers.Code);
            counts = counts with
            {
                Kernels = code?.Entries.Count ?? 0,
                KernelsFromModel = code?.FallbackHits ?? 0,
                KernelsFromStore = code?.SharedHits ?? 0,
                PortableTime = portableTime.Elapsed,
            };
            var deviceTime = Stopwatch.StartNew();
            if (options.StoreInPackage)
            {
                var deviceCode = await provider.CompileDeviceSpecificAsync(device, portable, cancellationToken).ConfigureAwait(false);
                var sets = new CodeSet[] { portable, deviceCode }.Where(set => !set.IsEmpty).Select(set => set.ToArtifactSet()).ToList();
                if (sets.Count > 0)
                {
                    context.Services.GetRequiredService<PackageTools>().AddArtifacts(context.Settings.Path, sets, cancellationToken: cancellationToken);
                }

                return counts with
                {
                    DevicePrograms = deviceCode.IsEmpty ? 0 : portable.Entries.Count,
                    DeviceProgramsReused = deviceCode.ReusedEntries,
                    DeviceCodeBytes = deviceCode.TotalBytes,
                    DeviceTime = deviceTime.Elapsed,
                };
            }

            var storage = await provider.StoreDeviceCodeAsync(device, portable, stored, options.Progress, cancellationToken).ConfigureAwait(false);
            return counts with
            {
                DevicePrograms = storage.Kernels,
                DeviceProgramsReused = storage.Reused,
                DeviceCodeBytes = storage.Bytes,
                DeviceTime = deviceTime.Elapsed,
            };
        }
        finally
        {
            own?.Dispose();
        }
    }
}
