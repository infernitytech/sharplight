using Sharplight.Hosting;
using Sharplight.Hosting.Fit;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Native;

/// <summary>Writes the result structs of the model functions.</summary>
internal static unsafe class NativeResults
{
    /// <summary>A <c>sharplight_fit</c> of the report's primary device.</summary>
    public static NativeFit* Fit(FitReport report)
    {
        var primary = report.Devices.FirstOrDefault();
        return NativeResult.Write<NativeFit>([primary?.Device.Id, primary?.Device.Name], strings => new NativeFit
        {
            StructSize = (uint)sizeof(NativeFit),
            Verdict = (int)report.Verdict,
            LoadsAsConfigured = report.LoadsAsConfigured ? 1 : 0,
            RequiredBytes = Bytes(primary?.NeededBytes ?? report.Footprint.Total),
            AvailableBytes = Bytes(primary?.AvailableBytes ?? 0),
            FreeBytes = Bytes(primary?.Device.FreeBytes ?? 0),
            TotalBytes = Bytes(primary?.Device.TotalBytes ?? 0),
            ReserveBytes = Bytes(primary?.ReserveBytes ?? 0),
            WeightBytes = Bytes(report.Footprint.WeightBytes),
            KvBytes = Bytes(report.Footprint.StateBytes),
            ActivationBytes = Bytes(report.Footprint.ActivationBytes),
            CpuShare = report.CpuShare,
            DeviceId = (byte*)strings[0],
            DeviceName = (byte*)strings[1],
        });
    }

    /// <summary>A <c>sharplight_restart_required</c> of the losses that need a process restart (first one first).</summary>
    public static NativeRestartRequired* RestartRequired(IReadOnlyList<DeviceLostException> losses)
    {
        var first = losses.Count > 0 ? losses[0] : null;
        return NativeResult.Write<NativeRestartRequired>([first is null ? null : ModelHost.RestartDeviceKey(first), first?.Message], strings => new NativeRestartRequired
        {
            StructSize = (uint)sizeof(NativeRestartRequired),
            Required = first is null ? 0 : 1,
            DeviceCount = (uint)losses.Count,
            DeviceId = (byte*)strings[0],
            Reason = (byte*)strings[1],
        });
    }

    /// <summary>A <c>sharplight_precompile_result</c>.</summary>
    public static NativePrecompileResult* Precompile(ModelPrecompileResult result)
        => NativeResult.Write<NativePrecompileResult>([result.Devices.FirstOrDefault()?.DeviceId], strings => new NativePrecompileResult
        {
            StructSize = (uint)sizeof(NativePrecompileResult),
            DeviceCount = (uint)result.Devices.Count,
            Kernels = (ulong)result.Kernels,
            KernelsCompiled = (ulong)result.KernelsCompiled,
            DevicePrograms = (ulong)result.DevicePrograms,
            DeviceProgramsReused = result.DeviceProgramsReused ?? -1,
            DeviceCodeBytes = Bytes(result.Devices.Sum(d => d.DeviceCodeBytes)),
            DurationMs = (ulong)result.Duration.TotalMilliseconds,
            KernelsMs = (ulong)result.Devices.Sum(d => d.PortableTime.TotalMilliseconds),
            DeviceStageMs = (ulong)result.Devices.Sum(d => d.DeviceTime.TotalMilliseconds),
            DeviceId = (byte*)strings[0],
        });

    /// <summary>A <c>sharplight_model_info</c>.</summary>
    public static NativeModelInfo* Info(NativeModel model, (ModelState State, ModelInfo? Info, string? Error, string? Device) state)
    {
        var info = state.Info;
        bool loaded = state.State == ModelState.Loaded;
        var since = info?.LastUsed ?? info?.LoadedAt;
        long idle = loaded && since is { } at ? (long)(DateTimeOffset.UtcNow - at).TotalMilliseconds : 0;
        return NativeResult.Write<NativeModelInfo>([model.Options.Path, state.Device, state.State == ModelState.Failed ? state.Error : null], strings => new NativeModelInfo
        {
            StructSize = (uint)sizeof(NativeModelInfo),
            State = StateOf(state.State),
            ResidentBytes = Bytes(loaded ? info?.ResidentBytes ?? 0 : 0),
            EstimatedBytes = Bytes(info?.EstimatedBytes ?? 0),
            IdleMs = (ulong)Math.Max(0, idle),
            ActiveRequests = info?.ActiveLeases ?? 0,
            Path = (byte*)strings[0],
            DeviceId = (byte*)strings[1],
            Error = (byte*)strings[2],
        });
    }

    /// <summary>A <c>sharplight_load_statistics</c>, summed over the model's devices.</summary>
    public static NativeLoadStatistics* LoadStatistics(ModelLoadStatistics statistics)
    {
        var code = statistics.Code;
        return NativeResult.Write<NativeLoadStatistics>([], _ => new NativeLoadStatistics
        {
            StructSize = (uint)sizeof(NativeLoadStatistics),
            DeviceCount = (uint)statistics.Devices.Count,
            ReadingMs = Ms(statistics.TimeOf(LoadStage.Reading)),
            BuildingMs = Ms(statistics.TimeOf(LoadStage.Building)),
            PlacingMs = Ms(statistics.TimeOf(LoadStage.Placing)),
            CompilingMs = Ms(statistics.TimeOf(LoadStage.Compiling)),
            DeviceCompilingMs = Ms(statistics.TimeOf(LoadStage.DeviceCompiling)),
            UploadingMs = Ms(statistics.TimeOf(LoadStage.Uploading)),
            Kernels = Count(code.Kernels),
            KernelsFromCache = Count(code.KernelsFromCache),
            Pipelines = Count(code.Pipelines),
            PipelinesFromDeviceCode = Count(code.PipelinesFromDeviceCode),
            RejectedDeviceCode = Count(code.RejectedDeviceCode),
            PipelineMs = Ms(code.PipelineTime),
            ModelArtifactEntries = Count(statistics.ModelArtifactEntries),
        });
    }

    private static int StateOf(ModelState state) => state switch
    {
        ModelState.Loading => 1,
        ModelState.Loaded => 2,
        ModelState.Unloading => 3,
        ModelState.Failed => 4,
        _ => 0,
    };

    private static ulong Bytes(long value) => (ulong)Math.Max(0, value);

    private static ulong Count(long value) => (ulong)Math.Max(0, value);

    private static ulong Ms(TimeSpan time) => (ulong)Math.Max(0, time.TotalMilliseconds);
}
