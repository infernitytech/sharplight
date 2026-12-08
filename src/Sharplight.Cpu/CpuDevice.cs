using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>The host CPU as a compute device.</summary>
internal sealed class CpuDevice : IComputeDevice
{
    private readonly DeviceOptions? _options;

    internal CpuDevice(DeviceInfo info, DeviceOptions? options, int? defaultThreads = null, IImageDecoder? imageDecoder = null)
    {
        Info = info;
        _options = options;
        ImageDecoder = imageDecoder;
        EnabledFeatures = DeviceFeatures.Effective(info.Features, options?.DisabledFeatures);
        if (options?.Threads is { } typed)
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(typed, 1, nameof(options.Threads));
            CpuParallel.Threads = typed;
        }
        else if (defaultThreads is > 0)
        {
            CpuParallel.Threads = defaultThreads.Value;
        }
    }

    public DeviceInfo Info { get; }

    /// <summary>The decoder of the <c>ImageDecode</c> op the provider was created with, or null (the op is then unsupported).</summary>
    internal IImageDecoder? ImageDecoder { get; }

    /// <summary>The collector of product input statistics the device was opened with (<see cref="DeviceOptions.MatMulInputStatistics"/>), or null.</summary>
    internal MatMulInputStatistics? MatMulInputStatistics => _options?.MatMulInputStatistics;

    /// <summary>
    /// State buffers per compiled graph (<see cref="CompileOptions.StateScope"/>): the first segment of the graph that uses a state allocates
    /// (and owns) its buffer, the later ones reuse it.
    /// </summary>
    internal System.Runtime.CompilerServices.ConditionalWeakTable<object, Dictionary<Models.StateDefinition, Buf>> SharedStates { get; } = new();

    /// <summary>The transient activations' memory per compiled graph (<see cref="CompileOptions.StateScope"/>), shared by its segments.</summary>
    internal System.Runtime.CompilerServices.ConditionalWeakTable<object, CpuSharedArena> SharedArenas { get; } = new();

    public IReadOnlySet<string> EnabledFeatures { get; }

    /// <summary>Weights from mapped files are used in place anyway; copies (non-mapped sources, f32 conversions) are shared.</summary>
    public bool SharesWeights => true;

    /// <summary>Weights whose source is memory mapped are read in place (<c>CpuCompiledSegment.LoadWeight</c>), so they are reclaimable page cache.</summary>
    public bool UsesMappedWeightsInPlace => true;

    public long AvailableMemory
    {
        get
        {
            // Memory freed by disposed segments that glibc still holds counts as used in the cgroup's figures (#1632).
            NativeHeapTrim.TrimPending();
            // Bounded by the container's (or Windows job's) memory limit, which the machine's figures do not show.
            long available = HostCpuInfo.AvailableMemory() ?? Info.TotalMemory;
            return _options?.MemoryBudget is { } budget ? Math.Min(budget, available) : available;
        }
    }

    internal static DeviceInfo DescribeHost()
    {
        var capabilities = new Dictionary<string, string>
        {
            ["threads"] = Environment.ProcessorCount.ToString(),
            ["arch"] = RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant(),
            ["avx2"] = Flag(Avx2.IsSupported),
            ["avx512"] = Flag(Avx512F.IsSupported),
            ["avx512bw"] = Flag(Avx512BW.IsSupported),
            ["fma"] = Flag(Fma.IsSupported),
            ["f16c"] = Flag(Avx2.IsSupported),
            ["avx_vnni"] = Flag(AvxVnni.IsSupported),
            ["avx512_vnni"] = Flag(AvxVnni.V512.IsSupported),
            ["isa"] = CpuIsa.Name(CpuIsa.Level),
            // The host's own tier: "isa" is lower where SHARPLIGHT_CPU_ISA caps it, and tiers round differently (VNNI vs pmaddubsw
            // int-dot products), so a capped process gives other logits than an uncapped one on the same host (#897).
            ["isa_detected"] = CpuIsa.Name(CpuIsa.Detected),
            ["vector_bits"] = Vector512.IsHardwareAccelerated ? "512" : Vector256.IsHardwareAccelerated ? "256" : "128",
        };
        if (CpuTopology.PerformanceCpus is { } performanceCpus)
        {
            capabilities["performance_cores"] = performanceCpus.Length.ToString();
        }

        if (NativeCpuLibrary.FileName is not null)
        {
            // Whether the native SME / AMX kernel library loaded ("loaded") or why not (#2390: a C API host can check where it was searched).
            capabilities["native_cpu_library"] = NativeCpuLibrary.TryOpen(out _) ?? "loaded";
        }

        if (AdvSimd.Arm64.IsSupported)
        {
            capabilities["neon"] = Flag(true);
            capabilities["dotprod"] = Flag(Dp.IsSupported);
            capabilities["rdm"] = Flag(Rdm.IsSupported);
        }

        long total = HostCpuInfo.TotalMemory() ?? GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        return new DeviceInfo
        {
            Provider = CpuProvider.ProviderName,
            Index = 0,
            Name = HostCpuInfo.ModelName(),
            Kind = DeviceKind.Cpu,
            TotalMemory = total,
            Vendor = HostCpuInfo.Vendor(),
            Driver = RuntimeInformation.FrameworkDescription,
            Capabilities = capabilities,
            Features = DetectFeatures(),
        };
    }

    /// <summary>
    /// Provider-neutral features of the host: <see cref="DeviceFeatures.IntDot"/> when the kernels have packed int8 dot products
    /// (AVX2 <c>vpmaddubsw</c>, VNNI, SSSE3 <c>pmaddubsw</c> or Arm64 <c>sdot</c>), which enables the quantized-activation matmul for quantized weights, and
    /// <see cref="DeviceFeatures.ChannelsLast"/> with any vector tier (the channels-last conv kernels exist for 512-, 256- and
    /// 128-bit vectors and NEON; the scalar reference tier keeps NCHW).
    /// </summary>
    private static HashSet<string> DetectFeatures()
    {
        var features = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (CpuIsa.HasPackedIntDot)
        {
            features.Add(DeviceFeatures.IntDot);
        }

        if (CpuIsa.Use128)
        {
            features.Add(DeviceFeatures.ChannelsLast);
        }

        return features;
    }

    private static string Flag(bool supported) => supported ? "true" : "false";

    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => new CpuCompiledSegment(segment, options, this);

    public OpSupport Supports(Node node) => node.Op.Name == "ImageDecode" && ImageDecoder is null
        ? OpSupport.No(MissingImageDecoder)
        : CpuOpSupport.Check(node);

    /// <summary>Why the <c>ImageDecode</c> op can't run on a device without an <see cref="IImageDecoder"/>.</summary>
    internal const string MissingImageDecoder =
        "ImageDecode needs an image decoder: register the ONNX importer (AddOnnxImporter) with AddCpuProvider, or pass an IImageDecoder (OnnxImageDecoder) to the CpuProvider constructor";

    public void Dispose()
    {
    }
}
