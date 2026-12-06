using System.Diagnostics;
using Sharplight.Models;

namespace Sharplight.Runtime.Experts;

/// <summary>
/// Routed experts left on disk (<see cref="Tasks.TaskLoadOptions.Experts"/>): when the experts a placement puts on the CPU do not fit host
/// memory, they stay in the model file and the CPU reads the ones a pass selects into a cache of fixed-size slots (one expert of one weight
/// each, the least used evicted first: <see cref="ExpertSlotPool"/>) through an <see cref="IExpertReader"/> (io_uring on Linux, else positional reads on threads),
/// bypassing the page cache. The weights' bytes are used as stored, so the results equal those of the resident experts. One store serves
/// every compiled graph of a model; it decides once, from the first placement that puts experts on the CPU, whether they go to disk and how
/// large the cache is.
/// </summary>
/// <remarks>Thread-safe. Dispose it after the compiled models that use it.</remarks>
public sealed unsafe class ExpertStore : IDisposable
{
    /// <summary>Environment variable of the host memory kept free beside the cache, in MiB (default 4096).</summary>
    public const string HostReserveVariable = "SHARPLIGHT_EXPERT_HOST_RESERVE_MIB";

    /// <summary>Largest single read: larger experts are read in pieces, which keeps more of the device's queue busy.</summary>
    private const long MaxReadBytes = 8L << 20;

    /// <summary>The smallest cache the store sizes for itself.</summary>
    private const long MinCacheBytes = 1L << 30;

    /// <summary>Slots of a pool at least, whatever the budget.</summary>
    private const int MinPoolSlots = 64;

    /// <summary>Rows per pass that the CPU's fused small-pass path takes at once (all their experts are held together).</summary>
    private const int SmallPassRows = 4;

    /// <summary>Experts the read-speed probe reads at most.</summary>
    private const int ProbeExperts = 16;

    /// <summary>Single reads, one at a time, the tuning probe times.</summary>
    private const int ProbeSingleReads = 8;

    private readonly Lock _lock = new();
    private readonly IExpertReader _reader;
    private readonly bool _ownsReader;
    private readonly bool _tunesReader;
    private readonly Action<string>? _log;
    private readonly StreamWriter? _trace = OpenTrace();
    private readonly Dictionary<(string Path, long Offset), DiskExpertTensor> _tensors = [];
    private readonly Dictionary<string, IExpertFile> _files = new(StringComparer.Ordinal);
    private readonly Dictionary<string, List<DiskExpertTensor>> _groups = new(StringComparer.Ordinal);
    private readonly List<ExpertSlotPool> _pools = [];
    /// <summary>Devices that copy from the cache slots (<see cref="PinFor"/>): page-lock and release a range of host memory.</summary>
    private readonly List<(object Device, Func<nint, long, bool> Pin, Action<nint> Unpin)> _pinners = [];
    /// <summary>The pools each device holds page-locked.</summary>
    private readonly Dictionary<object, HashSet<ExpertSlotPool>> _pinned = [];
    private bool _decided;
    private bool _layoutStale;
    private bool _estimateLogged;
    private long _clock;
    private long _hits;
    private long _misses;
    private long _prefetched;
    private long _readAhead;
    private long _predictions;
    /// <summary>Predictions waiting for the next <see cref="Acquire"/> to submit their reads behind its own.</summary>
    private readonly List<PendingPrediction> _pendingPredictions = [];
    private long _chunkPredictions;
    private long _predictedReads;
    private long _predictedUsed;
    private long _evictions;
    private long _bytesRead;
    private long _readWaitTicks;
    /// <summary>Experts used (<c>_misses + _readAhead</c>) at the last <see cref="PredictsPass"/>.</summary>
    private long _gateMark;
    private readonly PredictionGateState _gate = new();
    private long _gatedPasses;
    private long _skippedPasses;
    private bool _disposed;

    /// <summary>Creates a store.</summary>
    /// <param name="cacheBytes">
    /// Bytes of host memory for the cache, or null to size it from the host's free memory. A size below the experts the placement puts on the
    /// CPU leaves them on disk even when they would fit.
    /// </param>
    /// <param name="reader">The reader, or null for <see cref="ExpertReaders.CreateDefault"/> (then owned by the store).</param>
    /// <param name="log">Receives the decision and the speed estimate, or null.</param>
    public ExpertStore(long? cacheBytes = null, IExpertReader? reader = null, Action<string>? log = null)
        : this(cacheBytes, reader ?? ExpertReaders.CreateDefault(log), reader is null, reader is null, log)
    {
    }

    /// <summary>Creates a store that may tune a reader it does not own (tests).</summary>
    /// <param name="cacheBytes">As in the public constructor.</param>
    /// <param name="reader">The reader.</param>
    /// <param name="ownsReader">Whether the store disposes the reader.</param>
    /// <param name="tunesReader">Whether the probe widens the reader and picks the prediction's ranks (<see cref="ExpertReadTuning"/>).</param>
    /// <param name="log">As in the public constructor.</param>
    internal ExpertStore(long? cacheBytes, IExpertReader reader, bool ownsReader, bool tunesReader, Action<string>? log)
    {
        RequestedCacheBytes = cacheBytes;
        _log = log;
        _ownsReader = ownsReader;
        _tunesReader = tunesReader;
        _reader = reader;
    }

    /// <summary>
    /// The store for a load with <see cref="Tasks.ExpertOptions.OnDisk"/> and a CPU fallback device, or null otherwise (the experts then
    /// stay memory-mapped).
    /// </summary>
    internal static ExpertStore? ForLoad(Tasks.TaskLoadOptions options)
        => options.Experts.OnDisk && options.Fallback is { Device.Info.Kind: DeviceKind.Cpu } ? Create(options.Experts, options.Log) : null;

    /// <summary>
    /// A store that owns and tunes its reader (<see cref="ExpertReaders.CreateDefault"/> of the options' reader kind and depth), as loads
    /// (<see cref="ForLoad"/>) and hosts of remote segments (Sharplight Server's segment workers, which pass it as
    /// <see cref="CompileOptions.DiskExperts"/> to the segments they compile) build it. The process-wide overrides of the
    /// <c>SHARPLIGHT_EXPERT_*</c> toggles apply.
    /// </summary>
    /// <returns>The store; the caller disposes it after the compilations that use it.</returns>
    /// <param name="options">The cache size, reader, read depth, prediction, host reserve, eviction policy and prefill settings.</param>
    /// <param name="log">As in the public constructor.</param>
    /// <exception cref="ArgumentOutOfRangeException">The read depth is below 1 or the prediction layers out of range.</exception>
    public static ExpertStore Create(Tasks.ExpertOptions options, Action<string>? log)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentOutOfRangeException.ThrowIfLessThan(options.ReadDepth ?? 1, 1, nameof(options.ReadDepth));
        ArgumentOutOfRangeException.ThrowIfNegative(options.PredictionLayers, nameof(options.PredictionLayers));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(options.PredictionLayers, ExpertPrediction.MaxLayers, nameof(options.PredictionLayers));
        ArgumentOutOfRangeException.ThrowIfNegative(options.HostReserveBytes ?? 0, nameof(options.HostReserveBytes));
        var reader = ExpertReaders.CreateDefault(log, options.ReadDepth, ProcessOverrides.ExpertReader ?? options.Reader);
        return new ExpertStore(options.CacheBytes, reader, ownsReader: true, tunesReader: true, log)
        {
            ReadDepth = options.ReadDepth,
            PredictionLayers = options.PredictionLayers,
            PrefillsOnDevices = options.PrefillOnDevices,
            HostReserveBytes = ProcessOverrides.ExpertHostReserveBytes ?? options.HostReserveBytes ?? DefaultHostReserveBytes,
            CachePolicy = ProcessOverrides.ExpertCachePolicy ?? options.CachePolicy,
        };
    }

    /// <summary>Host memory kept free beside the cache when <see cref="Tasks.ExpertOptions.HostReserveBytes"/> is not set: 4 GiB.</summary>
    public const long DefaultHostReserveBytes = 4L << 30;

    /// <summary>
    /// Host memory kept free beside the cache when it is sized from the free memory (<see cref="Tasks.ExpertOptions.HostReserveBytes"/>):
    /// <see cref="DefaultHostReserveBytes"/> unless the load or <c>SHARPLIGHT_EXPERT_HOST_RESERVE_MIB</c> set another.
    /// </summary>
    public long HostReserveBytes { get; init; } = ProcessOverrides.ExpertHostReserveBytes ?? DefaultHostReserveBytes;

    /// <summary>How the cache picks the expert to evict (<see cref="Tasks.ExpertOptions.CachePolicy"/>).</summary>
    public ExpertCachePolicy CachePolicy { get; init; } = ProcessOverrides.ExpertCachePolicy ?? ExpertCachePolicy.Frequency;

    /// <summary>
    /// The reads in flight asked for (<see cref="Tasks.ExpertOptions.ReadDepth"/>), or null: the reader's default, which the store's
    /// probe widens where the drive has a latency per read (<see cref="ExpertReadTuning"/>). A depth asked for is kept.
    /// </summary>
    public int? ReadDepth { get; init; }

    /// <summary>
    /// How many routed layers ahead the graphs of the experts on disk predict and read the experts (<see cref="Tasks.ExpertOptions.PredictionLayers"/>):
    /// 0 none, 1 (default) the next layer, 2 also the layer after it. <c>SHARPLIGHT_EXPERT_PREDICT</c> / <c>SHARPLIGHT_EXPERT_PREDICT_AHEAD</c>
    /// override it (<see cref="ExpertPrediction"/>).
    /// </summary>
    public int PredictionLayers { get; init; } = 1;

    /// <summary>
    /// Whether GPUs that copy from the cache's slots (<see cref="IComputeDevice.StreamsFromExpertCache"/>) run large passes (prefill) of the
    /// layers with experts on disk, streaming each pass's experts from the slots chunk by chunk into a whole bank (default). False keeps
    /// those passes on the CPU, as before round 14 (#269); <see cref="Tasks.ExpertOptions.PrefillOnDevices"/>.
    /// </summary>
    public bool PrefillsOnDevices { get; init; } = true;

    /// <summary>The cache size asked for, or null.</summary>
    public long? RequestedCacheBytes { get; }

    /// <summary>Whether experts were left on disk (decided by the first placement with experts on the CPU).</summary>
    public bool IsActive { get; private set; }

    /// <summary>The cache budget in bytes once <see cref="IsActive"/>.</summary>
    public long CacheBytes { get; private set; }

    /// <summary>The reader's name (<see cref="IExpertReader.Name"/>).</summary>
    public string ReaderName => _reader.Name;

    /// <summary>Bytes of the routed experts read from disk.</summary>
    public long DiskBackedBytes
    {
        get
        {
            lock (_lock)
            {
                return _tensors.Values.Sum(t => t.StoredExpertBytes * t.Experts);
            }
        }
    }

    /// <summary>Expert weights read from disk.</summary>
    public int DiskBackedWeights
    {
        get
        {
            lock (_lock)
            {
                return _tensors.Count;
            }
        }
    }

    /// <summary>Read throughput the store measured when it laid out its cache, in bytes per second, or null before that.</summary>
    public double? MeasuredReadBytesPerSecond { get; private set; }

    /// <summary>
    /// Time of one read alone (latency included) that the probe measured when it laid out the cache, or null before that or when the store does not
    /// tune its reader (<see cref="ExpertReadTuning"/>).
    /// </summary>
    public double? MeasuredReadSeconds { get; private set; }

    /// <summary>
    /// Whether the probe found a drive whose reads wait on a latency with bandwidth to spare, so that the prediction reads every rank of a row
    /// ahead (unless <c>SHARPLIGHT_EXPERT_PREDICT_RANKS</c> / <c>_MASS</c> say otherwise; <see cref="ExpertReadTuning"/>).
    /// </summary>
    public bool PredictsAllRanks { get; private set; }

    /// <summary>
    /// The tuning's outcome to apply instead of timing the drive (tests): a store that tunes its reader widens it to <c>Depth</c> and reads
    /// every rank ahead when <c>AllRanks</c> is set, as if its probe had found that, so the result does not depend on the host's load (a probe
    /// on a busy host can see 8 reads of 20 ms each overlap only half-way). The environment overrides of <see cref="ExpertReadTuning"/> still apply.
    /// </summary>
    internal (int Depth, bool AllRanks)? PresetTuning { get; init; }

    /// <summary>The counters since creation or <see cref="ResetStatistics"/>.</summary>
    public ExpertCacheStatistics Statistics
    {
        get
        {
            lock (_lock)
            {
                return new ExpertCacheStatistics(_hits, _readAhead, _misses, _prefetched, _evictions, _bytesRead, Stopwatch.GetElapsedTime(0, _readWaitTicks),
                    _pools.Sum(p => p.Bytes), _pools.Sum(p => p.Count), _predictions, _predictedReads, _predictedUsed, _chunkPredictions,
                    _gatedPasses, _skippedPasses);
            }
        }
    }

    /// <summary>
    /// The decode speed to expect from the disk's read speed and the cache size, the same estimate the store logs at load: a step reads the
    /// selected experts it does not find in the cache, and the cache is assumed to serve its share of the expert bytes (routing locality usually
    /// does better: DeepSeek-V3.1 with a cache of 8 % of its experts hit 38-41 %, docs/benchmarks.md section 85).
    /// </summary>
    /// <param name="bytesPerToken">Bytes of the routed experts one token selects over all layers.</param>
    /// <param name="expertBytes">Bytes of the routed experts left on disk.</param>
    /// <param name="cacheBytes">Bytes of the expert cache.</param>
    /// <param name="readBytesPerSecond">Read throughput of the disk (O_DIRECT, several reads in flight).</param>
    /// <returns>The estimate.</returns>
    /// <exception cref="ArgumentOutOfRangeException">A size is negative or the throughput is not positive.</exception>
    public static ExpertDecodeEstimate EstimateDecode(long bytesPerToken, long expertBytes, long cacheBytes, double readBytesPerSecond)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytesPerToken);
        ArgumentOutOfRangeException.ThrowIfNegative(expertBytes);
        ArgumentOutOfRangeException.ThrowIfNegative(cacheBytes);
        if (!(readBytesPerSecond > 0))
        {
            throw new ArgumentOutOfRangeException(nameof(readBytesPerSecond), readBytesPerSecond, "The read throughput must be positive.");
        }

        double cachedShare = expertBytes == 0 ? 1 : Math.Clamp(cacheBytes / (double)expertBytes, 0, 1);
        double coldSeconds = bytesPerToken / readBytesPerSecond;
        double warmSeconds = coldSeconds * (1 - cachedShare);
        return new ExpertDecodeEstimate(coldSeconds > 0 ? 1 / coldSeconds : double.PositiveInfinity, warmSeconds > 0 ? 1 / warmSeconds : double.PositiveInfinity, cachedShare);
    }

    /// <summary>Sets the counters of <see cref="Statistics"/> to zero (the cache keeps its contents).</summary>
    public void ResetStatistics()
    {
        lock (_lock)
        {
            _hits = 0;
            _misses = 0;
            _prefetched = 0;
            _readAhead = 0;
            _predictions = 0;
            _chunkPredictions = 0;
            _predictedReads = 0;
            _predictedUsed = 0;
            _evictions = 0;
            _bytesRead = 0;
            _readWaitTicks = 0;
            _gatedPasses = 0;
            _skippedPasses = 0;
        }
    }

    /// <summary>
    /// Decides whether the routed experts a placement put on the CPU stay on disk: when the cache asked for is smaller than they are, or
    /// when they and the CPU's other weights and state do not fit <paramref name="hostAvailable"/> with the reserve kept free. The first
    /// decision to use the disk holds for the store's life (later placements put their CPU experts on disk too).
    /// </summary>
    /// <param name="cpuExpertBytes">Bytes of the routed experts on the CPU.</param>
    /// <param name="cpuOtherBytes">Bytes of the CPU's other weights and state.</param>
    /// <param name="hostAvailable">Host memory the process may still use.</param>
    internal bool Decide(long cpuExpertBytes, long cpuOtherBytes, long hostAvailable)
    {
        lock (_lock)
        {
            if (IsActive || cpuExpertBytes <= 0)
            {
                return IsActive;
            }

            long reserve = HostReserveBytes;
            bool forced = RequestedCacheBytes is { } asked && asked < cpuExpertBytes;
            bool tooLarge = cpuExpertBytes + cpuOtherBytes + reserve > hostAvailable;
            if (!forced && !tooLarge)
            {
                if (!_decided)
                {
                    _decided = true;
                    _log?.Invoke($"Experts on disk: not needed, the {Gib(cpuExpertBytes)} of routed experts on the CPU fit host memory ({Gib(hostAvailable)} available).");
                }

                return false;
            }

            _decided = true;
            IsActive = true;
            CacheBytes = RequestedCacheBytes ?? Math.Clamp(hostAvailable - cpuOtherBytes - reserve, MinCacheBytes, Math.Max(MinCacheBytes, cpuExpertBytes));
            _log?.Invoke($"Experts on disk: {Gib(cpuExpertBytes)} of routed experts on the CPU "
                + (forced ? $"exceed the {Gib(CacheBytes)} cache asked for" : $"do not fit the {Gib(hostAvailable)} of host memory available")
                + $"; they stay in the model file and are read on demand ({_reader.Name}) into a {Gib(CacheBytes)} cache.");
            return true;
        }
    }

    /// <summary>
    /// Leaves the expert weight <paramref name="weight"/> ([experts, N, K], one contiguous range of a file) on disk; false when it is not such a
    /// weight (it stays resident). Registering a weight again is a no-op.
    /// </summary>
    /// <param name="weight">The weight.</param>
    /// <param name="group">The placement group of its layer's routed experts.</param>
    /// <param name="slotsPerRow">Experts a row selects.</param>
    internal bool TryRegister(WeightInfo weight, string group, int slotsPerRow)
    {
        if (weight.Shape.Rank != 3 || weight.Shape.Dims.Any(d => d.IsSymbolic) || !TryLocate(weight, out string path, out long offset, out var encoding))
        {
            return false;
        }

        long experts = weight.Shape[0].Fixed;
        long bytes = weight.ByteSize;
        if (experts <= 0 || bytes % experts != 0 || (encoding is not null && (bytes / experts) % encoding.BlockBytes != 0))
        {
            return false;
        }

        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_tensors.ContainsKey((path, offset)))
            {
                return true;
            }

            if (!_files.TryGetValue(path, out var file))
            {
                file = _reader.Open(path);
                _files[path] = file;
            }

            var tensor = new DiskExpertTensor(weight.Name, group, file, offset, bytes / experts, (int)experts, Math.Max(1, slotsPerRow), encoding);
            _tensors[(path, offset)] = tensor;
            if (!_groups.TryGetValue(group, out var members))
            {
                members = [];
                _groups[group] = members;
            }

            members.Add(tensor);
            _layoutStale = true;
            return true;
        }
    }

    /// <summary>
    /// Where <paramref name="weight"/>'s bytes lie in a file: as stored (<see cref="IWeightSource.TryGetFileRange"/>), or stored in another
    /// block encoding that the store decodes after each read (<see cref="IWeightSource.TryGetEncodedFileRange"/>).
    /// </summary>
    private static bool TryLocate(WeightInfo weight, out string path, out long offset, out IStoredBlockEncoding? encoding)
    {
        encoding = null;
        return weight.Source.TryGetFileRange(out path, out offset)
            || (weight.Source.TryGetEncodedFileRange(out path, out offset, out encoding) && encoding is not null);
    }

    /// <summary>The disk-backed form of <paramref name="weight"/>, or null when it is resident.</summary>
    internal DiskExpertTensor? Find(WeightInfo weight)
    {
        if (!TryLocate(weight, out string path, out long offset, out _))
        {
            return null;
        }

        lock (_lock)
        {
            return _tensors.GetValueOrDefault((path, offset));
        }
    }

    /// <summary>
    /// Lets a GPU copy experts straight from the cache slots: the store page-locks (imports) every pool for <paramref name="device"/> with
    /// <paramref name="pin"/> now and whenever it lays its pools out again, and releases them with <paramref name="unpin"/> before it frees them.
    /// Calling it again for the same device is a no-op. A pool the device's budget refuses stays pageable (<see cref="IsPinnedFor"/>).
    /// </summary>
    internal void PinFor(object device, Func<nint, long, bool> pin, Action<nint> unpin)
    {
        lock (_lock)
        {
            if (_pinners.Exists(p => p.Device == device))
            {
                return;
            }

            _pinners.Add((device, pin, unpin));
            _pinned[device] = [];
            EnsureLayout();
            foreach (var pool in _pools)
            {
                PinPoolLocked(device, pin, pool);
            }
        }
    }

    /// <summary>Whether <paramref name="tensor"/>'s pool is page-locked for <paramref name="device"/>.</summary>
    internal bool IsPinnedFor(object device, DiskExpertTensor tensor)
    {
        lock (_lock)
        {
            return tensor.Pool is { } pool && _pinned.TryGetValue(device, out var pools) && pools.Contains(pool);
        }
    }

    /// <summary>
    /// Page-locks a pool for a device once. Holds the lock. Locking the same pool twice (<see cref="PinFor"/> laid a stale layout out, which
    /// pins the new pools for every device, then pinned every pool again) left the device's registration a holder that
    /// <see cref="UnpinPoolLocked"/> never released: the pool's memory stayed registered after it was freed, and a pool allocated later at
    /// that address counted as registered with the freed pages, so the device copied stale bytes (wrong experts) or failed the copy.
    /// </summary>
    private void PinPoolLocked(object device, Func<nint, long, bool> pin, ExpertSlotPool pool)
    {
        if (_pinned[device].Contains(pool))
        {
            return;
        }

        if (pin((nint)pool.Arena, pool.Bytes))
        {
            _pinned[device].Add(pool);
        }
    }

    /// <summary>Releases a pool's page-locking on every device before the pool is freed. Holds the lock.</summary>
    private void UnpinPoolLocked(ExpertSlotPool pool)
    {
        foreach (var (device, _, unpin) in _pinners)
        {
            if (_pinned[device].Remove(pool))
            {
                unpin((nint)pool.Arena);
            }
        }
    }

    /// <summary>
    /// Experts the CPU should take at once from <paramref name="tensor"/>: a quarter of its pool, so that a pair's chunk and the next one read
    /// ahead fit together (and at least every expert a small pass selects: <see cref="MinSlots"/>).
    /// </summary>
    internal int ChunkExperts(DiskExpertTensor tensor)
    {
        lock (_lock)
        {
            EnsureLayout();
            return Math.Max(1, tensor.Pool!.Count / 4);
        }
    }

    /// <summary>Starts reading the experts of the weights that the cache does not hold, as far as slots that no pass holds allow.</summary>
    internal void Prefetch(DiskExpertTensor first, DiskExpertTensor? second, ReadOnlySpan<int> experts)
    {
        lock (_lock)
        {
            EnsureLayout();
            PrefetchLocked(first, experts);
            if (second is not null)
            {
                PrefetchLocked(second, experts);
            }
        }
    }

    private int PrefetchLocked(DiskExpertTensor tensor, ReadOnlySpan<int> experts, bool predicted = false)
        => PrefetchLocked(tensor, experts, predicted, reserve: 0, out _);

    /// <summary>
    /// Reads ahead the experts of <paramref name="tensor"/> the cache lacks, in order, while more than <paramref name="reserve"/> slots of its
    /// pool stay takeable (0: as far as takeable slots allow); <paramref name="complete"/> tells whether every expert is now cached or being read.
    /// With <paramref name="keepCached"/> (and <paramref name="predicted"/>) the experts already cached are held for the predicted pass too.
    /// Returns the reads submitted. Holds the lock.
    /// </summary>
    private int PrefetchLocked(DiskExpertTensor tensor, ReadOnlySpan<int> experts, bool predicted, int reserve, out bool complete, bool keepCached = false)
    {
        var pool = tensor.Pool!;
        var missing = new List<(int Expert, int Slot)>();
        int takeable = reserve > 0 ? pool.Takeable() : int.MaxValue;
        complete = true;
        foreach (int e in experts)
        {
            if (predicted && tensor.OnDevice[e])
            {
                // A device holds it for the predicted pass (DeviceExpertTier): the CPU's share will not select it.
                continue;
            }

            if (tensor.SlotOf[e] is int cached and >= 0)
            {
                if (keepCached && !pool[cached].Predicted)
                {
                    // Held for the predicted pass like a predicted read: else the reads behind it may evict it first.
                    pool[cached].Predicted = true;
                    tensor.PredictedSlots.Add(cached);
                }

                continue;
            }

            if (takeable <= reserve)
            {
                complete = false;
                break;
            }

            takeable--;
            int slot = pool.Take(out bool evicted);
            if (slot < 0)
            {
                complete = false;
                break;
            }

            _evictions += evicted ? 1 : 0;
            if (predicted)
            {
                // Held for the predicted pass instead of counted: a wrong prediction leaves the expert's frequency as it was.
                tensor.PredictedSlots.Add(slot);
            }
            else
            {
                pool.CountUse(tensor, e);
            }

            // Pinned until its read is submitted (which sets Loading): a slot taken earlier in this loop is otherwise evictable, and the
            // frequency policy's first victim is often a newcomer read once, so a later expert of the same prefetch took the slot again and
            // both reads landed in it; whichever finished last decided the weights a pass then computed with (results that changed from run
            // to run, docs/benchmarks.md section 144).
            pool[slot] = new ExpertSlotPool.Slot { Tensor = tensor, Expert = e, Pins = 1, LastUse = ++_clock, Predicted = predicted };
            tensor.SlotOf[e] = slot;
            missing.Add((e, slot));
        }

        if (missing.Count > 0)
        {
            _prefetched += missing.Count;
            try
            {
                SubmitLocked(tensor, missing);
            }
            finally
            {
                foreach (var (_, slot) in missing)
                {
                    pool[slot].Pins--;
                }
            }
        }

        return missing.Count;
    }

    /// <summary>The disk-backed weight named <paramref name="name"/>, or null when no such weight is registered.</summary>
    internal DiskExpertTensor? FindByName(string name)
    {
        lock (_lock)
        {
            return _tensors.Values.FirstOrDefault(t => t.Name == name);
        }
    }

    /// <summary>
    /// A next-layer prediction (<see cref="ExpertPrediction"/>): the experts of <paramref name="tensors"/> (one layer's weights, placement group
    /// <paramref name="group"/>) that a later pass is predicted to select. With <paramref name="readAhead"/> the store reads those the cache
    /// lacks, as far as slots that no pass holds allow, submitted at the next <see cref="Acquire"/> behind that pass's own reads (the pass that
    /// follows a prediction is the predicting layer's, which must not wait for them). The access trace records the prediction (<c>P</c>) either
    /// way, with <paramref name="scores"/> (each expert's normalized router score, empty when the graph passes none) as a fifth column. A
    /// predicted read is not evicted before the predicted layer's next pass of its weight, and counts a use only when that pass uses it.
    /// With <paramref name="firstChunk"/> the predicted pass selects more experts than a chunk of the cache (<see cref="ChunkExperts"/>), and
    /// <paramref name="experts"/> are the lowest ids it is predicted to select in id order (traced as <c>C</c>, which the replay skips); each weight
    /// reads the first chunk of its own pool's size of them. Their reads may only take slots beyond two chunks of each pool (a pair's chunk, or a chunk and the next one read ahead), so the
    /// current layer's chunked passes still find their room; until the reads are submitted the store retries at every <see cref="Acquire"/>
    /// (the current layer's later chunks hold fewer slots), and drops a weight's part once the predicted layer's own pass of it arrives.
    /// </summary>
    internal void Predict(DiskExpertTensor[] tensors, string group, ReadOnlySpan<int> experts, ReadOnlySpan<float> scores, bool readAhead, bool firstChunk = false)
    {
        if (tensors.Length == 0 || experts.IsEmpty)
        {
            return;
        }

        lock (_lock)
        {
            _predictions++;
            _chunkPredictions += firstChunk ? 1 : 0;
            if (_trace is not null)
            {
                string line = $"{(firstChunk ? 'C' : 'P')}\t{group}\t{tensors[0].Name}\t{string.Join(',', experts.ToArray())}";
                _trace.WriteLine(scores.IsEmpty ? line
                    : line + "\t" + string.Join(',', scores.ToArray().Select(s => s.ToString("0.####", System.Globalization.CultureInfo.InvariantCulture))));
            }

            if (readAhead)
            {
                // A newer prediction of the same layer replaces a first-chunk one that is still waiting.
                _pendingPredictions.RemoveAll(p => p.FirstChunk && p.Group == group);
                _pendingPredictions.Add(new PendingPrediction(group, [.. tensors], experts.ToArray(), firstChunk));
            }
        }
    }

    /// <summary>
    /// Submits the reads of the pending predictions: plain ones once, first-chunk ones as far as their pools have room beyond two chunks (kept
    /// pending until every read is submitted). Holds the lock.
    /// </summary>
    private void SubmitPredictionsLocked()
    {
        for (int i = 0; i < _pendingPredictions.Count; i++)
        {
            var pending = _pendingPredictions[i];
            bool complete = true;
            foreach (var tensor in pending.Tensors)
            {
                if (!pending.FirstChunk)
                {
                    _predictedReads += PrefetchLocked(tensor, pending.Experts, predicted: true);
                    continue;
                }

                // A weight's chunks are a quarter of its own pool (ChunkExperts), which may be smaller than the predicting weight's: more
                // predicted experts than its first chunk would stay held through the predicted pass's first Acquire and starve it.
                int chunk = Math.Max(1, tensor.Pool!.Count / 4);
                var experts = pending.Experts.AsSpan(0, Math.Min(chunk, pending.Experts.Length));
                _predictedReads += PrefetchLocked(tensor, experts, predicted: true, reserve: 2 * chunk, out bool all);
                complete &= all;
            }

            if (!pending.FirstChunk || complete)
            {
                _pendingPredictions.RemoveAt(i--);
            }
        }
    }

    /// <summary>
    /// Whether the next-layer predictions (<see cref="ExpertPrediction"/>) of the pass about to run (<paramref name="rows"/> rows) should run:
    /// a compiled model asks once per pass and skips its prediction segments (the copied routers, on the GPU or the CPU, and the
    /// <c>ExpertPrefetch</c> nodes) when this is false. The store's <see cref="PredictionGateState"/> decides from the experts each pass read
    /// and the time between passes (docs/benchmarks.md section 315). A prediction only decides what is read ahead: results do not depend on the answer.
    /// </summary>
    /// <param name="rows">Rows of the pass.</param>
    internal bool PredictsPass(long rows)
    {
        lock (_lock)
        {
            long used = _misses + _readAhead;
            long reads = used - _gateMark;
            _gateMark = used;
            var gate = Gate ?? PredictionGate.Current;
            var trial = _gate.LastTrial;
            bool predict = _gate.Decide(gate, rows, reads, Stopwatch.GetTimestamp(), out char reason);
            if (_trace is not null && _gate.LastTrial is { } done && done != trial)
            {
                _trace.WriteLine($"T\t{done.On:0.###}\t{done.Off:0.###}");
            }

            if (reason != PredictionGateState.Prompt)
            {
                _gatedPasses++;
                _skippedPasses += predict ? 0 : 1;
            }

            _trace?.WriteLine($"G\t{rows}\t{reads}\t{(predict ? 1 : 0)}\t{reason}\t{_gate.LastIntervalMs:0.###}");
            return predict;
        }
    }

    /// <summary>The gate of <see cref="PredictsPass"/>, or null for <see cref="PredictionGate.Current"/> (the environment's).</summary>
    internal PredictionGate? Gate { get; set; }

    /// <summary>Whether every expert <paramref name="experts"/> of <paramref name="tensor"/> is cached or being read.</summary>
    internal bool HoldsOrReads(DiskExpertTensor tensor, ReadOnlySpan<int> experts)
    {
        lock (_lock)
        {
            foreach (int e in experts)
            {
                if (tensor.SlotOf[e] < 0)
                {
                    return false;
                }
            }

            return true;
        }
    }

    /// <summary>
    /// Ends a chunked pass of <paramref name="tensor"/> (<see cref="Acquire"/> with <c>chunked</c>) after its last chunk was acquired: its
    /// predicted experts that the pass did not take may be evicted again.
    /// </summary>
    internal void EndChunkedPass(DiskExpertTensor tensor)
    {
        lock (_lock)
        {
            ClearPredictedLocked(tensor);
        }
    }

    /// <summary>
    /// Reads the pending next-layer predictions (<see cref="Predict"/>) ahead, every predicted expert of each weight in order (also of a
    /// first-chunk prediction: not only its first chunk), as far as each weight's pool keeps a chunk (<see cref="ChunkExperts"/>) of
    /// takeable slots for the predicted pass's own reads; a prediction stays pending until all its reads are submitted (the next call
    /// retries; the predicted layer's own pass drops it). For a pass that holds the predictions back while it reads its chunks (the GPU
    /// prefill from the slots, <see cref="Acquire"/> with <c>chunked</c>): called once its reads are done, so the next layer's reads overlap
    /// this layer's compute and the next layer's attention, where the drive was idle (docs/benchmarks.md section 202).
    /// </summary>
    internal void ReadAheadPredictions()
    {
        lock (_lock)
        {
            if (_pendingPredictions.Count == 0)
            {
                return;
            }

            EnsureLayout();
            for (int i = 0; i < _pendingPredictions.Count; i++)
            {
                var pending = _pendingPredictions[i];
                bool complete = true;
                foreach (var tensor in pending.Tensors)
                {
                    _predictedReads += PrefetchLocked(tensor, pending.Experts, predicted: true, reserve: Math.Max(1, tensor.Pool!.Count / 4), out bool all,
                        keepCached: true);
                    complete &= all;
                }

                if (complete)
                {
                    _pendingPredictions.RemoveAt(i--);
                }
            }
        }
    }

    /// <summary>
    /// Drops the waiting first-chunk reads of weights whose own pass arrived (<paramref name="first"/>, <paramref name="second"/>): their pass
    /// reads what it lacks itself. With <paramref name="everyKind"/> also the plain predictions of the weights. Holds the lock.
    /// </summary>
    private void DropArrivedPredictionsLocked(DiskExpertTensor first, DiskExpertTensor? second, bool everyKind = false)
    {
        for (int i = 0; i < _pendingPredictions.Count; i++)
        {
            var pending = _pendingPredictions[i];
            if (!(pending.FirstChunk || everyKind) || pending.Group != first.Group)
            {
                continue;
            }

            pending.Tensors.Remove(first);
            if (second is not null)
            {
                pending.Tensors.Remove(second);
            }

            if (pending.Tensors.Count == 0)
            {
                _pendingPredictions.RemoveAt(i--);
            }
        }
    }

    /// <summary>
    /// Holds the experts <paramref name="experts"/> (distinct ids) of <paramref name="first"/> (and <paramref name="second"/>) in the cache, reading
    /// those it lacks, and writes the address of each one's first byte to <paramref name="firstPointers"/>[expert] (and
    /// <paramref name="secondPointers"/>). With <paramref name="prefetchLayer"/> the same experts of the layer's other weights (its later
    /// products) are queued for reading behind these, so their reads overlap this pass's compute. They stay until <see cref="Release"/>.
    /// With <paramref name="chunked"/> the acquire is one chunk of a pass that takes its weights a chunk at a time and reads the next layer's
    /// predictions itself (<see cref="EndChunkedPass"/>, <see cref="ReadAheadPredictions"/>; the GPU prefill from the slots): the pending
    /// predictions are not submitted (they would queue ahead of the pass's later chunks), the arriving weights' pending predictions are
    /// dropped (the pass reads what it lacks itself), and the weights' predicted experts that this chunk does not take stay predicted (a
    /// later chunk of the pass takes them).
    /// </summary>
    /// <exception cref="InvalidOperationException">The cache has too few free slots for the experts.</exception>
    /// <exception cref="IOException">A read failed.</exception>
    internal void Acquire(DiskExpertTensor first, DiskExpertTensor? second, ReadOnlySpan<int> experts, byte** firstPointers, byte** secondPointers, bool prefetchLayer,
        bool chunked = false)
    {
        long started = Stopwatch.GetTimestamp();
        var waits = new List<ExpertReadBatch>();
        lock (_lock)
        {
            EnsureLayout();
            _trace?.WriteLine($"A\t{first.Group}\t{first.Name}\t{string.Join(',', experts.ToArray())}");
            if (_pendingPredictions.Count > 0)
            {
                DropArrivedPredictionsLocked(first, second, everyKind: chunked);
            }

            PinLocked(first, experts, waits, keepPredicted: chunked);
            if (second is not null)
            {
                try
                {
                    PinLocked(second, experts, waits, keepPredicted: chunked);
                }
                catch (InvalidOperationException)
                {
                    UnpinLocked(first, experts);
                    throw;
                }
            }

            if (prefetchLayer)
            {
                foreach (var member in _groups[first.Group])
                {
                    if (member != first && member != second)
                    {
                        PrefetchLocked(member, experts);
                    }
                }
            }

            if (_pendingPredictions.Count > 0 && !chunked)
            {
                SubmitPredictionsLocked();
            }
        }

        foreach (var batch in waits)
        {
            try
            {
                batch.Wait();
            }
            catch (IOException)
            {
                Release(first, second, experts);
                throw;
            }
        }

        lock (_lock)
        {
            Resolve(first, experts, firstPointers);
            if (second is not null)
            {
                Resolve(second, experts, secondPointers);
            }

            _readWaitTicks += Stopwatch.GetTimestamp() - started;
        }
    }

    /// <summary>
    /// Pins the experts of one weight, taking slots for (and submitting the reads of) those not cached; unless <paramref name="keepPredicted"/>,
    /// the weight's predicted experts that the pass did not select may be evicted again. Holds the lock.
    /// </summary>
    private void PinLocked(DiskExpertTensor tensor, ReadOnlySpan<int> experts, List<ExpertReadBatch> waits, bool keepPredicted = false)
    {
        var pool = tensor.Pool!;
        var missing = new List<(int Expert, int Slot)>();
        foreach (int e in experts)
        {
            int slot = tensor.SlotOf[e];
            if (slot >= 0 && pool[slot].Loading is { IsCompleted: true, IsFaulted: true })
            {
                // A prefetch of this expert failed: read it again (the pass then sees the error if it persists).
                pool[slot].Loading = null;
                if (pool[slot].Pins == 0)
                {
                    pool.Forget(slot);
                    slot = -1;
                }
            }

            if (slot >= 0)
            {
                ref var held = ref pool[slot];
                if (held.Uses == 0)
                {
                    // Read ahead for this pass: the read already counted the use (a prediction's read counts it now).
                    _readAhead++;
                    if (held.Predicted)
                    {
                        _predictedUsed++;
                        held.Predicted = false;
                        pool.CountUse(tensor, e);
                    }
                }
                else
                {
                    _hits++;
                    pool.CountUse(tensor, e);
                    held.Predicted = false;
                }

                held.Pins++;
                held.Uses++;
                held.LastUse = ++_clock;
                if (held.Loading is { } loading && !waits.Contains(loading))
                {
                    waits.Add(loading);
                }

                continue;
            }

            slot = pool.Take(out bool evicted);
            if (slot < 0)
            {
                // Undo: the experts taken so far are no longer held, and the slots taken for reads that never started are free again.
                foreach (int taken in experts)
                {
                    if (taken == e)
                    {
                        break;
                    }

                    int takenSlot = tensor.SlotOf[taken];
                    if (missing.Exists(m => m.Slot == takenSlot))
                    {
                        pool.Forget(takenSlot);
                    }
                    else
                    {
                        pool[takenSlot].Pins--;
                    }
                }

                throw new InvalidOperationException($"The expert cache of {pool.Count} slots for '{tensor.Name}' has no free slot for {experts.Length} experts at once ({pool.Describe()}).");
            }

            _misses++;
            pool.CountUse(tensor, e);
            _evictions += evicted ? 1 : 0;
            pool[slot] = new ExpertSlotPool.Slot { Tensor = tensor, Expert = e, Pins = 1, Uses = 1, LastUse = ++_clock };
            tensor.SlotOf[e] = slot;
            missing.Add((e, slot));
        }

        if (missing.Count > 0)
        {
            waits.Add(SubmitLocked(tensor, missing));
        }

        if (!keepPredicted)
        {
            ClearPredictedLocked(tensor);
        }
    }

    /// <summary>Lets the cache evict the predicted experts of <paramref name="tensor"/> that its pass did not take. Holds the lock.</summary>
    private static void ClearPredictedLocked(DiskExpertTensor tensor)
    {
        var pool = tensor.Pool!;
        foreach (int predicted in tensor.PredictedSlots)
        {
            ref var held = ref pool[predicted];
            if (held.Tensor == tensor && held.Predicted)
            {
                held.Predicted = false;
            }
        }

        tensor.PredictedSlots.Clear();
    }

    /// <summary>Writes the cached experts' addresses. Holds the lock.</summary>
    private static void Resolve(DiskExpertTensor tensor, ReadOnlySpan<int> experts, byte** pointers)
    {
        var pool = tensor.Pool!;
        foreach (int e in experts)
        {
            int slot = tensor.SlotOf[e];
            ref var held = ref pool[slot];
            if (held.Loading is { IsCompleted: true })
            {
                held.Loading = null;
            }

            pointers[e] = pool.Address(slot) + tensor.DataOffset(e);
        }
    }

    /// <summary>Lets the cache evict experts held by <see cref="Acquire"/> again.</summary>
    internal void Release(DiskExpertTensor first, DiskExpertTensor? second, ReadOnlySpan<int> experts)
    {
        lock (_lock)
        {
            UnpinLocked(first, experts);
            if (second is not null)
            {
                UnpinLocked(second, experts);
            }
        }
    }

    private static void UnpinLocked(DiskExpertTensor tensor, ReadOnlySpan<int> experts)
    {
        var pool = tensor.Pool!;
        foreach (int e in experts)
        {
            int slot = tensor.SlotOf[e];
            if (slot >= 0 && pool[slot].Pins > 0)
            {
                pool[slot].Pins--;
            }
        }
    }

    /// <summary>Submits the reads that fill <paramref name="missing"/>, in pieces of at most <see cref="MaxReadBytes"/>. Holds the lock.</summary>
    private ExpertReadBatch SubmitLocked(DiskExpertTensor tensor, List<(int Expert, int Slot)> missing)
    {
        var pool = tensor.Pool!;
        var reads = new List<ExpertRead>();
        foreach (var (e, slot) in missing)
        {
            var (readOffset, _, readBytes) = tensor.ReadRange(e);
            byte* destination = pool.Address(slot);
            for (long done = 0; done < readBytes; done += MaxReadBytes)
            {
                int length = (int)Math.Min(MaxReadBytes, readBytes - done);
                reads.Add(new ExpertRead(tensor.File, readOffset + done, length, ExpertReadDestination.Host((nint)(destination + done))));
            }

            _bytesRead += readBytes;
        }

        var batch = _reader.Submit(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(reads));
        if (tensor.Encoding is not null)
        {
            batch = DecodeAfter(batch, tensor, missing);
        }

        foreach (var (_, slot) in missing)
        {
            pool[slot].Loading = batch;
        }

        return batch;
    }

    /// <summary>
    /// For a weight stored in another block encoding: a batch that completes once <paramref name="reads"/> did and the experts it filled are
    /// decoded in their slots (in parallel, outside the store's lock), so that a pass waiting for the slot finds the weight's own bytes.
    /// </summary>
    private static ExpertReadBatch DecodeAfter(ExpertReadBatch reads, DiskExpertTensor tensor, List<(int Expert, int Slot)> missing)
    {
        var pool = tensor.Pool!;
        var slots = missing.Select(m => (m.Expert, Address: (nint)pool.Address(m.Slot))).ToArray();
        var decoded = new ExpertReadBatch(1);
        Task.Run(() =>
        {
            try
            {
                reads.Wait();
                Parallel.For(0, slots.Length, i => tensor.Decode(slots[i].Expert, (byte*)slots[i].Address));
                decoded.CompleteRead(reads.BytesRead);
            }
            catch (Exception error)
            {
                decoded.FailRead(error is IOException { InnerException: { } inner } ? inner : error);
            }
        });
        return decoded;
    }

    /// <summary>
    /// Lays the cache out for the registered weights when they changed: one pool per slot size, the budget split by the bytes of the weights of
    /// each size (every weight of a layer is read as often), at least enough slots per pool for a few passes. Holds the lock.
    /// </summary>
    private void EnsureLayout()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_layoutStale)
        {
            return;
        }

        _layoutStale = false;
        var tensors = _tensors.Values.ToList();
        if (_pools.Any(p => p.AnyPinned))
        {
            // A pass holds slots: the weights registered since get pools of their own at the smallest size.
            foreach (var size in tensors.Where(t => t.Pool is null).GroupBy(t => t.SlotBytes))
            {
                var pool = new ExpertSlotPool(size.Key, MinSlots(size), CachePolicy);
                _pools.Add(pool);
                foreach (var (device, pin, _) in _pinners)
                {
                    PinPoolLocked(device, pin, pool);
                }

                foreach (var t in size)
                {
                    t.Pool = pool;
                    pool.Track(t);
                }
            }

            return;
        }

        foreach (var pool in _pools)
        {
            pool.WaitForReads();
            UnpinPoolLocked(pool);
            pool.Dispose();
        }

        _pools.Clear();
        long budget = CacheBytes > 0 ? CacheBytes : RequestedCacheBytes ?? MinCacheBytes;
        double totalWeight = tensors.Sum(t => (double)t.SlotBytes);
        foreach (var size in tensors.GroupBy(t => t.SlotBytes))
        {
            int count = size.Count();
            long share = (long)(budget * (count * (double)size.Key / totalWeight));
            long slots = Math.Min(Math.Max(share / size.Key, MinSlots(size)), size.Sum(t => (long)t.Experts));
            var pool = new ExpertSlotPool(size.Key, (int)slots, CachePolicy);
            _pools.Add(pool);
            foreach (var (device, pin, _) in _pinners)
            {
                PinPoolLocked(device, pin, pool);
            }

            foreach (var t in size)
            {
                t.Pool = pool;
                pool.Track(t);
                Array.Fill(t.SlotOf, -1);
            }
        }

        if (!_estimateLogged)
        {
            _estimateLogged = true;
            ProbeAndEstimate(tensors);
        }
    }

    /// <summary>
    /// The smallest pool for weights of one slot size: a small pass's experts (all held at once, for a gate / up pair twice) four times over,
    /// so that <see cref="ChunkExperts"/> takes a small pass whole.
    /// </summary>
    private static int MinSlots(IEnumerable<DiskExpertTensor> tensors)
        => Math.Max(MinPoolSlots, 2 * 4 * SmallPassRows * tensors.Max(t => t.SlotsPerRow));

    /// <summary>
    /// Reads a few experts to measure the disk and logs what decode speed to expect. A store that owns its reader also tunes it
    /// (<see cref="ExpertReadTuning"/>): it times single reads, widens the reader while the throughput grows with its depth and decides whether
    /// the prediction reads every rank. Holds the lock.
    /// </summary>
    private void ProbeAndEstimate(List<DiskExpertTensor> tensors)
    {
        var random = new Random(1);
        bool tune = _tunesReader && ExpertReadTuning.IsEnabled;
        double readSeconds = 0;
        double readBytes = 0;
        string preset = "";
        if (tune && PresetTuning is { } p)
        {
            int was = _reader.Depth;
            if (ExpertReadTuning.ChoosesDepthFor(ReadDepth) && p.Depth > was)
            {
                _reader.TryWiden(Math.Min(p.Depth, ExpertReadTuning.MaxDepth));
            }

            PredictsAllRanks = ExpertReadTuning.ChoosesRanks && p.AllRanks;
            preset = $" Preset tuning: reading {_reader.Depth} at a time (was {was})" + (PredictsAllRanks ? ", the prediction reads every rank ahead." : ".");
            tune = false;
        }

        if (tune)
        {
            // One read at a time: the drive's time per read, latency included. The fastest sample: other jobs' reads slow some of them, and
            // a drive that is only busy at load must not turn the prediction to every rank (section 156).
            var single = new List<double>();
            long singleBytes = 0;
            for (int i = 0; i < ProbeSingleReads; i++)
            {
                if (ProbeReads(tensors, random, 1) is not { } r)
                {
                    break;
                }

                single.Add(r.Seconds);
                singleBytes += r.Bytes;
            }

            if (single.Count > 0)
            {
                readSeconds = single.Min();
                readBytes = singleBytes / (double)single.Count;
            }
        }

        int depth = Math.Max(1, _reader.Depth);
        var probe = ProbeReads(tensors, random, tune ? Math.Max(ProbeExperts, 2 * depth) : ProbeExperts);
        _bytesRead = 0;
        if (probe is not { } measured)
        {
            return;
        }

        double bandwidth = measured.Bytes / measured.Seconds;
        string tuned = "";
        if (tune && readSeconds > 0)
        {
            int startDepth = depth;
            double previous = 0;
            if (ExpertReadTuning.ChoosesDepthFor(ReadDepth))
            {
                while (ExpertReadTuning.ShouldWiden(depth, bandwidth, previous, readSeconds, readBytes) && _reader.TryWiden(2 * depth)
                    && ProbeReads(tensors, random, 4 * depth) is { } wider)
                {
                    previous = bandwidth;
                    depth = Math.Max(depth + 1, _reader.Depth);
                    bandwidth = Math.Max(bandwidth, wider.Bytes / wider.Seconds);
                }

                _bytesRead = 0;
            }

            double inFlight = ExpertReadTuning.ReadsInFlight(readSeconds, readBytes, bandwidth);
            PredictsAllRanks = ExpertReadTuning.ChoosesRanks && ExpertReadTuning.ShouldReadAllRanks(readSeconds, readBytes, bandwidth);
            MeasuredReadSeconds = readSeconds;
            tuned = $" A read alone takes {readSeconds * 1e3:F2} ms ({readBytes / 1e6:F2} MB): {inFlight:F1} reads in flight keep the drive busy; "
                + (depth > startDepth ? $"reading {_reader.Depth} at a time (was {startDepth})" : $"reading {_reader.Depth} at a time")
                + (PredictsAllRanks ? ", the prediction reads every rank ahead." : ".");
        }

        MeasuredReadBytesPerSecond = bandwidth;
        long diskBytes = tensors.Sum(t => t.StoredExpertBytes * t.Experts);
        long perToken = tensors.Sum(t => t.StoredExpertBytes * t.SlotsPerRow);
        long cacheBytes = _pools.Sum(p => p.Bytes);
        var estimate = EstimateDecode(perToken, diskBytes, cacheBytes, bandwidth);
        _log?.Invoke($"Experts on disk: {tensors.Count} weights in {_groups.Count} layers ({Gib(diskBytes)}) read with {_reader.Name}; "
            + $"{bandwidth / 1e9:F1} GB/s measured; a decode step reads up to {perToken / 1e9:F2} GB: about {estimate.ColdTokensPerSecond:F2} tok/s from a cold cache, "
            + (double.IsFinite(estimate.WarmTokensPerSecond) ? $"~{estimate.WarmTokensPerSecond:F2} tok/s once the {cacheBytes / (double)(1L << 30):F1} GiB cache holds its share (reads only; compute adds to it)." : "all of it cached once warm.")
            + tuned + preset);
    }

    /// <summary>
    /// Reads up to <paramref name="count"/> random uncached experts into free slots at once (they stay cached) and times them; null when nothing
    /// could be read or a read failed. Holds the lock.
    /// </summary>
    private (long Bytes, double Seconds)? ProbeReads(List<DiskExpertTensor> tensors, Random random, int count)
    {
        long bytes = 0;
        long started = Stopwatch.GetTimestamp();
        var batches = new List<(DiskExpertTensor Tensor, int Slot, ExpertReadBatch Batch)>();
        for (int i = 0; i < count && tensors.Count > 0; i++)
        {
            var tensor = tensors[random.Next(tensors.Count)];
            int e = random.Next(tensor.Experts);
            if (tensor.SlotOf[e] >= 0)
            {
                continue;
            }

            int slot = tensor.Pool!.Take(out _);
            if (slot < 0)
            {
                break;
            }

            tensor.Pool[slot] = new ExpertSlotPool.Slot { Tensor = tensor, Expert = e, LastUse = ++_clock };
            tensor.SlotOf[e] = slot;
            var batch = SubmitLocked(tensor, [(e, slot)]);
            batches.Add((tensor, slot, batch));
            bytes += tensor.ReadRange(e).ReadBytes;
        }

        bool failed = false;
        foreach (var (tensor, slot, batch) in batches)
        {
            try
            {
                batch.Wait();
                tensor.Pool![slot].Loading = null;
            }
            catch (IOException e)
            {
                failed = true;
                tensor.Pool!.Forget(slot);
                _log?.Invoke($"Experts on disk: a probe read of '{tensor.Name}' failed: {e.Message}");
            }
        }

        double seconds = Stopwatch.GetElapsedTime(started).TotalSeconds;
        return failed || bytes == 0 || seconds <= 0 ? null : (bytes, seconds);
    }

    /// <summary>
    /// The access trace (<c>SHARPLIGHT_EXPERT_TRACE</c>, a file path): one line per pass that holds experts (<c>A</c>, layer group, weight,
    /// experts), for replaying cache policies offline (<c>bench/expert_cache_sim.py</c>).
    /// </summary>
    private static StreamWriter? OpenTrace()
        => FeatureToggles.Read("SHARPLIGHT_EXPERT_TRACE") is { Length: > 0 } path ? new StreamWriter(path, append: false) { AutoFlush = false } : null;

    private static string Gib(long bytes) => $"{bytes / (double)(1L << 30):F1} GiB";

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _trace?.Dispose();
            foreach (var pool in _pools)
            {
                pool.WaitForReads();
            }
        }

        if (_ownsReader)
        {
            _reader.Dispose();
        }

        foreach (var pool in _pools)
        {
            UnpinPoolLocked(pool);
            pool.Dispose();
        }

        foreach (var file in _files.Values)
        {
            file.Dispose();
        }
    }
}
