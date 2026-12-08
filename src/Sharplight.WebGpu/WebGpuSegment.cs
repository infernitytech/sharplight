using System.Buffers;
using System.Diagnostics;
using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.WebGpu.Interop;

namespace Sharplight.WebGpu;

/// <summary>
/// A compiled segment on a <see cref="WebGpuDevice"/>: one WebGPU buffer per buffer of the program, the weights uploaded once, and per
/// execution the runtime scalars and launch parameters written, the selected kernel variants dispatched in one compute pass (WebGPU
/// orders the storage accesses of consecutive dispatches) and submitted. Each launch binds its parameters (8-byte pointers as
/// storage buffer slot and byte offset, then the 4-byte scalars; the layout of the Vulkan provider's push constants) at binding 0
/// and the buffers its pointers address at bindings 1 + slot, each as a window that starts at the lowest address the launch uses.
/// </summary>
/// <remarks>
/// First part (#2093, #2132): no weight streaming, no sparse experts, no shared weights or arenas between segments (each segment owns its
/// buffers; states are shared by the segments of one graph), no transfer-queue overlap and no recording reuse beyond cached bind groups.
/// </remarks>
internal sealed class WebGpuSegment : IProfiledSegment
{
    /// <summary>Bytes reserved per launch in the parameter buffer (WebGPU's default storage offset alignment).</summary>
    private const int ParameterStride = WgslGridFold.ParameterBlock;

    private const long UploadChunkBytes = 8 << 20;

    /// <summary>Launches timed per query set resolve when profiling (two of WebGPU's at most 4,096 queries per set each).</summary>
    private const int ProfileChunk = 1024;

    // SHARPLIGHT_WEBGPU_READONLY_WEIGHTS=0 binds weights read-write with atomic loads like every other buffer (#2132; an A/B switch).
    private static readonly bool s_readOnlyWeights = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_READONLY_WEIGHTS") ?? true;

    // Launches per submission (#2132; SHARPLIGHT_WEBGPU_SUBMIT_DISPATCHES, 0 = one submission per execution): an execution is submitted
    // in pieces so the GPU overlaps the recording of the rest.
    private static readonly int s_submitDispatches = Math.Max(0, FeatureToggles.ReadInt("SHARPLIGHT_WEBGPU_SUBMIT_DISPATCHES") ?? 64);

    // SHARPLIGHT_WEBGPU_CONSTANT_SLOTS=0 leaves the pointer arguments' slots to the parameters instead of compiling them in (#2132; A/B).
    private static readonly bool s_constantSlots = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_CONSTANT_SLOTS") ?? true;

    private readonly WebGpuDevice _dev;
    private readonly KernelProgram _program;
    private readonly CompileOptions _options;
    private readonly Dictionary<BufferDecl, WebGpuBuffer> _buffers = [];
    private readonly HashSet<BufferDecl> _borrowed = [];
    private readonly Dictionary<KernelLaunch, LaunchPlan> _plans = [];
    private readonly Dictionary<(KernelLaunch Launch, CompiledKernel Kernel, bool Folded), WebGpuPipeline> _pipelines = [];
    private readonly Dictionary<(KernelLaunch Launch, nint Layout, int Base), nint> _bindGroups = [];
    private readonly nint[] _dummies;
    private nint _parameters;
    private nint _querySet;
    private nint _queryResolve;
    private double _profileMs;
    private SegmentRunTimings _lastRunTimings;
    private IDisposable? _inputStatistics;
    private int _parameterLaunches;
    private byte[] _parameterShadow = [];
    private bool _disposed;

    internal WebGpuSegment(WebGpuDevice dev, GraphSegment segment, KernelProgram program, CompileOptions options)
    {
        if (options.StreamWeights || options.SparseExpertSlots > 0)
        {
            throw new NotSupportedException("The WebGPU provider does not stream weights or experts yet (#2093).");
        }

        _dev = dev;
        _program = program;
        _options = options;
        Segment = segment;
        var ctx = dev.Context;
        _dummies = new nint[dev.Code.BufferSlots];
        lock (dev.Gate)
        {
            try
            {
                long bytes = 0;
                foreach (var b in program.Buffers)
                {
                    ulong size = AlignUp((ulong)Math.Max(16, b.Bytes), 4);
                    var sharedStates = b.Kind == BufferKind.State && b.State is not null && options.StateScope is { } scope
                        ? dev.SharedStates.GetOrCreateValue(scope) : null;
                    if (sharedStates is not null && sharedStates.TryGetValue(b.State!, out var existing))
                    {
                        _buffers[b] = existing;
                        _borrowed.Add(b);
                        continue;
                    }

                    var buffer = new WebGpuBuffer(ctx.CreateBuffer(size, WgpuBufferUsage.Storage | WgpuBufferUsage.CopyDst | WgpuBufferUsage.CopySrc), size);
                    _buffers[b] = buffer;
                    sharedStates?.Add(b.State!, buffer);
                    bytes += (long)size;
                }

                DeviceMemoryBytes = bytes;
                foreach (var launch in program.Launches.Concat(program.ResetLaunches))
                {
                    _plans[launch] = Plan(launch);
                }

                UploadWeights();
                KernelLaunch.WaitForKernels(program.ResetLaunches, options.CancellationToken);
                Run(program.ResetLaunches, new Bindings(new Dictionary<string, long>()));
                if (program.InputStatistics.Count > 0)
                {
                    ZeroInputStatistics([.. program.InputStatistics.Select(st => st.Buffer)]);
                    _inputStatistics = InputStatisticsReadback.Register(program, FlushInputStatistics);
                }
            }
            catch
            {
                Dispose();
                throw;
            }
        }
    }

    /// <inheritdoc />
    public GraphSegment Segment { get; }

    /// <inheritdoc />
    public long DeviceMemoryBytes { get; private set; }

    /// <inheritdoc />
    /// <remarks>
    /// Host time of the most recent execution (#2132): writing the launch parameters and recording the dispatches (<c>RecordMs</c>),
    /// finishing and submitting the commands (<c>SubmitMs</c>) and reading data-dependent counts back (<c>WaitMs</c>); <c>GpuMs</c> only
    /// while profiling.
    /// </remarks>
    public SegmentRunTimings LastRunTimings => _lastRunTimings;

    /// <summary>
    /// Per-launch GPU timing (#2132): every launch runs in a compute pass of its own with timestamp queries, read back after each
    /// execution. Needs the device's <c>timestamp-query</c> feature (else nothing is recorded). Defaults to on with <c>SHARPLIGHT_WEBGPU_PROFILE=1</c>.
    /// </summary>
    public bool Profile { get; set; } = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_PROFILE") ?? false;

    /// <inheritdoc />
    /// <remarks>The sum of the launches' times of the most recent profiled execution; 0 without <see cref="Profile"/>.</remarks>
    public double LastGpuMs => Profile ? _profileMs : 0;

    /// <summary>Accumulated GPU time per launch name while <see cref="Profile"/> is on.</summary>
    public Dictionary<string, (double Ms, int Count, double MinMs)> ProfileData { get; } = [];

    /// <inheritdoc />
    IReadOnlyDictionary<string, (double Ms, int Count, double MinMs)> IProfiledSegment.ProfileData => ProfileData;

    /// <inheritdoc />
    public void ResetProfile() => ProfileData.Clear();

    /// <inheritdoc />
    public string ProfileReport(int top = 30)
    {
        double total = ProfileData.Values.Sum(v => v.Ms);
        var sb = new System.Text.StringBuilder(string.Create(CultureInfo.InvariantCulture, $"GPU time {total:F2} ms\n"));
        foreach (var (k, v) in ProfileData.OrderByDescending(kv => kv.Value.Ms).Take(top))
        {
            sb.AppendLine(string.Create(CultureInfo.InvariantCulture, $"{v.Ms,10:F3} ms {100 * v.Ms / total,5:F1}% {v.Count,6}x  min {v.MinMs * 1000,8:F1} us  {k}"));
        }

        return sb.ToString();
    }

    /// <inheritdoc />
    /// <remarks>WebGPU orders every dispatch after the previous one, so each launch counts as a barrier.</remarks>
    public (int Dispatches, int Barriers) Stats(long tokens)
    {
        var bindings = new Bindings(_program.Symbols.ToDictionary(s => s, _ => tokens));
        int dispatches = _program.Launches.Count(l => l.Select(bindings) is not null);
        return (dispatches, dispatches);
    }

    /// <inheritdoc />
    public void SetInput(Value value, ReadOnlySpan<byte> data)
    {
        if (!_program.InputRefs.TryGetValue(value, out var r))
        {
            return;
        }

        lock (_dev.Gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var buffer = _buffers[r.Buffer];
            if ((ulong)data.Length > buffer.Size - (ulong)r.ByteOffset)
            {
                throw new ArgumentException($"Input {value.Name}: {data.Length} bytes exceeds the compiled maximum ({r.Buffer.Bytes}). Increase CompileOptions.MaxTokens.");
            }

            Write(buffer, (ulong)r.ByteOffset, data);
        }
    }

    /// <inheritdoc />
    public void Execute(RunParameters parameters)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        lock (_dev.Gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Span<uint> slots = stackalloc uint[64];
            foreach (var (name, slot) in _program.ScalarSlots)
            {
                slots[slot] = parameters.Scalars.TryGetValue(name, out var v) ? (uint)v
                    : throw new ArgumentException($"Runtime scalar '{name}' not provided.");
            }

            var rt = _buffers[_program.RuntimeBuffer];
            Write(rt, 0, System.Runtime.InteropServices.MemoryMarshal.AsBytes(slots[..(int)Math.Min(64, rt.Size / 4)]));
            var symbols = new Dictionary<string, long>(parameters.Symbols);
            foreach (var symbol in _program.ProducedSymbols.Keys)
            {
                symbols[symbol] = _options.Bound(symbol);
            }

            Run(_program.Launches, new Bindings(symbols));
            long waited = Stopwatch.GetTimestamp();
            Span<byte> count = stackalloc byte[4];
            foreach (var (symbol, slot) in _program.ProducedSymbols)
            {
                Read(_buffers[slot.Buffer], (ulong)slot.ByteOffset, count);
                parameters.Symbols[symbol] = Math.Clamp(BitConverter.ToInt32(count), 0, _options.Bound(symbol));
            }

            if (_program.ProducedSymbols.Count > 0)
            {
                _lastRunTimings = _lastRunTimings with { WaitMs = Stopwatch.GetElapsedTime(waited).TotalMilliseconds };
            }
        }
    }

    /// <inheritdoc />
    public void GetOutput(Value value, Span<byte> destination)
    {
        lock (_dev.Gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var r = _program.OutputRefs[value];
            Read(_buffers[r.Buffer], (ulong)r.ByteOffset, destination);
        }
    }

    /// <inheritdoc />
    public void ResetState()
    {
        lock (_dev.Gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Run(_program.ResetLaunches, new Bindings(new Dictionary<string, long>()));
        }
    }

    // Adds the device sums of the matmul input statistics to their entries and zeroes them (MatMulInputStatistics.Flush, #2132).
    private void FlushInputStatistics()
    {
        lock (_dev.Gate)
        {
            if (_disposed)
            {
                return;
            }

            InputStatisticsReadback.AddTo(_program, (b, bytes) => Read(_buffers[b], 0, bytes), ZeroInputStatistics);
        }
    }

    private void ZeroInputStatistics(IReadOnlyList<BufferDecl> buffers)
    {
        foreach (var b in buffers)
        {
            var buffer = _buffers[b];
            _dev.Context.ClearBuffer(buffer.Handle, 0, buffer.Size);
        }

        _dev.Context.Flush();
    }

    /// <summary>The slots, windows and argument layout of a launch (static: its pointers do not depend on the bindings).</summary>
    private LaunchPlan Plan(KernelLaunch launch)
    {
        var limits = _dev.Summary.Limits;
        ulong align = Math.Max(4u, limits.MinStorageBufferOffsetAlignment);
        int offsetBits = _dev.Code.BufferSlots > 8 ? 28 : 29;
        var order = new List<BufferDecl>();
        var lowest = new Dictionary<BufferDecl, long>();
        foreach (var p in launch.Args.OfType<PointerArg>())
        {
            if (!lowest.TryGetValue(p.Buffer, out long low))
            {
                order.Add(p.Buffer);
                lowest[p.Buffer] = p.ByteOffset;
            }
            else
            {
                lowest[p.Buffer] = Math.Min(low, p.ByteOffset);
            }
        }

        if (order.Count > _dev.Code.BufferSlots)
        {
            throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture,
                $"{launch.Name}: {order.Count} buffers, more than the {_dev.Code.BufferSlots} storage buffer slots of this WebGPU device."));
        }

        var windows = new (ulong Offset, ulong Size)[order.Count];
        for (int i = 0; i < order.Count; i++)
        {
            var buffer = _buffers[order[i]];
            ulong start = (ulong)lowest[order[i]] / align * align;
            ulong size = Math.Min(buffer.Size - start, Math.Min(limits.MaxStorageBufferBindingSize, 1UL << offsetBits));
            windows[i] = (start, size / 4 * 4);
        }

        int bytes = launch.Args.Count(a => a is PointerArg) * 8 + launch.Args.Count(a => a is not PointerArg) * 4;
        if (bytes > WgslGridFold.FirstWord)
        {
            throw new NotSupportedException(
                $"{launch.Name}: {bytes} bytes of arguments exceed the {WgslGridFold.FirstWord} bytes of a launch's parameters (the last {ParameterStride - WgslGridFold.FirstWord} of {ParameterStride} hold a folded grid).");
        }

        uint readOnly = 0;
        if (s_readOnlyWeights)
        {
            for (int i = 0; i < order.Count; i++)
            {
                if (order[i].Kind == BufferKind.Weight)
                {
                    readOnly |= 1u << i;
                }
            }
        }

        int[] pointerSlots = s_constantSlots ? [.. launch.Args.OfType<PointerArg>().Select(p => order.IndexOf(p.Buffer))] : [];
        var (arguments, symbolWords) = StaticArguments(launch, order, windows);
        return new LaunchPlan(order, windows, readOnly, pointerSlots, arguments, symbolWords);
    }

    private void Run(IReadOnlyList<KernelLaunch> launches, Bindings bindings)
    {
        if (launches.Count == 0)
        {
            return;
        }

        var ctx = _dev.Context;
        var selected = new (KernelLaunch Launch, KernelVariant Variant)[launches.Count];
        int count = 0;
        foreach (var launch in launches)
        {
            if (launch.Select(bindings) is { } variant)
            {
                selected[count++] = (launch, variant);
            }
        }

        if (count == 0)
        {
            return;
        }

        EnsureParameters(count);

        // The parameter buffer keeps its blocks between executions (its shadow copy says what it holds): only the blocks whose
        // arguments changed (symbols, a different launch at that place) are written.
        Span<byte> block = stackalloc byte[ParameterStride];
        int firstChanged = count, lastChanged = -1;
        uint maxGroups = _dev.Summary.Limits.MaxComputeWorkgroupsPerDimension;
        var grids = new (Grid Dispatch, bool Folded)[count];
        for (int i = 0; i < count; i++)
        {
            var (launch, variant) = selected[i];
            WriteArguments(_plans[launch], bindings, block);
            grids[i] = DispatchGrid(launch, variant.Grid(bindings), maxGroups, block);
            var held = _parameterShadow.AsSpan(i * ParameterStride, ParameterStride);
            if (!block.SequenceEqual(held))
            {
                block.CopyTo(held);
                firstChanged = Math.Min(firstChanged, i);
                lastChanged = i;
            }
        }

        if (lastChanged >= 0)
        {
            ctx.WriteBuffer(_parameters, (ulong)(firstChanged * ParameterStride),
                _parameterShadow.AsSpan(firstChanged * ParameterStride, (lastChanged + 1 - firstChanged) * ParameterStride));
        }

        bool timed = Profile && ctx.HasTimestamps;
        if (timed && _querySet == 0)
        {
            _querySet = ctx.CreateTimestampQuerySet(2 * ProfileChunk);
            _queryResolve = ctx.CreateBuffer(16 * ProfileChunk, WgpuBufferUsage.QueryResolve | WgpuBufferUsage.CopySrc);
        }

        _profileMs = 0;
        long started = Stopwatch.GetTimestamp();
        for (int i = 0; i < count; i++)
        {
            var (launch, variant) = selected[i];
            var (g, folded) = grids[i];
            if (!_pipelines.TryGetValue((launch, variant.Kernel, folded), out var pipeline))
            {
                var plan = _plans[launch];
                pipeline = _pipelines[(launch, variant.Kernel, folded)] = _dev.Pipeline(variant.Kernel, plan.ReadOnlySlots, plan.PointerSlots, folded, plan.Order.Count);
            }

            nint group = BindGroup(launch, pipeline, i);
            if (timed)
            {
                int query = 2 * (i % ProfileChunk);
                ctx.DispatchTimed(pipeline.Pipeline, group, g.X, g.Y, g.Z, _querySet, (uint)query);
                if (query + 2 == 2 * ProfileChunk || i == count - 1)
                {
                    CollectProfile(selected.AsSpan(i - query / 2, query / 2 + 1));
                }
            }
            else
            {
                ctx.Dispatch(pipeline.Pipeline, group, g.X, g.Y, g.Z);
                if (s_submitDispatches > 0 && (i + 1) % s_submitDispatches == 0 && i + 1 < count)
                {
                    // The GPU starts on the first launches while the rest are recorded.
                    ctx.Flush();
                }
            }
        }

        long recorded = Stopwatch.GetTimestamp();
        ctx.Flush();
        _lastRunTimings = new SegmentRunTimings(_profileMs, Stopwatch.GetElapsedTime(started, recorded).TotalMilliseconds,
            Stopwatch.GetElapsedTime(recorded).TotalMilliseconds, 0, false, false);
    }

    // Reads the start / end times of the launches just dispatched (queries 0..2n) and adds them to ProfileData.
    private void CollectProfile(ReadOnlySpan<(KernelLaunch Launch, KernelVariant Variant)> launches)
    {
        uint queries = (uint)(2 * launches.Length);
        _dev.Context.ResolveQuerySet(_querySet, queries, _queryResolve);
        var times = new ulong[queries];
        Read(new WebGpuBuffer(_queryResolve, 16 * ProfileChunk), 0, System.Runtime.InteropServices.MemoryMarshal.AsBytes(times.AsSpan()));
        for (int i = 0; i < launches.Length; i++)
        {
            double ms = times[2 * i + 1] > times[2 * i] ? (times[2 * i + 1] - times[2 * i]) / 1e6 : 0;
            _profileMs += ms;
            string name = launches[i].Launch.Name;
            ProfileData[name] = ProfileData.TryGetValue(name, out var entry)
                ? (entry.Ms + ms, entry.Count + 1, Math.Min(entry.MinMs, ms))
                : (ms, 1, ms);
        }
    }

    // The grid to dispatch: the launch's own, or one folded (#2132, #2188; WgslGridFold) when a dimension has more than maxGroups
    // workgroups, with the fold words at the end of the launch's parameter block.
    private static (Grid Dispatch, bool Folded) DispatchGrid(KernelLaunch launch, Grid g, uint maxGroups, Span<byte> block)
    {
        if (g.X <= maxGroups && g.Y <= maxGroups && g.Z <= maxGroups)
        {
            return (g, false);
        }

        if (WgslGridFold.Split(g.X, g.Y, g.Z, maxGroups) is not var (width, height, depth))
        {
            throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture,
                $"{launch.Name}: grid {g.X} x {g.Y} x {g.Z} has more workgroups than WebGPU's {maxGroups} per dimension can hold (or 2^32 - 1)."));
        }

        BitConverter.TryWriteBytes(block[WgslGridFold.FirstWord..], g.X);
        BitConverter.TryWriteBytes(block[(WgslGridFold.FirstWord + 4)..], g.Y);
        BitConverter.TryWriteBytes(block[(WgslGridFold.FirstWord + 8)..], g.Z);
        BitConverter.TryWriteBytes(block[(WgslGridFold.FirstWord + 12)..], width);
        BitConverter.TryWriteBytes(block[(WgslGridFold.FirstWord + 16)..], height);
        return (new Grid(width, height, depth), true);
    }

    // The launch's arguments: the static bytes of the plan with the symbol words filled in.
    private static void WriteArguments(LaunchPlan plan, Bindings bindings, Span<byte> block)
    {
        plan.Arguments.CopyTo(block);
        foreach (var (offset, symbol) in plan.SymbolWords)
        {
            BitConverter.TryWriteBytes(block[offset..], (uint)(bindings[symbol.Symbol] * symbol.Multiplier));
        }
    }

    // The argument bytes that do not depend on the bindings (pointers as slot and window offset, then the scalars) and where the
    // symbols go.
    private static (byte[] Arguments, (int Offset, SymbolArg Symbol)[] SymbolWords) StaticArguments(KernelLaunch launch, List<BufferDecl> order,
        (ulong Offset, ulong Size)[] windows)
    {
        var block = new byte[ParameterStride];
        var symbols = new List<(int, SymbolArg)>();
        int off = 0;
        foreach (var p in launch.Args.OfType<PointerArg>())
        {
            int slot = order.IndexOf(p.Buffer);
            BitConverter.TryWriteBytes(block.AsSpan(off), (uint)slot);
            BitConverter.TryWriteBytes(block.AsSpan(off + 4), (uint)((ulong)p.ByteOffset - windows[slot].Offset));
            off += 8;
        }

        foreach (var arg in launch.Args)
        {
            switch (arg)
            {
                case UIntArg u:
                    BitConverter.TryWriteBytes(block.AsSpan(off), u.Value);
                    break;
                case FloatArg f:
                    BitConverter.TryWriteBytes(block.AsSpan(off), f.Value);
                    break;
                case SymbolArg symbol:
                    symbols.Add((off, symbol));
                    break;
                default:
                    continue;
            }

            off += 4;
        }

        return (block, [.. symbols]);
    }

    // Bind groups depend on the launch's buffers, the pipeline's layout and the launch's place in the parameter buffer. Slots of the
    // layout beyond the launch's buffers (a kernel whose unused slots could not be removed, #2188) get dummy buffers.
    private nint BindGroup(KernelLaunch launch, WebGpuPipeline pipeline, int index)
    {
        nint layout = pipeline.Layout;
        if (_bindGroups.TryGetValue((launch, layout, index), out nint group))
        {
            return group;
        }

        var plan = _plans[launch];
        var entries = new WebGpuBinding[1 + pipeline.StorageBindings];
        entries[0] = new WebGpuBinding(0, _parameters, (ulong)(index * ParameterStride), ParameterStride);
        for (int slot = 0; slot < pipeline.StorageBindings; slot++)
        {
            if (slot < plan.Order.Count)
            {
                entries[1 + slot] = new WebGpuBinding((uint)(1 + slot), _buffers[plan.Order[slot]].Handle, plan.Windows[slot].Offset, plan.Windows[slot].Size);
            }
            else
            {
                if (_dummies[slot] == 0)
                {
                    _dummies[slot] = _dev.Context.CreateBuffer(256, WgpuBufferUsage.Storage);
                }

                entries[1 + slot] = new WebGpuBinding((uint)(1 + slot), _dummies[slot], 0, 256);
            }
        }

        group = _dev.Context.CreateBindGroup(layout, entries);
        _bindGroups[(launch, layout, index)] = group;
        return group;
    }

    // The parameter buffer holds one block per launch of the largest run; growing it drops the bind groups that point into it.
    private void EnsureParameters(int launches)
    {
        if (launches <= _parameterLaunches)
        {
            return;
        }

        _dev.Context.Flush();
        ReleaseBindGroups();
        if (_parameters != 0)
        {
            _dev.Context.ReleaseBuffer(_parameters);
        }

        _parameterLaunches = Math.Max(launches, _program.Launches.Count);
        _parameters = _dev.Context.CreateBuffer((ulong)(_parameterLaunches * ParameterStride), WgpuBufferUsage.Storage | WgpuBufferUsage.CopyDst);
        _parameterShadow = new byte[_parameterLaunches * ParameterStride];
        _dev.Context.WriteBuffer(_parameters, 0, _parameterShadow);
    }

    private void UploadWeights()
    {
        var weights = _program.Buffers.Where(b => b.Kind == BufferKind.Weight).ToList();
        var ct = _options.CancellationToken;
        var progress = new LoadProgressCounter(_options.Progress, LoadStage.Uploading, weights.Sum(b => b.Bytes), _dev.Info.Name);
        foreach (var b in weights)
        {
            ct.ThrowIfCancellationRequested();
            long total = b.Weight?.ByteSize ?? b.InitialData?.Length ?? 0;
            var source = b.Weight?.Source;
            nint pointer = source?.TryGetPointer() ?? 0;
            long rowBytes = b.Repack != WeightRepack.None ? WeightRepacker.RowBytes(b.Repack, b.RepackRowElements) : 1;
            long chunkBytes = Math.Max(rowBytes, UploadChunkBytes - UploadChunkBytes % rowBytes);
            for (long done = 0; done < total; done += chunkBytes)
            {
                long chunk = Math.Min(chunkBytes, total - done);
                long deviceStart = WeightCopier.DeviceBytes(b, done);
                long deviceBytes = WeightCopier.DeviceBytes(b, done + chunk) - deviceStart;
                byte[] staging = ArrayPool<byte>.Shared.Rent((int)deviceBytes + 8);
                try
                {
                    unsafe
                    {
                        fixed (byte* destination = staging)
                        {
                            WeightCopier.CopyChunk(b, source, pointer, done, chunk, destination, rowBytes);
                        }
                    }

                    Write(_buffers[b], (ulong)deviceStart, staging.AsSpan(0, (int)deviceBytes));
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(staging);
                }
            }

            progress.Add(b.Bytes);
        }

        progress.Complete();
    }

    // WebGPU writes and copies whole words: an unaligned range is widened to its words (the bytes around it read back first).
    private void Write(WebGpuBuffer buffer, ulong offset, ReadOnlySpan<byte> data)
    {
        if (data.IsEmpty)
        {
            return;
        }

        ulong start = offset / 4 * 4;
        ulong end = Math.Min(buffer.Size, AlignUp(offset + (ulong)data.Length, 4));
        if (start == offset && end == offset + (ulong)data.Length)
        {
            _dev.Context.WriteBuffer(buffer.Handle, offset, data);
            return;
        }

        var words = new byte[end - start];
        _dev.Context.ReadBuffer(buffer.Handle, start, words);
        data.CopyTo(words.AsSpan((int)(offset - start)));
        _dev.Context.WriteBuffer(buffer.Handle, start, words);
    }

    private void Read(WebGpuBuffer buffer, ulong offset, Span<byte> destination)
    {
        if (destination.IsEmpty)
        {
            return;
        }

        ulong start = offset / 4 * 4;
        ulong end = Math.Min(buffer.Size, AlignUp(offset + (ulong)destination.Length, 4));
        if (start == offset && end == offset + (ulong)destination.Length)
        {
            _dev.Context.ReadBuffer(buffer.Handle, offset, destination);
            return;
        }

        var words = new byte[end - start];
        _dev.Context.ReadBuffer(buffer.Handle, start, words);
        words.AsSpan((int)(offset - start), destination.Length).CopyTo(destination);
    }

    private static ulong AlignUp(ulong value, ulong alignment) => (value + alignment - 1) / alignment * alignment;

    private void ReleaseBindGroups()
    {
        foreach (nint group in _bindGroups.Values)
        {
            _dev.Context.ReleaseBindGroup(group);
        }

        _bindGroups.Clear();
    }

    /// <inheritdoc />
    public void Dispose()
    {
        lock (_dev.Gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _inputStatistics?.Dispose();
            try
            {
                _dev.Context.Synchronize();
            }
            catch (WebGpuException)
            {
                // A lost device has nothing left to wait for.
            }

            ReleaseBindGroups();
            foreach (var (b, buffer) in _buffers)
            {
                if (!_borrowed.Contains(b) && (b.Kind != BufferKind.State || b.State is null || _options.StateScope is null))
                {
                    _dev.Context.ReleaseBuffer(buffer.Handle);
                }
            }

            foreach (nint dummy in _dummies.Where(d => d != 0))
            {
                _dev.Context.ReleaseBuffer(dummy);
            }

            if (_parameters != 0)
            {
                _dev.Context.ReleaseBuffer(_parameters);
            }

            if (_querySet != 0)
            {
                _dev.Context.ReleaseQuerySet(_querySet);
                _dev.Context.ReleaseBuffer(_queryResolve);
            }
        }
    }
}
