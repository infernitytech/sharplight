using System.Buffers;
using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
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
/// First part (#2093): no weight streaming, no sparse experts, no shared weights or arenas between segments (each segment owns its
/// buffers; states are shared by the segments of one graph), no transfer-queue overlap and no recording reuse beyond cached bind groups.
/// </remarks>
internal sealed class WebGpuSegment : ICompiledSegment
{
    /// <summary>Bytes reserved per launch in the parameter buffer (WebGPU's default storage offset alignment).</summary>
    private const int ParameterStride = 256;

    private const long UploadChunkBytes = 8 << 20;

    private readonly WebGpuDevice _dev;
    private readonly KernelProgram _program;
    private readonly CompileOptions _options;
    private readonly Dictionary<BufferDecl, WebGpuBuffer> _buffers = [];
    private readonly HashSet<BufferDecl> _borrowed = [];
    private readonly Dictionary<KernelLaunch, LaunchPlan> _plans = [];
    private readonly Dictionary<(KernelLaunch Launch, nint Layout, int Base), nint> _bindGroups = [];
    private readonly nint[] _dummies;
    private nint _parameters;
    private int _parameterLaunches;
    private bool _disposed;

    internal WebGpuSegment(WebGpuDevice dev, GraphSegment segment, KernelProgram program, CompileOptions options)
    {
        if (options.StreamWeights || options.SparseExpertSlots > 0)
        {
            throw new NotSupportedException("The WebGPU provider does not stream weights or experts yet (#2093).");
        }

        if (program.InputStatisticsCollector is not null)
        {
            throw new NotSupportedException("The WebGPU provider does not collect matmul input statistics yet (#2093).");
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
                for (int i = 0; i < _dummies.Length; i++)
                {
                    _dummies[i] = ctx.CreateBuffer(256, WgpuBufferUsage.Storage);
                }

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
            Span<byte> count = stackalloc byte[4];
            foreach (var (symbol, slot) in _program.ProducedSymbols)
            {
                Read(_buffers[slot.Buffer], (ulong)slot.ByteOffset, count);
                parameters.Symbols[symbol] = Math.Clamp(BitConverter.ToInt32(count), 0, _options.Bound(symbol));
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
        if (bytes > ParameterStride)
        {
            throw new NotSupportedException($"{launch.Name}: {bytes} bytes of arguments exceed the {ParameterStride} bytes of a launch's parameters.");
        }

        return new LaunchPlan(order, windows);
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
        byte[] parameters = ArrayPool<byte>.Shared.Rent(count * ParameterStride);
        try
        {
            Array.Clear(parameters, 0, count * ParameterStride);
            for (int i = 0; i < count; i++)
            {
                WriteArguments(selected[i].Launch, bindings, parameters.AsSpan(i * ParameterStride, ParameterStride));
            }

            ctx.WriteBuffer(_parameters, 0, parameters.AsSpan(0, count * ParameterStride));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(parameters);
        }

        uint maxGroups = _dev.Summary.Limits.MaxComputeWorkgroupsPerDimension;
        for (int i = 0; i < count; i++)
        {
            var (launch, variant) = selected[i];
            var pipeline = _dev.Pipeline(variant.Kernel);
            var g = variant.Grid(bindings);
            if (g.X > maxGroups || g.Y > maxGroups || g.Z > maxGroups)
            {
                throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture,
                    $"{launch.Name}: grid {g.X} x {g.Y} x {g.Z} exceeds WebGPU's {maxGroups} workgroups per dimension."));
            }

            ctx.Dispatch(pipeline.Pipeline, BindGroup(launch, pipeline.Layout, i), g.X, g.Y, g.Z);
        }

        ctx.Flush();
    }

    private void WriteArguments(KernelLaunch launch, Bindings bindings, Span<byte> block)
    {
        var plan = _plans[launch];
        int off = 0;
        foreach (var p in launch.Args.OfType<PointerArg>())
        {
            int slot = plan.Order.IndexOf(p.Buffer);
            BitConverter.TryWriteBytes(block[off..], (uint)slot);
            BitConverter.TryWriteBytes(block[(off + 4)..], (uint)((ulong)p.ByteOffset - plan.Windows[slot].Offset));
            off += 8;
        }

        foreach (var arg in launch.Args)
        {
            switch (arg)
            {
                case UIntArg u:
                    BitConverter.TryWriteBytes(block[off..], u.Value);
                    break;
                case FloatArg f:
                    BitConverter.TryWriteBytes(block[off..], f.Value);
                    break;
                case SymbolArg s:
                    BitConverter.TryWriteBytes(block[off..], (uint)(bindings[s.Symbol] * s.Multiplier));
                    break;
                default:
                    continue;
            }

            off += 4;
        }
    }

    // Bind groups depend on the launch's buffers, the pipeline's layout and the launch's place in the parameter buffer.
    private nint BindGroup(KernelLaunch launch, nint layout, int index)
    {
        if (_bindGroups.TryGetValue((launch, layout, index), out nint group))
        {
            return group;
        }

        var plan = _plans[launch];
        var entries = new WebGpuBinding[1 + _dummies.Length];
        entries[0] = new WebGpuBinding(0, _parameters, (ulong)(index * ParameterStride), ParameterStride);
        for (int slot = 0; slot < _dummies.Length; slot++)
        {
            entries[1 + slot] = slot < plan.Order.Count
                ? new WebGpuBinding((uint)(1 + slot), _buffers[plan.Order[slot]].Handle, plan.Windows[slot].Offset, plan.Windows[slot].Size)
                : new WebGpuBinding((uint)(1 + slot), _dummies[slot], 0, 256);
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
        }
    }
}
