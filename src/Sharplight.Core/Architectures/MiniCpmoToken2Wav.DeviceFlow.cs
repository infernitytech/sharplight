using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// The device-resident flow of streamed chunks (#1575, <see cref="MiniCpmoToken2WavFlowGraph"/>): one stream at a time keeps its flow caches in the
/// flow graph's states, loaded from the voice's prompt cache while the first chunk's tokens are produced; its chunks run the whole flow (all Euler
/// steps, conditional and unconditional as one batch) as one graph run. Streams that start while another holds the device caches, and streams opened
/// through <see cref="OpenStream(string)"/>, keep the caches on the host (<see cref="MiniCpmoToken2WavStream"/>).
/// </summary>
internal sealed partial class MiniCpmoToken2Wav
{
    private readonly Lock _flowLock = new();
    private MiniCpmoToken2WavFlowStates? _flowStates;
    private CompiledModel? _flow;
    private MiniCpmoToken2WavStream? _flowOwner;

    /// <summary>Whether streamed chunks may use the device flow (<c>SHARPLIGHT_T2W_DEVICE_FLOW=0</c> keeps every stream's caches on the host).</summary>
    internal static bool DeviceFlowEnabled { get; } = FeatureToggles.ReadBool("SHARPLIGHT_T2W_DEVICE_FLOW") is not false;

    /// <summary>The most mel frames a chunk of the device flow has: a streamed chunk's fresh tokens and pre-lookahead, twice.</summary>
    internal int DeviceFlowFrames => 2 * (ChunkTokens + _lookahead);

    /// <summary>
    /// Gives <paramref name="stream"/> the device flow caches when no other stream holds them, compiling the flow graph on first use (or again for a voice
    /// with a longer prompt), and loads the voice's prompt cache into them. Release with <see cref="ReleaseDeviceFlow"/>. Not concurrent with the stream's
    /// chunks.
    /// </summary>
    /// <param name="stream">A stream that decoded nothing yet; its chunks then have at most <see cref="DeviceFlowFrames"/> frames.</param>
    /// <param name="cancellationToken">Cancels the compilation and the load.</param>
    /// <returns>Whether the stream got the device caches.</returns>
    internal bool TryUseDeviceFlow(MiniCpmoToken2WavStream stream, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ObjectDisposedException.ThrowIf(_disposed, this);
        int prompt = stream.Voice.PromptFrames;
        int regionRows = (2 * DeviceFlowFrames) + prompt + MiniCpmoToken2WavStream.HistoryFrames;
        lock (_flowLock)
        {
            if (_flowOwner is not null || stream.Chunks > 0)
            {
                return false;
            }

            long started = Stopwatch.GetTimestamp();
            if (_flow is null || _flowStates!.RegionRows < regionRows)
            {
                DisposeDeviceFlow();
                var states = new MiniCpmoToken2WavFlowStates(_steps, _blocks, regionRows);
                var weights = _model.Definition.Weights;
                var graph = MiniCpmoToken2WavFlowGraph.BuildFlow(name => weights.GetValueOrDefault(name), states, _guidance);
                var bounds = new Dictionary<string, long>
                {
                    [MiniCpmoToken2WavGraphs.FrameSymbol] = DeviceFlowFrames,
                    [MiniCpmoToken2WavFlowGraph.KeepSymbol] = regionRows,
                };
                var flow = _model.Compile(graph, bounds, cancellationToken: cancellationToken);
                if (TaskModel.SingleDevice(flow) is null)
                {
                    // Split over devices: the prompt-cache graph could not share the states. Host caches.
                    flow.Dispose();
                    return false;
                }

                // Zeroed states: attention kernels may load key / value rows outside a row's span before masking them.
                flow.ResetState();
                (_flow, _flowStates) = (flow, states);
            }

            regionRows = _flowStates!.RegionRows;
            double compiledMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
            var (readMs, initCompileMs, loadMs) = LoadPromptCache(stream, regionRows, cancellationToken);
            stream.UseDeviceFlow(regionRows, DeviceFlowFrames);
            _flowOwner = stream;
            if (MiniCpmoToken2WavChunkTiming.Enabled)
            {
                Console.Error.WriteLine($"[t2w-timing] device flow for a stream: {Stopwatch.GetElapsedTime(started).TotalMilliseconds:F1} ms (flow compile "
                    + $"{compiledMs:F1}, prompt cache read {readMs:F1} + its graph's compile beyond the read {initCompileMs:F1} + upload and run {loadMs:F1} ms; "
                    + $"regions of {regionRows} rows, {_flowStates.Bytes / (1 << 20)} MiB of states)");
            }

            return true;
        }
    }

    /// <summary>Gives the device flow caches back if <paramref name="stream"/> holds them.</summary>
    /// <param name="stream">The stream.</param>
    internal void ReleaseDeviceFlow(MiniCpmoToken2WavStream stream)
    {
        lock (_flowLock)
        {
            if (ReferenceEquals(_flowOwner, stream))
            {
                _flowOwner = null;
            }
        }
    }

    // Loads the stream's flow caches before its first chunk: into the device caches when the stream gets them, else into its buffers.
    private void PrepareStream(MiniCpmoToken2WavStream stream, CancellationToken cancellationToken)
    {
        if (DeviceFlowEnabled && TryUseDeviceFlow(stream, cancellationToken))
        {
            return;
        }

        long started = Stopwatch.GetTimestamp();
        stream.Prefetch((2 * ChunkTokens) + MiniCpmoToken2WavStream.HistoryFrames, cancellationToken);
        if (MiniCpmoToken2WavChunkTiming.Enabled)
        {
            Console.Error.WriteLine($"[t2w-timing] host flow caches for a stream: prompt cache read {Stopwatch.GetElapsedTime(started).TotalMilliseconds:F1} ms");
        }
    }

    // The voice's prompt cache into the states, at the end of each region (rows R − P … R − 1), through a graph sharing the flow graph's states. The graph's
    // inputs hold the whole prompt cache (~200 MB for openbmb's voice), so it is compiled per stream (while the cache is read from the voice into native
    // staging memory) and disposed right after its run. Returns the read, compile and upload + run times for the timing line.
    private unsafe (double ReadMs, double CompileMs, double LoadMs) LoadPromptCache(MiniCpmoToken2WavStream stream, int regionRows, CancellationToken cancellationToken)
    {
        var voice = stream.Voice;
        int prompt = voice.PromptFrames;
        var states = _flowStates!;
        var flow = _flow!;
        long started = Stopwatch.GetTimestamp();
        var compile = Task.Run(() => _model.CompileSharingStates(MiniCpmoToken2WavFlowGraph.BuildInit(states), flow,
            new Dictionary<string, long> { [MiniCpmoToken2WavFlowGraph.PromptSymbol] = prompt }, cancellationToken), cancellationToken);
        int length = prompt * MiniCpmoToken2WavGraphs.Heads * 2 * MiniCpmoToken2WavGraphs.HeadDim;
        int convLength = 4 * MiniCpmoToken2WavGraphs.Hidden;
        int caches = 2 * states.Steps * states.Blocks;
        // Native, so the ~200 MB go back at once (#1566: large managed arrays waited for a GC and paged the 16 GB Mac).
        float* staged = (float*)NativeMemory.Alloc((nuint)caches * (nuint)length, sizeof(float));
        CompiledModel? init = null;
        try
        {
            var conv = new float[caches * convLength];
            for (int c = 0; c < caches; c++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int batch = c % 2;
                int step = c / 2 / states.Blocks;
                int block = c / 2 % states.Blocks;
                voice.ReadBlockCache(batch, step, block, new Span<float>(staged + ((long)c * length), length)).CopyTo(conv.AsSpan(c * convLength));
            }

            double readMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
            init = compile.GetAwaiter().GetResult() ?? throw new InvalidOperationException("The prompt-cache graph could not share the flow graph's states.");
            double compiledMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
            for (int c = 0; c < caches; c++)
            {
                int batch = c % 2;
                int step = c / 2 / states.Blocks;
                int block = c / 2 % states.Blocks;
                init.SetInput<float>(Input(init, MiniCpmoToken2WavFlowGraph.InitKvInput(batch, step, block)), new ReadOnlySpan<float>(staged + ((long)c * length), length));
                if (batch == 1)
                {
                    init.SetInput<float>(Input(init, MiniCpmoToken2WavFlowGraph.InitConvInput(step, block)), conv.AsSpan((c - 1) * convLength, 2 * convLength));
                }
            }

            var run = new RunParameters();
            run.Symbols[MiniCpmoToken2WavFlowGraph.PromptSymbol] = prompt;
            run.Scalars[MiniCpmoToken2WavFlowGraph.InitConditionalScalar] = regionRows - prompt;
            run.Scalars[MiniCpmoToken2WavFlowGraph.InitUnconditionalScalar] = (2L * regionRows) - prompt;
            run.Scalars[MiniCpmoToken2WavFlowGraph.ZeroScalar] = 0;
            init.Run(run);
            // Reading the output waits for the writes.
            init.GetOutput<float>("done", new float[8 * MiniCpmoToken2WavGraphs.Hidden]);
            return (readMs, compiledMs - readMs, Stopwatch.GetElapsedTime(started).TotalMilliseconds - compiledMs);
        }
        finally
        {
            if (init is null)
            {
                // Failed or cancelled before the compiled graph was taken: wait for the compilation (it stops on the token) and dispose its result.
                ((IAsyncResult)compile).AsyncWaitHandle.WaitOne();
                init = compile.IsCompletedSuccessfully ? compile.Result : null;
            }

            init?.Dispose();
            NativeMemory.Free(staged);
        }
    }

    // The whole flow of a device-flow stream's chunk: the chunk's mel [F, 80] from the starting noise x.
    private float[] FlowChunk(MiniCpmoToken2WavStream stream, float[] x, float[] mu, float[] speaker, bool last, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var flow = _flow ?? throw new InvalidOperationException("The device flow is not compiled.");
        const int bins = MiniCpmoToken2WavGraphs.MelBins;
        int frames = x.Length / bins;
        int region = _flowStates!.RegionRows;
        var (start, keep, keepTo) = stream.DeviceChunk(frames, last);
        long started = Stopwatch.GetTimestamp();

        var mu2 = new float[2 * x.Length];
        mu.CopyTo(mu2, 0);
        var speaker2 = new float[2 * x.Length];
        for (int r = 0; r < frames; r++)
        {
            speaker.CopyTo(speaker2, r * bins);
        }

        var spans = new int[2 * frames];
        var spansUnconditional = new int[2 * frames];
        for (int r = 0; r < frames; r++)
        {
            (spans[2 * r], spans[(2 * r) + 1]) = (start, frames + stream.EstimatorFrames);
            (spansUnconditional[2 * r], spansUnconditional[(2 * r) + 1]) = (region + start, frames + stream.EstimatorFrames);
        }

        var keepUnconditional = new int[keep.Length];
        for (int i = 0; i < keep.Length; i++)
        {
            keepUnconditional[i] = region + keep[i];
        }

        flow.SetInput<float>(Input(flow, MiniCpmoToken2WavFlowGraph.SampleInput), x);
        flow.SetInput<float>(Input(flow, MiniCpmoToken2WavFlowGraph.MeanInput), mu2);
        flow.SetInput<float>(Input(flow, MiniCpmoToken2WavFlowGraph.SpeakerInput), speaker2);
        flow.SetInput<float>(Input(flow, MiniCpmoToken2WavFlowGraph.CondInput), new float[2 * x.Length]);
        flow.SetInput<int>(Input(flow, MiniCpmoToken2WavFlowGraph.ConditionalRowsInput), [.. Enumerable.Range(0, frames)]);
        flow.SetInput<int>(Input(flow, MiniCpmoToken2WavFlowGraph.UnconditionalRowsInput), [.. Enumerable.Range(frames, frames)]);
        flow.SetInput<int>(Input(flow, MiniCpmoToken2WavFlowGraph.ConditionalSpansInput), spans);
        flow.SetInput<int>(Input(flow, MiniCpmoToken2WavFlowGraph.UnconditionalSpansInput), spansUnconditional);
        flow.SetInput<int>(Input(flow, MiniCpmoToken2WavFlowGraph.KeepConditionalInput), keep);
        flow.SetInput<int>(Input(flow, MiniCpmoToken2WavFlowGraph.KeepUnconditionalInput), keepUnconditional);
        flow.SetInput<int>(Input(flow, MiniCpmoToken2WavFlowGraph.ConvTailInput), [frames, frames + 1]);
        var run = new RunParameters();
        run.Symbols[MiniCpmoToken2WavGraphs.FrameSymbol] = frames;
        run.Symbols[MiniCpmoToken2WavFlowGraph.KeepSymbol] = keep.Length;
        run.Scalars[MiniCpmoToken2WavFlowGraph.WriteConditionalScalar] = start;
        run.Scalars[MiniCpmoToken2WavFlowGraph.WriteUnconditionalScalar] = region + start;
        run.Scalars[MiniCpmoToken2WavFlowGraph.KeepConditionalScalar] = keepTo;
        run.Scalars[MiniCpmoToken2WavFlowGraph.KeepUnconditionalScalar] = region + keepTo;
        run.Scalars[MiniCpmoToken2WavFlowGraph.ZeroScalar] = 0;
        flow.Run(run);
        var mel = new float[x.Length];
        flow.GetOutput<float>(MiniCpmoToken2WavFlowGraph.MelOutput, mel);
        _timing?.Add(MiniCpmoToken2WavChunkTiming.Part.Flow, started, flow);
        return mel;
    }

    private void DisposeDeviceFlow()
    {
        _flow?.Dispose();
        _flow = null;
        _flowStates = null;
    }
}
