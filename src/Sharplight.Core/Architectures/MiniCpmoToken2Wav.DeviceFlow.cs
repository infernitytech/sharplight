using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// The device-resident flow of streamed chunks (#1575, <see cref="MiniCpmoToken2WavFlowGraph"/>): one stream at a time keeps its flow caches in the
/// flow graph's states, loaded from the voice's prompt cache while the first chunk's tokens are produced; its chunks run the whole flow (all Euler
/// steps, conditional and unconditional as one batch) as one graph run. Streams that start while another holds the device caches, and streams opened
/// through <see cref="OpenStream(string)"/>, keep the caches on the host (<see cref="MiniCpmoToken2WavStream"/>).
/// <para>
/// #1583: the conformer layer caches are states too (the encoder over states, compiled in the flow graph's state scope), and the states keep a resident
/// copy of the last loaded voice's prompt cache, so the next stream of that voice starts with a device copy instead of reading and uploading ~200 MB.
/// </para>
/// </summary>
internal sealed partial class MiniCpmoToken2Wav
{
    private readonly Lock _flowLock = new();
    private MiniCpmoToken2WavFlowStates? _flowStates;
    private CompiledModel? _flow;
    private CompiledModel? _stateEncoder;
    private MiniCpmoToken2WavStream? _flowOwner;
    // The voice whose prompt cache the states' resident copy holds (weak: a removed voice is not kept alive by it).
    private WeakReference<MiniCpmoToken2WavVoice>? _residentVoice;

    /// <summary>Whether streamed chunks may use the device flow (<c>SHARPLIGHT_T2W_DEVICE_FLOW=0</c> keeps every stream's caches on the host).</summary>
    internal static bool DeviceFlowEnabled { get; } = FeatureToggles.ReadBool("SHARPLIGHT_T2W_DEVICE_FLOW") is not false;

    /// <summary>
    /// Whether the device caches keep a resident copy of the last loaded voice's prompt cache (#1583; <c>SHARPLIGHT_T2W_RESIDENT_VOICE=0</c> reads and
    /// uploads it per stream as #1575 did, saving its device memory, ~190 MB for openbmb's voice).
    /// </summary>
    internal static bool ResidentVoiceEnabled { get; } = FeatureToggles.ReadBool("SHARPLIGHT_T2W_RESIDENT_VOICE") is not false;

    /// <summary>Whether the last stream given the device caches started from the resident copy of its voice's prompt cache (tests, timing).</summary>
    internal bool LastDeviceFlowFromResidentCopy { get; private set; }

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
        var voice = stream.Voice;
        int prompt = voice.PromptFrames;
        int regionRows = (2 * DeviceFlowFrames) + prompt + MiniCpmoToken2WavStream.HistoryFrames;
        // The conformer's cache before a chunk has at most the prompt's tokens and half the history frames (else it was trimmed), then the chunk's.
        int tokenRows = voice.PromptTokens + (MiniCpmoToken2WavStream.HistoryFrames / 2) + (DeviceFlowFrames / 2);
        lock (_flowLock)
        {
            if (_flowOwner is not null || stream.Chunks > 0)
            {
                return false;
            }

            long started = Stopwatch.GetTimestamp();
            bool resident = ResidentVoiceEnabled;
            if (_flow is null || _flowStates!.RegionRows < regionRows || _flowStates.TokenRows < tokenRows
                || (resident && (_flowStates.PristineFrames < prompt || _flowStates.PristineTokens < voice.PromptTokens)))
            {
                DisposeDeviceFlow();
                if (!CompileDeviceFlow(regionRows, resident ? prompt : 0, tokenRows, resident ? voice.PromptTokens : 0, cancellationToken))
                {
                    return false;
                }
            }

            regionRows = _flowStates!.RegionRows;
            double compiledMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
            string load;
            LastDeviceFlowFromResidentCopy = IsResident(voice) && CopyResidentVoice(voice, regionRows);
            if (LastDeviceFlowFromResidentCopy)
            {
                load = $"prompt cache copied from the resident copy {Stopwatch.GetElapsedTime(started).TotalMilliseconds - compiledMs:F1} ms";
            }
            else
            {
                // The load overwrites the resident copy's rows: no voice is resident until it completed.
                _residentVoice = null;
                var (readMs, initCompileMs, loadMs) = LoadPromptCache(stream, regionRows, cancellationToken);
                _residentVoice = _flowStates.HasPristine && _flow!.CanCopyStateRows && _stateEncoder!.CanCopyStateRows ? new(voice) : null;
                load = $"prompt cache read {readMs:F1} + its graph's compile beyond the read {initCompileMs:F1} + upload and run {loadMs:F1} ms";
            }

            stream.UseDeviceFlow(regionRows, DeviceFlowFrames);
            _flowOwner = stream;
            if (MiniCpmoToken2WavChunkTiming.Enabled)
            {
                Console.Error.WriteLine($"[t2w-timing] device flow for a stream: {Stopwatch.GetElapsedTime(started).TotalMilliseconds:F1} ms (flow compile "
                    + $"{compiledMs:F1}, {load}; regions of {regionRows} rows, {_flowStates.Bytes / (1 << 20)} MiB of states, "
                    + $"{_flowStates.PristineBytes / (1 << 20)} MiB of them the resident prompt cache)");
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

    // Compiles the flow graph and the encoder over states sharing its state scope (the encoder allocates the conformer states, before any per-stream
    // prompt-cache graph borrows them). False when the graphs are split over devices: the stream keeps host caches.
    private bool CompileDeviceFlow(int regionRows, int pristineFrames, int tokenRows, int pristineTokens, CancellationToken cancellationToken)
    {
        var states = new MiniCpmoToken2WavFlowStates(_steps, _blocks, regionRows, pristineFrames, _layers, _upLayers, tokenRows, pristineTokens);
        var weights = _model.Definition.Weights;
        WeightInfo? Lookup(string name) => weights.GetValueOrDefault(name);
        var bounds = new Dictionary<string, long>
        {
            [MiniCpmoToken2WavGraphs.FrameSymbol] = DeviceFlowFrames,
            [MiniCpmoToken2WavFlowGraph.KeepSymbol] = regionRows,
        };
        var flow = _model.Compile(MiniCpmoToken2WavFlowGraph.BuildFlow(Lookup, states, _guidance), bounds, cancellationToken: cancellationToken);
        CompiledModel? encoder = null;
        try
        {
            if (TaskModel.SingleDevice(flow) is not null)
            {
                var encoderBounds = new Dictionary<string, long>
                {
                    [WellKnown.TokenSymbol] = DeviceFlowFrames / 2,
                    [MiniCpmoToken2WavGraphs.PromptSymbol] = tokenRows,
                    [MiniCpmoToken2WavGraphs.KeepSymbol] = tokenRows,
                    [MiniCpmoToken2WavGraphs.UpKeepSymbol] = 2L * tokenRows,
                };
                encoder = _model.CompileSharingStates(MiniCpmoToken2WavGraphs.BuildEncoder(Lookup, _layers, _upLayers, _lookahead, states), flow, encoderBounds,
                    cancellationToken);
            }
        }
        finally
        {
            if (encoder is null)
            {
                // Split over devices: the other graphs could not share the states. Host caches.
                flow.Dispose();
            }
        }

        if (encoder is null)
        {
            return false;
        }

        // Zeroed states: attention kernels may load key / value rows outside a row's span before masking them.
        flow.ResetState();
        encoder.ResetState();
        (_flow, _stateEncoder, _flowStates) = (flow, encoder, states);
        return true;
    }

    private bool IsResident(MiniCpmoToken2WavVoice voice) => _residentVoice is { } resident && resident.TryGetTarget(out var held) && ReferenceEquals(held, voice);

    // The resident copy of the voice's prompt cache into the live rows: the flow's P rows of each evaluation to R − P, the convolution rows, the conformer
    // layers' prompt rows to row 0. False (nothing copied) when a segment cannot copy state rows.
    private bool CopyResidentVoice(MiniCpmoToken2WavVoice voice, int regionRows)
    {
        var states = _flowStates!;
        int prompt = voice.PromptFrames;
        string[] kv = [.. states.Keys.Select(d => d.Name), .. states.Values.Select(d => d.Name)];
        string[] conv = [.. states.Conv.Select(d => d.Name)];
        string[] tokenLayers = [.. states.Layers.Where((_, l) => states.LayerScale(l) == 1).Select(d => d.Name)];
        string[] upLayers = [.. states.Layers.Where((_, l) => states.LayerScale(l) == 2).Select(d => d.Name)];
        // The encoder allocated the conformer states and copies them; the flow graph's are the flow's (a segment copies the states it allocated, and
        // copying a range twice where a provider copies borrowed states too is harmless).
        return _flow!.CopyStateRows(kv, 2 * regionRows, regionRows - prompt, prompt)
            && _flow.CopyStateRows(kv, (2 * regionRows) + states.PristineFrames, (2 * regionRows) - prompt, prompt)
            && _flow.CopyStateRows(conv, 4, 0, 4)
            && _stateEncoder!.CopyStateRows(tokenLayers, states.TokenRows, 0, voice.PromptTokens)
            && _stateEncoder.CopyStateRows(upLayers, 2 * states.TokenRows, 0, 2 * voice.PromptTokens);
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

    // The voice's prompt cache into the states, at the end of each region (rows R − P … R − 1), the conformer's from row 0, and into the resident copy's
    // rows when the states have them, through a graph sharing the flow graph's states. The graph's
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
            new Dictionary<string, long> { [MiniCpmoToken2WavFlowGraph.PromptSymbol] = prompt, [MiniCpmoToken2WavFlowGraph.PromptTokenSymbol] = voice.PromptTokens },
            cancellationToken), cancellationToken);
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

            for (int l = 0; l < states.Layers.Length; l++)
            {
                init.SetInput<float>(Input(init, MiniCpmoToken2WavFlowGraph.InitLayerInput(l)), voice.LayerCache(l));
            }

            var run = new RunParameters();
            run.Symbols[MiniCpmoToken2WavFlowGraph.PromptSymbol] = prompt;
            run.Symbols[MiniCpmoToken2WavFlowGraph.PromptTokenSymbol] = voice.PromptTokens;
            run.Scalars[MiniCpmoToken2WavFlowGraph.InitConditionalScalar] = regionRows - prompt;
            run.Scalars[MiniCpmoToken2WavFlowGraph.InitUnconditionalScalar] = (2L * regionRows) - prompt;
            run.Scalars[MiniCpmoToken2WavFlowGraph.ZeroScalar] = 0;
            if (states.HasPristine)
            {
                run.Scalars[MiniCpmoToken2WavFlowGraph.InitPristineConditionalScalar] = 2L * regionRows;
                run.Scalars[MiniCpmoToken2WavFlowGraph.InitPristineUnconditionalScalar] = (2L * regionRows) + states.PristineFrames;
                run.Scalars[MiniCpmoToken2WavFlowGraph.InitPristineConvScalar] = 4;
                run.Scalars[MiniCpmoToken2WavFlowGraph.InitPristineLayerScalar] = states.TokenRows;
                run.Scalars[MiniCpmoToken2WavFlowGraph.InitPristineUpLayerScalar] = 2L * states.TokenRows;
            }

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

    // The encoder over device-flow states for a chunk: the cached rows to read, the rows to write back and where (the stream's DeviceConformer).
    private static void SetDeviceConformer(CompiledModel encoder, MiniCpmoToken2WavStream stream, int count, bool last, RunParameters run)
    {
        int cached = stream.ConformerTokens;
        var (keep, keepTo, upKeep, upKeepTo) = stream.DeviceConformer(count, last);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.CacheRowsInput), [.. Enumerable.Range(0, cached)]);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.UpCacheRowsInput), [.. Enumerable.Range(0, 2 * cached)]);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.KeepInput), keep);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.UpKeepInput), upKeep);
        run.Symbols[MiniCpmoToken2WavGraphs.KeepSymbol] = keep.Length;
        run.Symbols[MiniCpmoToken2WavGraphs.UpKeepSymbol] = upKeep.Length;
        run.Scalars[MiniCpmoToken2WavGraphs.KeepToScalar] = keepTo;
        run.Scalars[MiniCpmoToken2WavGraphs.UpKeepToScalar] = upKeepTo;
    }

    private void DisposeDeviceFlow()
    {
        // The graphs sharing the flow graph's states go first.
        _stateEncoder?.Dispose();
        _stateEncoder = null;
        _flow?.Dispose();
        _flow = null;
        _flowStates = null;
        _residentVoice = null;
    }
}
