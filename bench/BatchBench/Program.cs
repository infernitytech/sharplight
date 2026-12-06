// BatchBench <model> [--slots 64] [--ctx 512] [--depth 256] [--sizes 1,2,4,8,16,32,64] [--reps 30] [--profile B[,B...]] [--profile-mode logits|greedy|sampled]
//            [--modes logits,download,greedy,sampled,no-logits] [--profile-top 40] [--batch 512] [--mixed D+P[x N][@S],...] [--prefill-elsewhere] [--text] [--feedback]
//            [--warmup 5] [--warmup-ms 1000] [--idle-ms N] [--refill] [--dump-steps <file>] [--log] [--exact-q8 0|1] [--kv-tokens N] [--window-slots N] [--cpu-fallback]
//            [--engine N [--gen 256] [--serial] [--engine-top-p P] [--engine-out <file>] [--engine-profile]]
// <model> is a GGUF, a .slm package or a Hugging Face safetensors directory.
// Prefills every slot with --depth random tokens, then times decode steps of the multi-sequence decoder for each batch size
// (rows = batch size). Modes per step: "logits" = logits downloaded for every row and arg-max taken on the CPU (the path without a
// device sampling head), "greedy" / "sampled" = tokens chosen on the device (temperature 0.8, top-k 40, top-p 0.95 for "sampled";
// only token ids are downloaded), "download" = logits downloaded for every row and nothing chosen (the step llama-batched-bench
// times), "no-logits" = no output row wanted. Each mode reports wall-clock min / median ms and the minimum GPU time of the step
// (command-buffer timestamps, robust against other load on a shared GPU), then the mean and the sample standard deviation of the
// wall-clock step times (the statistic llama-batched-bench's S_TG and llama-bench report: total time over the timed steps).
// --warmup N: untimed steps before the --reps timed steps of each batch size and mode (default 5).
// --warmup-ms N (#632): on Vulkan and CUDA, untimed steps of the shape about to be timed for N ms (default 1000, 0 = off) after the --warmup
// steps of the first measurement and of every later one that follows a pause of over 0.5 s, as `sharplight --bench` does (bench/Shared/
// BenchClocks.cs): after the compile an NVIDIA GPU idles at a low performance state on Vulkan, and the first timed one-row steps took 12.8
// instead of 1.42 ms (RTX 4090, Qwen3-0.6B Q8_0). The steps are truncated off again (the timed steps run at the same depths as without them);
// a model whose recurrent state cannot be truncated stops warming before its slots would overflow --ctx.
// --idle-ms N: sleeps N ms before the --warmup steps of every measurement, a forced idle for checking the warm-up with --dump-steps.
// --refill: before the warm-up and again before the timed steps of each batch size and mode, the timed slots are reset and prefilled
// to --depth, so the timed steps run at depths --depth .. --depth + reps - 1 like llama-batched-bench's passes (which clear the cache
// and prefill again). With --warmup 64 --reps 64 --refill a batch size runs llama-batched-bench -npp D -ntg 64 twice, timing the second.
// --log: the load log (rows per pass, placement plan) on stderr.
// --exact-q8 1|0: single-row Q8_0 products on the f32 matvec / the int-dot matvec (LlmLoadOptions.ExactSingleRowActivations; default:
// the backend's choice, int-dot on Vulkan, f32 on CUDA, #157).
// --dump-steps <file>: appends one CSV line per timed step (batch, mode, step, wall ms, GPU ms) for statistics of one's own.
// --profile B prints the per-kernel profile (SHARPLIGHT_VK_PROFILE) of steps with B sequences in --profile-mode (default logits).
// Per batch size it also prints the dispatch / barrier count of the step and the wall time of the first step at that size in the
// first mode (includes recording the command buffers for the new shape) next to the warm minimum.
// --mixed D+P,... times steps that mix D decode rows (slots 0..D-1) with prompt chunks of P rows (a fresh sequence from position 0
// in each of the last slots, as the serving engine's chunked prefill feeds them); "D+PxN" splits P*N prompt rows over N sequences;
// "D+P@S" / "D+PxN@S" starts the chunks at prompt position S (each step first prefills S rows of fresh prompts untimed), the later
// chunks of a chunked prompt, whose rows attend to the S rows before them (#1762); --prefill-elsewhere prefills another slot instead.
// --batch sets the decoder's rows per step (default 512). With --mixed, --profile takes the index of the mixed entry instead.
// --text: real-text routing instead of random tokens. Each slot is prefilled with a tokenized prompt of random English words (the
// vocabulary of bench/loadgen.py, the serving benchmark's prompts) and, in the greedy / sampled modes, every decode step feeds back the
// tokens the previous step chose for its rows (the serving engine's decode steps), so mixture-of-experts layers route as they do on text.
// --feedback: random-token prompts, but the chosen tokens fed back as with --text (the workload of bench/s54_vllm_decode_profile.py).
// --hold-ms N (with --mixed): after timing an entry, keep running its step for N ms and print "[stamp] <entry> <unix ms start> <end>
// steps <n> gpu_ms <mean>" on stderr, a sustained window that a power / clock sampler (bench/s73_clock_sampler.py) can be matched to.
// --mmproj <file> loads a GGUF vision / audio projector with the model; --media compiles the decoder on the multimodal decode graph, as the
// serving engine does whenever a projector is loaded (#1258: text-only steps must time as without it).
// --provider vulkan|cuda picks the GPU provider (default: the first available one, Vulkan); profiles of CUDA steps need
// SHARPLIGHT_CUDA_PROFILE-style per-launch timing, which --profile switches on per segment like on Vulkan.
using System.Diagnostics;
using Sharplight;
using Sharplight.Bench;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Llm.Serving;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Cuda;
using Sharplight.Tasks;
using Sharplight.Vulkan;

args = BenchToggles.Take(args);
var argv = args.ToList();
string? Opt(string n, string? d = null)
{
    int i = argv.IndexOf(n);
    return i >= 0 && i + 1 < argv.Count ? argv[i + 1] : d;
}

using var services = SharplightDefaults.CreateServiceProvider(s => s.AddCudaProvider());
var loader = services.GetRequiredService<ModelLoader>();
int slots = int.Parse(Opt("--slots", "64")!);
int ctx = int.Parse(Opt("--ctx", "512")!);
int depth = int.Parse(Opt("--depth", "256")!);
int reps = int.Parse(Opt("--reps", "30")!);
var sizes = Opt("--sizes", "1,2,4,8,16,32,64")!.Split(',').Select(int.Parse).Where(s => s <= slots).ToArray();
// --provider: the device to run (default: the first available accelerator; "cpu" only when named, #1320).
string? providerName = Opt("--provider");
var providers = services.GetRequiredService<ExecutionProviderCatalog>().Discover();
var provider = providers
    .First(x => x.Availability.IsAvailable && (providerName is null ? x.Provider.Name != "cpu" : x.Provider.Name == providerName)).Provider;
using var device = provider.OpenDevice(BenchDevices.Select(provider), new DeviceOptions());
// --cpu-fallback: layers that do not fit the device go to the CPU, as with the CLI's --cpu-offload (a 22 GB model on a 24 GB GPU; #1658).
var cpuProvider = argv.Contains("--cpu-fallback") ? providers.First(x => x.Provider.Name == "cpu").Provider : null;
using var cpuDevice = cpuProvider?.OpenDevice(cpuProvider.GetDevices()[0], new DeviceOptions());
// --kv-type f16|q8_0|...: element type of the KV caches (default: the model's).
Sharplight.Tensors.DataType? kvType = Opt("--kv-type") is { } kt ? Sharplight.Tensors.DataType.Get(kt) : null;
using var model = new LlmModel(TaskModel.Load(loader, new LlmLoadOptions
{
    ModelPath = argv[0],
    Devices = [new DeviceSlot { Device = device }], Fallback = cpuDevice is null ? null : new DeviceSlot { Device = cpuDevice }, ContextLength = ctx, MaxBatchTokens = int.Parse(Opt("--batch", "512")!), KvCacheType = kvType,
    Log = argv.Contains("--log") ? m => Console.Error.WriteLine(m) : null,
    ExactSingleRowActivations = Opt("--exact-q8") is { } eq ? eq == "1" : null,
    Auxiliary = Opt("--mmproj") is { } mp ? new Dictionary<string, string> { [Sharplight.Vision.AuxiliaryRoles.Mmproj] = mp } : new Dictionary<string, string>(),
}));
// --kv-tokens N: paged pool size (0: the contiguous per-slot cache; default: the paged default of slots x ctx).
long? kvTokens = Opt("--kv-tokens") is { } kv ? long.Parse(kv) : null;
// --slots 1 compiles the multi-sequence decoder for one slot (CreateBatchDecoder alone makes a session of it), so one-sequence runs measure
// a one-slot decoder and its window-sized KV pool rather than a two-slot one (#247).
// --window-slots N: the window-sized KV pool holds N slots' full windows (#366; default all). The bench steps the decoder itself, without
// the engine's window budgets, so only --sizes up to N sequences longer than a window run (larger sizes fail when the pool runs out).
int? windowSlots = Opt("--window-slots") is { } ws ? int.Parse(ws) : null;
if (argv.Contains("--log"))
{
    // The estimate a hosting loader sizes by (LlmModel.EstimateFootprint at the load's rows per step), next to what the decoder fit gives.
    var est = model.EstimateFootprint(slots, ctx, kvTokens, windowSlots: windowSlots);
    Console.Error.WriteLine($"EstimateFootprint(slots {slots}, ctx {ctx}, kv {kvTokens?.ToString() ?? "default"}, window slots {windowSlots?.ToString() ?? "all"}): "
        + $"weights {est.WeightBytes / 1048576} MiB, state {est.StateBytes / 1048576} MiB, activations {est.ActivationBytes / 1048576} MiB");
}

string? engineChats = Opt("--engine");
var dec = (MultiSequenceDecoder)model.CreateBatchDecoder(slots, ctx, null, null, kvTokens, 0, null, argv.Contains("--media"), singleSlotSession: false, windowSlots);
// In --engine mode the engine owns (and disposes) the decoder.
using var decoderOwner = engineChats is null ? dec : null;
var sampler = (IDeviceSamplingDecoder)dec;
Console.WriteLine($"decoder: {dec.GetType().Name}, slots {dec.SlotCount}, vocab {dec.VocabSize}, device sampling: {sampler.SamplesOnDevice}, "
    + $"KV {(dec.KvBlockSize > 0 ? $"paged {dec.KvBlocksTotal} x {dec.KvBlockSize}" : "contiguous")}"
    + (dec.KvWindowBlocksTotal > 0 ? $", window pool {dec.KvWindowBlocksTotal} blocks ({dec.KvWindowSlotBlocks} per slot)" : ""));
var rng = new Random(1);
bool text = argv.Contains("--text");
bool feedback = text || argv.Contains("--feedback");
string[] words = ("time year people way day man thing woman life child world school state family student group country problem hand part "
    + "place case week company system program question work government number night point home water room mother area money story "
    + "fact month lot right study book eye job word business issue side kind head house service friend father power hour game line "
    + "end member law car city community name president team minute idea kid body information back parent face others level office "
    + "door health person art war history party result change morning reason research girl guy moment air teacher force education").Split(' ');
int[] Words(int n)
{
    var ids = new List<int>();
    while (ids.Count < n)
    {
        ids.AddRange(model.Tokenizer.Encode(string.Join(' ', Enumerable.Range(0, 64).Select(_ => words[rng.Next(words.Length)])) + " ", addSpecial: false));
    }

    return [.. ids.Take(n)];
}
int[] Toks(int n) => text ? Words(n) : Enumerable.Range(0, n).Select(_ => rng.Next(1000, 30000)).ToArray();
// Prefill each slot a timed batch size reaches, in chunks of the decoder's rows per step (long depths). Slots above the largest size
// stay empty, so one sequence at a long depth fits a paged pool (--kv-tokens) sized for it.
// The decoder may take fewer rows per step than --batch when it would not fit the device otherwise.
int chunk = Math.Min(int.Parse(Opt("--batch", "512")!), dec.MaxBatchTokens);
int usedSlots = Opt("--mixed") is null ? sizes.Max() : slots;
int warmup = int.Parse(Opt("--warmup", "5")!);
bool refill = argv.Contains("--refill");
string? dumpPath = Opt("--dump-steps");
var clocks = new BenchClocks(provider.Name, int.Parse(Opt("--warmup-ms", BenchClocks.DefaultMilliseconds.ToString())!));
int idleMs = int.Parse(Opt("--idle-ms", "0")!);
void Idle()
{
    if (idleMs > 0)
    {
        Thread.Sleep(idleMs);
    }
}
void Prefill(int count)
{
    for (int s = 0; s < count; s++)
    {
        for (int done = 0; done < depth; done += chunk)
        {
            dec.Step([new SequenceInput(s, Toks(Math.Min(chunk, depth - done)), false)]);
        }
    }
}

// Resets slots 0 .. count - 1 and prefills them to --depth again (--refill).
void Refill(int count)
{
    for (int s = 0; s < count; s++)
    {
        dec.Reset(s);
    }

    Prefill(count);
}

if (engineChats is not null)
{
    await RunEngine(int.Parse(engineChats));
    return;
}

Prefill(usedSlots);
double Median(List<double> l)
{
    var sorted = l.Order().ToList();
    return sorted[sorted.Count / 2];
}

// Sample standard deviation (n - 1), as llama-bench's.
double StdDev(List<double> l)
{
    if (l.Count < 2)
    {
        return 0;
    }

    double mean = l.Average();
    return Math.Sqrt(l.Sum(x => (x - mean) * (x - mean)) / (l.Count - 1));
}

void Dump(int batch, string mode, List<double> wall, List<double> gpu)
{
    if (dumpPath is null)
    {
        return;
    }

    File.AppendAllLines(dumpPath, wall.Select((w, i) => $"{batch},{mode},{i},{w:F4},{gpu[i]:F4}"));
}

string Cell(List<double> wall, double gpuMin) => $"{wall.Min():F2} / {Median(wall):F2}, {gpuMin:F2}; mean {wall.Average():F2} ± {StdDev(wall):F2}";

var segments = dec.Compiled.Segments.OfType<IProfiledSegment>()
    .Select(v => new SegmentView(() => v.LastGpuMs, on => v.Profile = on, v.ResetProfile, v.ProfileReport, v.Stats, () => v.LastRunTimings))
    .ToList();
var tokens = new int[slots];
var logprobs = new float[slots];
uint counter = 0;

void Step(string mode, List<SequenceInput> inputs)
{
    switch (mode)
    {
        case "logits":
            foreach (var l in dec.Step(inputs)) Sampler.ArgMax(l.Span);
            break;
        case "download":
            dec.Step(inputs);
            break;
        case "no-logits":
            dec.Step([.. inputs.Select(i => i with { WantLogits = false })]);
            break;
        default:
            var row = mode == "greedy" ? SamplingRow.Greedy() : new SamplingRow { Temperature = 0.8f, TopK = 40, TopP = 0.95f, Seed = 7, Counter = counter++ };
            sampler.Step(inputs, [.. inputs.Select(_ => (SamplingRow?)row)], tokens, logprobs);
            if (feedback)
            {
                // Feed the chosen tokens back as the rows' next inputs (single-token decode rows only).
                for (int i = 0; i < inputs.Count; i++)
                {
                    if (inputs[i].Tokens.Length == 1)
                    {
                        inputs[i] = inputs[i] with { Tokens = new[] { tokens[i] } };
                    }
                }
            }
            break;
    }
}

// One untimed step that leaves the slots at their lengths (BenchClocks.Raise); false once a slot that cannot be truncated nears --ctx.
bool Untimed(string mode, List<SequenceInput> inputs)
{
    var lengths = inputs.Select(input => dec.Length(input.Slot)).ToArray();
    Step(mode, inputs);
    if (dec.CanTruncate)
    {
        for (int i = 0; i < inputs.Count; i++)
        {
            dec.Truncate(inputs[i].Slot, lengths[i]);
        }

        return true;
    }

    return inputs.All(input => dec.Length(input.Slot) + input.Tokens.Length + reps < ctx);
}

string Time(string mode, List<SequenceInput> inputs)
{
    Idle();
    if (refill)
    {
        Refill(inputs.Count);
    }

    for (int i = 0; i < warmup; i++)
    {
        Step(mode, inputs);
    }

    clocks.Raise(() => Untimed(mode, inputs));

    if (refill)
    {
        Refill(inputs.Count);
    }

    var wall = new List<double>();
    var gpu = new List<double>();
    for (int i = 0; i < reps; i++)
    {
        var sw = Stopwatch.StartNew();
        Step(mode, inputs);
        wall.Add(sw.Elapsed.TotalMilliseconds);
        gpu.Add(segments.Sum(s => s.Gpu()));
    }

    clocks.MarkBusy();
    Dump(inputs.Count, mode, wall, gpu);
    return Cell(wall, gpu.Min());
}

string[] modes = Opt("--modes", "logits,greedy,sampled,no-logits")!.Split(',');
var profileSizes = (Opt("--profile") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToHashSet();
int profileTop = int.Parse(Opt("--profile-top", "40")!);
Console.WriteLine($"Per mode: wall ms min / median, GPU ms min; mean ± sd of the wall ms over {reps} steps after {warmup} warm-up steps{(clocks.Milliseconds > 0 ? $" (+ {clocks.Milliseconds} ms on Vulkan / CUDA after a pause)" : "")}{(refill ? " (slots refilled to the depth before the warm-up and the timed steps)" : "")}; "
    + "first = wall ms of the first step at this batch size (records the shape); dispatches / barriers per step");
Console.WriteLine($"| batch | first ms | dispatches / barriers | {string.Join(" | ", modes)} |");
Console.WriteLine($"|---|---|---|{string.Concat(modes.Select(_ => "---|"))}");
string? mixed = Opt("--mixed");
int holdMs = int.Parse(Opt("--hold-ms", "0")!);
// --prefill-elsewhere (with "@S"): the untimed S rows go into another slot and the chunk starts at position 0 (the same work before each
// timed step without the chunk's keys: what the step pays for the prefill before it rather than for its position, #1762).
bool prefillElsewhere = argv.Contains("--prefill-elsewhere");
if (mixed is not null)
{
    string mode = modes[0];
    Console.WriteLine($"| decode rows | prompt rows (sequences) | first ms | dispatches / barriers | {mode} wall min / median, GPU min; mean ± sd | GPU ms per prompt row over decode-only |");
    Console.WriteLine("|---|---|---|---|---|---|");
    var baseline = new Dictionary<int, double>();
    int entry = 0;
    // Decode rows take slots 0..D-1 and prompt sequences the last N slots: D + N above --slots would feed one slot twice (the decoder
    // throws "More inputs than slots" mid-run, #1761), so reject such entries before timing any.
    foreach (string spec in mixed.Split(','))
    {
        var parts = spec.Split('+');
        var pp = parts[1].Split('@')[0].Split('x');
        int seqs = pp.Length > 1 ? int.Parse(pp[1]) : (int.Parse(pp[0]) > 0 ? 1 : 0);
        int need = int.Parse(parts[0]) + seqs * (prefillElsewhere && parts[1].Contains('@') ? 2 : 1);
        if (need > slots)
        {
            Console.Error.WriteLine($"--mixed {spec} needs {need} slots (decode rows + prompt sequences), --slots is {slots}");
            Environment.ExitCode = 2;
            return;
        }
    }

    foreach (string spec in mixed.Split(','))
    {
        var parts = spec.Split('+');
        int d = int.Parse(parts[0]);
        var at = parts[1].Split('@');
        var pp = at[0].Split('x');
        int p = int.Parse(pp[0]);
        int n = pp.Length > 1 ? int.Parse(pp[1]) : (p > 0 ? 1 : 0);
        int startAt = at.Length > 1 ? int.Parse(at[1]) : 0;
        List<SequenceInput> Inputs()
        {
            var list = Enumerable.Range(0, d).Select(s => new SequenceInput(s, new[] { rng.Next(1000, 30000) }, true)).ToList();
            for (int j = 0; j < n; j++)
            {
                int slot = slots - 1 - j;
                dec.Reset(slot);
                // "@S": the chunk continues a prompt at position S (untimed prefill of S rows first), as a serving prompt's later chunks do.
                int prefillSlot = prefillElsewhere ? slots - 1 - n - j : slot;
                dec.Reset(prefillSlot);
                for (int done = 0; done < startAt; done += chunk)
                {
                    dec.Step([new SequenceInput(prefillSlot, Toks(Math.Min(chunk, startAt - done)), false)]);
                }

                list.Add(new SequenceInput(slot, Toks(p), true));
            }

            return list;
        }

        // Fresh prompt sequences each step: Reset is free and the next input starts at position 0.
        var first = Stopwatch.StartNew();
        Step(mode, Inputs());
        double firstMs = first.Elapsed.TotalMilliseconds;
        Console.Error.WriteLine($"[first] {spec}: {firstMs:F1} ms; " + string.Join("; ", segments.Select(s => s.Timings()).Select(t => $"recorded {t.Recorded} replayed {t.Replayed} record {t.RecordMs:F1} submit {t.SubmitMs:F1} wait {t.WaitMs:F1} gpu {t.GpuMs:F1}")));
        var stats = segments.Select(s => s.Stats(d + p * n)).Aggregate((0, 0), (a, x) => (a.Item1 + x.Dispatches, a.Item2 + x.Barriers));
        Idle();
        for (int i = 0; i < 3; i++)
        {
            var again = Stopwatch.StartNew();
            Step(mode, Inputs());
            double againMs = again.Elapsed.TotalMilliseconds;
            Console.Error.WriteLine($"[run {i + 2}] {spec}: {againMs:F1} ms; " + string.Join("; ", segments.Select(s => s.Timings()).Select(t => $"recorded {t.Recorded} replayed {t.Replayed} record {t.RecordMs:F1} submit {t.SubmitMs:F1} wait {t.WaitMs:F1} gpu {t.GpuMs:F1}")));
        }

        clocks.Raise(() => Untimed(mode, Inputs()));
        var wall = new List<double>();
        var gpuSteps = new List<double>();
        for (int i = 0; i < reps; i++)
        {
            var inputs = Inputs();
            var sw = Stopwatch.StartNew();
            Step(mode, inputs);
            wall.Add(sw.Elapsed.TotalMilliseconds);
            gpuSteps.Add(segments.Sum(s => s.Gpu()));
        }

        clocks.MarkBusy();
        double gpu = gpuSteps.Min();
        Dump(d + p * n, $"{mode} {spec}", wall, gpuSteps);

        if (holdMs > 0)
        {
            long start = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            var held = Stopwatch.StartNew();
            int steps = 0;
            double gpuSum = 0;
            while (held.Elapsed.TotalMilliseconds < holdMs)
            {
                Step(mode, Inputs());
                gpuSum += segments.Sum(s => s.Gpu());
                steps++;
            }

            Console.Error.WriteLine($"[stamp] {spec} {start} {DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()} steps {steps} gpu_ms {gpuSum / steps:F3}");
        }

        if (n == 0) baseline[d] = gpu;
        string perRow = n > 0 && baseline.TryGetValue(d, out double b0) ? $"{(gpu - b0) / (p * n):F3}" : "";
        Console.WriteLine($"| {d} | {p * n} ({n}) | {firstMs:F1} | {stats.Item1} / {stats.Item2} | {Cell(wall, gpu)} | {perRow} |");
        if (profileSizes.Contains(entry))
        {
            foreach (var seg in segments)
            {
                seg.SetProfile(true);
                seg.Reset();
            }

            for (int i = 0; i < 10; i++) Step(mode, Inputs());
            foreach (var seg in segments)
            {
                Console.WriteLine($"--- profile mixed {spec} ({mode})\n{seg.Report(profileTop)}");
                seg.SetProfile(false);
            }
        }

        entry++;
    }

    Console.Error.WriteLine($"clock warm-ups: {clocks.Count}, {clocks.Spent.TotalSeconds:F1} s");
    return;
}

foreach (int b in sizes)
{
    var inputs = Enumerable.Range(0, b).Select(s => new SequenceInput(s, new[] { rng.Next(1000, 30000) }, true)).ToList();
    var first = Stopwatch.StartNew();
    Step(modes[0], inputs);
    double firstMs = first.Elapsed.TotalMilliseconds;
    var stats = segments.Select(s => s.Stats(b)).Aggregate((0, 0), (a, x) => (a.Item1 + x.Dispatches, a.Item2 + x.Barriers));
    var cells = modes.Select(m => Time(m, inputs)).ToList();
    Console.WriteLine($"| {b} | {firstMs:F1} | {stats.Item1} / {stats.Item2} | {string.Join(" | ", cells)} |");
    if (profileSizes.Contains(b))
    {
        string mode = Opt("--profile-mode", "logits")!;
        foreach (var seg in segments)
        {
            seg.SetProfile(true);
            seg.Reset();
        }

        for (int i = 0; i < 20; i++) Step(mode, inputs);
        foreach (var seg in segments)
        {
            Console.WriteLine($"--- profile batch {b} ({mode})\n{seg.Report(profileTop)}");
            seg.SetProfile(false);
        }
    }
}

Console.Error.WriteLine($"clock warm-ups: {clocks.Count}, {clocks.Spent.TotalSeconds:F1} s");

// --engine N [--gen 256] [--serial] [--engine-out <file>]: N greedy chats (prompts of --depth text tokens, distinct per chat, seed 1) through
// the serving engine (InferenceEngine on this decoder, so its admission / step budgets / preemption by main and window KV blocks, #366),
// all submitted at once (or one after the other with --serial). Prints wall time, completion tokens per second and the engine's
// preemptions; --engine-out writes each chat's generated ids (one line per chat) for token-exact comparisons between runs.
// --engine-profile: per-kernel GPU profile of the engine's steps (keys carry the step's rows; profiled steps run synchronously, so the
// wall time is not comparable then).
// --engine-top-p P: the chats sample (temperature 0.8, top-p P, seed 1000 + chat index) instead of decoding greedily, so --engine-out
// compares the device sampling kernel's choices too (#673).
async Task RunEngine(int chats)
{
    int gen = int.Parse(Opt("--gen", "256")!);
    float? topP = Opt("--engine-top-p") is { } tp ? float.Parse(tp, System.Globalization.CultureInfo.InvariantCulture) : null;
    var promptRng = new Random(1);
    var prompts = new int[chats][];
    for (int c = 0; c < chats; c++)
    {
        var ids = new List<int>();
        while (ids.Count < depth)
        {
            ids.AddRange(model.Tokenizer.Encode(string.Join(' ', Enumerable.Range(0, 64).Select(_ => words[promptRng.Next(words.Length)])) + " ", addSpecial: false));
        }

        prompts[c] = [.. ids.Take(depth)];
    }

    using var engine = new InferenceEngine(dec, model.Tokenizer, new EngineOptions());
    var ct = CancellationToken.None;
    async Task<GenerationResult> Run(int[] prompt) => await engine.Submit(new GenerationRequest
    {
        PromptTokens = prompt, MaxTokens = gen, StopAtEog = false, Logprobs = true,
        Sampling = topP is { } p ? new SamplingOptions { Temperature = 0.8f, TopP = p, Seed = 1000 + Array.IndexOf(prompts, prompt) } : SamplingOptions.Greedy,
    }, ct).CompleteAsync(ct);
    var profiled = argv.Contains("--engine-profile") ? dec.Compiled.Segments.OfType<IProfiledSegment>().ToList() : [];
    foreach (var seg in profiled)
    {
        seg.Profile = true;
        seg.ResetProfile();
    }

    var sw = Stopwatch.StartNew();
    GenerationResult[] results;
    if (argv.Contains("--serial"))
    {
        results = new GenerationResult[chats];
        for (int c = 0; c < chats; c++)
        {
            results[c] = await Run(prompts[c]);
        }
    }
    else
    {
        results = await Task.WhenAll(prompts.Select(Run));
    }

    double seconds = sw.Elapsed.TotalSeconds;
    var m = engine.GetMetrics();
    int errors = results.Count(r => r.Failure is not null);
    foreach (var r in results.Where(r => r.Failure is not null))
    {
        Console.WriteLine($"error: {r.Failure?.Message}");
    }

    foreach (var seg in profiled)
    {
        Console.WriteLine($"--- engine profile\n{seg.ProfileReport(Opt("--profile-top") is { } pt ? int.Parse(pt) : 40)}");
        seg.Profile = false;
    }

    long completion = results.Sum(r => (long)r.Logprobs.Count);
    Console.WriteLine($"engine: {chats} chats x ({depth} prompt + {gen} generated){(argv.Contains("--serial") ? ", serial" : ", concurrent")}: "
        + $"{seconds:F1} s, {completion / seconds:F1} completion tok/s, {(chats * (long)depth + completion) / seconds:F0} tok/s with prompts, "
        + $"{errors} errors, preemptions {m.Preemptions}, steps {m.Steps}, cached prompt tokens {m.CachedPromptTokens}");
    if (Opt("--engine-out") is { } outPath)
    {
        File.WriteAllLines(outPath, results.Select(r => string.Join(' ', r.Logprobs.Select(l => l.Id))));
    }
}
