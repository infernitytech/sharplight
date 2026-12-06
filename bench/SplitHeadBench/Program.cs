// SplitHeadBench <model> [--max-allocation MiB] [--no-sparse] [--prompt N] [--decode N] [--runs N] [--ctx N] [--dump out.f32] [--toggle NAME=VALUE]
//
// A phone-like device (#1001, #759): the first Vulkan device (SHARPLIGHT_VK_DEVICES / VK_DRIVER_FILES pick it, e.g. llvmpipe) opened with
// DeviceMemoryLimits.MaxAllocation = --max-allocation MiB and, with --no-sparse, sparse binding disabled, so every weight above the limit
// (a Qwen3-0.6B f16 LM head: 151936 x 1024 = 311 MB) is split into row ranges whose products a Concat marked split_products joins.
// Per run: a prompt step of --prompt tokens (fresh context), then --decode greedy single-row steps. Prints the median prompt step and the
// median / mean decode step over all runs after the first (warm-up), and a SHA-256 of the logits of every step (last prompt row + each
// decode step, f32) — equal between two processes iff the logits are bit-identical. --dump writes those logits (f32, one run).
// --all-logits: the prompt step returns the logits of every prompt row (SequenceInput.LogitsRows, as PplBench and speculative
// verification ask), so the head's products have --prompt rows and store their columns strided (#759); else the last row's only.
// --profile: one more run with the engine's per-launch GPU timestamps, reported for the prompt step and for the decode steps.
// Compare the in-place products with the copy form by running twice, the second with --toggle SHARPLIGHT_NO_SPLIT_PRODUCTS_IN_PLACE=1.
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.Extensions.DependencyInjection;
using Sharplight;
using Sharplight.Bench;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

args = BenchToggles.Take(args);
var argv = args.ToList();
string? Opt(string n, string? d = null)
{
    int i = argv.IndexOf(n);
    return i >= 0 && i + 1 < argv.Count ? argv[i + 1] : d;
}

int promptTokens = int.Parse(Opt("--prompt", "16")!);
int decodeSteps = int.Parse(Opt("--decode", "32")!);
int runs = int.Parse(Opt("--runs", "4")!);
int ctx = int.Parse(Opt("--ctx", "256")!);
using var services = SharplightDefaults.CreateServiceProvider();
var loader = services.GetRequiredService<ModelLoader>();
var provider = services.GetRequiredService<ExecutionProviderCatalog>().Discover()
    .First(x => x.Availability.IsAvailable && x.Provider.Name == "vulkan").Provider;
var options = new DeviceOptions();
if (Opt("--max-allocation") is { } mib)
{
    options.MemoryLimits.MaxAllocation = long.Parse(mib) << 20;
}

if (argv.Contains("--no-sparse"))
{
    options.DisabledFeatures.Add(DeviceFeatures.SparseBinding);
}

var info = BenchDevices.Select(provider);
using var device = provider.OpenDevice(info, options);
Console.Error.WriteLine($"device: {info.Name}, largest weight buffer {device.LargestWeightBuffer >> 20} MiB, "
    + $"split products in place: {FeatureToggles.Read("SHARPLIGHT_NO_SPLIT_PRODUCTS_IN_PLACE") is null or "0"}");
var load = Stopwatch.StartNew();
using var model = new LlmModel(TaskModel.Load(loader, new LlmLoadOptions
{
    ModelPath = argv[0],
    Devices = [new DeviceSlot { Device = device }],
    ContextLength = ctx,
    MaxBatchTokens = Math.Max(promptTokens, 1),
}));
Console.Error.WriteLine($"load: {load.Elapsed.TotalSeconds:F1} s");
bool allLogits = argv.Contains("--all-logits");
InferenceSession? session = null;
IBatchDecoder dec;
CompiledModel compiled;
if (allLogits)
{
    // Two slots: the multi-sequence decoder, which returns logits for several rows of a step (the session decoder: the last row's only).
    var multi = (MultiSequenceDecoder)model.CreateBatchDecoder(2, ctx, maxLogitsRows: promptTokens, kvCacheTokens: 0);
    dec = multi;
    compiled = multi.Compiled;
}
else
{
    // The single-slot decoder CreateBatchDecoder(1, ...) returns, built here so that its session's segments can be profiled.
    session = model.CreateSession();
    dec = new SessionBatchDecoder(session, ownsSession: false);
    compiled = session.Compiled;
}

using var sessionOwner = session;
using var decOwner = dec;
const string Text = "The history of the city begins in the Roman period, when a small settlement grew up on the northern bank of the river. "
    + "Over the following centuries it became a centre of trade, and by the twelfth century its markets drew merchants from across the region.";
var prompt = model.Tokenizer.Encode(Text, addSpecial: true, parseSpecial: false).Take(promptTokens).ToArray();
if (prompt.Length < promptTokens)
{
    throw new InvalidOperationException($"the text has only {prompt.Length} tokens");
}

var promptMs = new List<double>();
var decodeMs = new List<double>();
byte[]? firstHash = null;
List<int>? tokens = null;
for (int run = 0; run < runs; run++)
{
    using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    using var dump = run == 0 && Opt("--dump") is { } path ? File.Create(path) : null;
    var generated = new List<int>();
    dec.Reset(0);
    var input = prompt;
    for (int step = 0; step <= decodeSteps; step++)
    {
        var watch = Stopwatch.StartNew();
        var logits = dec.Step([new SequenceInput(0, input, true, LogitsRows: step == 0 && allLogits ? promptTokens : 1)])[0].Span;
        double ms = watch.Elapsed.TotalMilliseconds;
        if (run > 0)
        {
            (step == 0 ? promptMs : decodeMs).Add(ms);
        }

        var bytes = MemoryMarshal.AsBytes(logits);
        hash.AppendData(bytes);
        dump?.Write(bytes);
        int best = Argmax(logits[^dec.VocabSize..]);
        generated.Add(best);
        input = [best];
    }

    var digest = hash.GetHashAndReset();
    if (firstHash is null)
    {
        firstHash = digest;
        tokens = generated;
    }
    else if (!digest.AsSpan().SequenceEqual(firstHash))
    {
        Console.Error.WriteLine($"run {run}: the logits differ from run 0 (not deterministic)");
    }
}

if (argv.Contains("--profile"))
{
    var profiled = compiled.Segments.OfType<IProfiledSegment>().ToList();
    void Phase(string name, Action run)
    {
        foreach (var seg in profiled)
        {
            seg.Profile = true;
            seg.ResetProfile();
        }

        run();
        foreach (var seg in profiled)
        {
            seg.Profile = false;
            Console.WriteLine($"--- {name} profile\n{seg.ProfileReport(int.Parse(Opt("--profile-top", "40")!))}");
        }
    }

    dec.Reset(0);
    int next = 0;
    Phase("prompt", () => next = Argmax(dec.Step([new SequenceInput(0, prompt, true, LogitsRows: allLogits ? promptTokens : 1)])[0].Span[^dec.VocabSize..]));
    Phase("decode", () =>
    {
        for (int step = 0; step < decodeSteps; step++)
        {
            next = Argmax(dec.Step([new SequenceInput(0, new[] { next })])[0].Span);
        }
    });
}

static int Argmax(ReadOnlySpan<float> logits)
{
    int best = 0;
    for (int k = 1; k < logits.Length; k++)
    {
        if (logits[k] > logits[best])
        {
            best = k;
        }
    }

    return best;
}

static double Median(List<double> v)
{
    var s = v.Order().ToArray();
    return s.Length == 0 ? double.NaN : s.Length % 2 == 1 ? s[s.Length / 2] : (s[s.Length / 2 - 1] + s[s.Length / 2]) / 2;
}

Console.WriteLine($"prompt {promptTokens} tokens: median {Median(promptMs):F1} ms over {promptMs.Count} runs");
Console.WriteLine($"decode: median {Median(decodeMs):F2} ms, mean {decodeMs.Average():F2} ms over {decodeMs.Count} steps ({1000 / Median(decodeMs):F1} tok/s)");
Console.WriteLine($"logits sha256: {Convert.ToHexString(firstHash!)}");
Console.WriteLine($"text: {model.Tokenizer.Decode(tokens!.ToArray())}");
