// PplBench <model> --text file.txt [--provider cuda|vulkan|cpu] [--cpu-offload] [--seq 2048] [--chunk 2048] [--tokens 8192] [--dump out.f16 [--dump-seqs 1]]
//          [--ids out.ids] [--kv-type f16|q8_0|f8e4m3_b32|...] [--exact-q8 0|1] [--score-from N] [--bos 0|1|auto] [--prefix "<chat turn>"]
// PplBench --compare a.f16 b.f16 [--vocab V] [--seq S --score-from N]
// Perplexity of a model on a fixed text through the prompt path: the text's tokens (no special tokens) are cut into sequences of --seq
// tokens (up to --tokens in all), each a fresh context, fed in steps of --chunk rows with logits for every row (SequenceInput.LogitsRows, LlmModel.CreateBatchDecoder's maxLogitsRows),
// so every row is computed as a prompt row (the prompt-sized GEMMs). Prints the perplexity over all predicted tokens (each sequence's
// tokens 2..seq), the mean negative log-likelihood, and per sequence. --dump stores the f16 logits of every row of the first
// --dump-seqs sequences; --compare reads two such dumps and prints the mean and max KL(a || b) of the softmaxes, the top-1 agreement
// and the largest logit difference (docs/benchmarks.md section 86); with --seq / --score-from only the rows the PPL scores (#1368), plus the
// median and 99th percentile KL (llama-perplexity --kl-divergence's figures). --ids writes the token ids (one line, comma separated), so other
// engines (vLLM's prompt_logprobs) can score the same tokens. --kv-type sets the KV cache element type (default: the model's, f16); with
// --chunk of a few rows the steps read the cache through the decode kernels instead of the prompt kernels. The wall time of the steps
// (by depth, mean over the sequences after the first, which warms up) is printed after the PPL. --prefill-only: the last row's logits only
// (steps of --chunk rows where all rows' logits would not fit), so only the step times count (the prompt path's prefill, no PPL).
// --exact-q8 1|0: single-row Q8_0 products (--chunk 1) on the f32 / the int-dot matvec (LlmLoadOptions.ExactSingleRowActivations; default: the
// backend's choice, int-dot on Vulkan, f32 on CUDA).
// --score-from N counts only the predictions from position N on (the logits of rows N..seq-2), as llama-perplexity does with N = seq / 2
// (it scores the second half of each context), so the two PPLs compare (#1251).
// --bos 1 puts the BOS token before the text and makes it the first token of every sequence, as llama-perplexity does for vocabularies
// that add a BOS (Gemma: without it the PPL is ~4x llama-perplexity's); auto does so when the tokenizer adds a BOS; 0 (default) never (#1293).
// --prefix "<text>" (#1375) starts every sequence with these tokens (special tokens parsed, after the BOS), then seq - prefix tokens of the
// text, so an instruction-tuned model reads the text as its own reply: Gemma 4 26B-A4B scores raw wikitext at PPL ~35,000 (out of
// distribution, where rounding noise decides) and inside a model turn at ~17. Keep --score-from past the prefix; --ids writes the
// sequences as fed (prefix included), which hf_logits.py --prefix reads.
using System.Runtime.InteropServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight;
using Sharplight.Bench;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Cuda;
using Sharplight.Tasks;

args = BenchToggles.Take(args);
var argv = args.ToList();
string? Opt(string n, string? d = null)
{
    int i = argv.IndexOf(n);
    return i >= 0 && i + 1 < argv.Count ? argv[i + 1] : d;
}

if (Opt("--compare") is { } first)
{
    Compare(first, argv[argv.IndexOf("--compare") + 2]);
    return;
}

int seq = int.Parse(Opt("--seq", "2048")!);
int chunk = int.Parse(Opt("--chunk", seq.ToString())!);
int maxTokens = int.Parse(Opt("--tokens", "8192")!);
int scoreFrom = int.Parse(Opt("--score-from", "0")!);
bool prefillOnly = argv.Contains("--prefill-only");
using var services = SharplightDefaults.CreateServiceProvider(s => s.AddCudaProvider());
var loader = services.GetRequiredService<ModelLoader>();
string? providerName = Opt("--provider");
var provider = services.GetRequiredService<ExecutionProviderCatalog>().Discover()
    .First(x => x.Availability.IsAvailable && (providerName is null ? x.Provider.Name != "cpu" : x.Provider.Name == providerName)).Provider;
using var device = provider.OpenDevice(BenchDevices.Select(provider), new DeviceOptions());
// --cpu-offload (#1402): the CPU takes what does not fit the GPU (models larger than the device, e.g. Qwen4-35B-A3B Q4_K_M on a 24 GB GPU).
IComputeDevice? cpuDevice = null;
if (argv.Contains("--cpu-offload") && provider.Name != "cpu")
{
    var cpuProvider = services.GetRequiredService<ExecutionProviderCatalog>().Discover().First(x => x.Provider.Name == "cpu").Provider;
    cpuDevice = cpuProvider.OpenDevice(cpuProvider.GetDevices()[0], new DeviceOptions());
}

using var cpuDeviceOwner = cpuDevice;
using var model = new LlmModel(TaskModel.Load(loader, new LlmLoadOptions
{
    ModelPath = argv[0],
    Devices = [new DeviceSlot { Device = device }], Fallback = cpuDevice is null ? null : new DeviceSlot { Device = cpuDevice },
    ContextLength = seq, MaxBatchTokens = chunk,
    KvCacheType = Opt("--kv-type") is { } kvType ? Sharplight.Tensors.DataType.Get(kvType) : null,
    ExactSingleRowActivations = Opt("--exact-q8") is { } exact ? exact == "1" : null,
}));
// The open single-sequence decoder with logits for every row of a step (#1972: CreateBatchDecoder's maxLogitsRows; before, the multi-sequence
// decoder of Sharplight Server). Each logits row costs vocabulary x 4 bytes of device activations (248,320 floats per row of a Qwen3.8
// vocabulary): lower --chunk where --chunk rows do not fit. Steps use the decoder's row limits (#1297).
using var dec = model.CreateBatchDecoder(1, seq, maxLogitsRows: prefillOnly ? 1 : chunk);
int stepRows = Math.Min(chunk, prefillOnly ? dec.MaxBatchTokens : Math.Min(dec.MaxBatchTokens, dec.MaxLogitsRows));
if (stepRows < chunk)
{
    Console.Error.WriteLine($"--chunk {chunk}: the decoder takes at most {dec.MaxBatchTokens} rows per step ({dec.MaxLogitsRows} logits rows) on this device; "
        + $"steps of {stepRows} rows.");
    chunk = stepRows;
}

int vocab = dec.VocabSize;
string text = File.ReadAllText(Opt("--text")!);
string bosMode = Opt("--bos", "0")!;
int? bos = bosMode == "1" || (bosMode == "auto" && model.Tokenizer.AddBos) ? model.Tokenizer.BosId : null;
var textIds = model.Tokenizer.Encode(text, addSpecial: false, parseSpecial: false);
int[] all;
if (Opt("--prefix") is { } prefixText)
{
    // Every sequence: [BOS] prefix, then the next seq - prefix tokens of the text.
    var prefix = (bos is { } pb ? new[] { pb } : []).Concat(model.Tokenizer.Encode(prefixText, addSpecial: false, parseSpecial: true)).ToArray();
    int window = seq - prefix.Length;
    if (window <= 0 || scoreFrom < prefix.Length)
    {
        throw new ArgumentException($"--prefix is {prefix.Length} tokens: --seq {seq} must be longer and --score-from {scoreFrom} at least that.");
    }

    all = [.. Enumerable.Range(0, Math.Min(maxTokens / seq, textIds.Length / window)).SelectMany(s => prefix.Concat(textIds.Skip(s * window).Take(window)))];
    bos = null;
}
else
{
    all = (bos is { } b0 ? textIds.Prepend(b0) : textIds).Take(maxTokens).ToArray();
}

if (Opt("--ids") is { } idsPath)
{
    File.WriteAllText(idsPath, string.Join(",", all));
}

int sequences = all.Length / seq;
string? dumpPath = Opt("--dump");
int dumpSeqs = int.Parse(Opt("--dump-seqs", "1")!);
using var dump = dumpPath is null ? null : File.Create(dumpPath);
var row16 = new Half[vocab];
double nllAll = 0;
long countAll = 0;
var argmax = new List<int>();
// Wall time of the decoder steps (logits download included, scoring excluded) per step index: the prompt path's time at each depth.
var stepMs = new double[(seq + chunk - 1) / chunk];
for (int s = 0; s < sequences; s++)
{
    var ids = all.AsSpan(s * seq, seq).ToArray();
    if (bos is { } b)
    {
        ids[0] = b;
    }

    dec.Reset(0);
    double nll = 0;
    int count = 0;
    for (int at = 0; at < seq; at += chunk)
    {
        int n = Math.Min(chunk, seq - at);
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        var logits = dec.Step([new SequenceInput(0, ids.AsMemory(at, n), true, LogitsRows: prefillOnly ? 1 : n)])[0].Span;
        if (s > 0 || sequences == 1)
        {
            stepMs[at / chunk] += System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds / Math.Max(1, sequences - 1);
        }

        if (prefillOnly)
        {
            continue;
        }

        for (int r = 0; r < n; r++)
        {
            var row = logits.Slice(r * vocab, vocab);
            int p = at + r;
            float max = float.NegativeInfinity;
            int best = 0;
            for (int v = 0; v < vocab; v++)
            {
                if (row[v] > max)
                {
                    max = row[v];
                    best = v;
                }
            }

            argmax.Add(best);
            if (p + 1 < seq && p >= scoreFrom)
            {
                double sum = 0;
                for (int v = 0; v < vocab; v++)
                {
                    sum += Math.Exp(row[v] - max);
                }

                nll += max + Math.Log(sum) - row[ids[p + 1]];
                count++;
            }

            if (dump is not null && s < dumpSeqs)
            {
                for (int v = 0; v < vocab; v++)
                {
                    row16[v] = (Half)row[v];
                }

                dump.Write(MemoryMarshal.AsBytes<Half>(row16));
            }
        }
    }

    Console.WriteLine($"sequence {s}: {count} tokens, mean NLL {nll / count:F5}, PPL {Math.Exp(nll / count):F4}");
    nllAll += nll;
    countAll += count;
}

Console.WriteLine($"{sequences} sequences of {seq} tokens ({all.Length} tokens of text), steps of {chunk} rows: {countAll} predictions, "
    + $"mean NLL {nllAll / countAll:F5}, PPL {Math.Exp(nllAll / countAll):F4}");
Console.WriteLine($"step ms (mean over sequences 2..{sequences}, by depth): {string.Join(" ", stepMs.Select(x => x.ToString("F1", System.Globalization.CultureInfo.InvariantCulture)))}; "
    + $"sum {stepMs.Sum():F1} ms");
Console.WriteLine("argmax hash " + argmax.Aggregate(17L, (h, x) => h * 31 + x).ToString("x"));

void Compare(string a, string b)
{
    // Read row by row: a dump of 16 x 512 rows of a 262,144 vocabulary is 4.3 GB, past File.ReadAllBytes' 2 GB limit (#1374).
    using var sa = File.OpenRead(a);
    using var sb = File.OpenRead(b);
    int v = int.Parse(Opt("--vocab", "151936")!);
    long rows = Math.Min(sa.Length, sb.Length) / 2 / v;
    var ha = new Half[v];
    var hb = new Half[v];
    // --seq S --score-from N: only the rows PPL scores (positions N..S-2 of each sequence of S rows), as llama-perplexity's KL does (#1368).
    int compareSeq = int.Parse(Opt("--seq", "0")!);
    int compareFrom = int.Parse(Opt("--score-from", "0")!);
    double klSum = 0, klMax = 0, diffMax = 0;
    int same = 0, scored = 0;
    var kls = new List<double>();
    var pa = new double[v];
    var pb = new double[v];
    for (long r = 0; r < rows; r++)
    {
        sa.ReadExactly(MemoryMarshal.AsBytes<Half>(ha));
        sb.ReadExactly(MemoryMarshal.AsBytes<Half>(hb));
        if (compareSeq > 0 && (r % compareSeq < compareFrom || r % compareSeq + 1 >= compareSeq))
        {
            continue;
        }

        scored++;
        ReadOnlySpan<Half> ra = ha;
        ReadOnlySpan<Half> rb = hb;
        int ia = Softmax(ra, pa), ib = Softmax(rb, pb);
        same += ia == ib ? 1 : 0;
        double kl = 0;
        for (int i = 0; i < v; i++)
        {
            if (pa[i] > 0)
            {
                kl += pa[i] * (Math.Log(pa[i]) - Math.Log(Math.Max(pb[i], 1e-300)));
            }

            diffMax = Math.Max(diffMax, Math.Abs((double)ra[i] - (double)rb[i]));
        }

        klSum += kl;
        klMax = Math.Max(klMax, kl);
        kls.Add(kl);
    }

    kls.Sort();
    double Percentile(double q) => kls.Count == 0 ? 0 : kls[Math.Min(kls.Count - 1, (int)(q * kls.Count))];
    Console.WriteLine($"{scored} rows: KL mean {klSum / scored:E3} median {Percentile(0.5):E3} 99% {Percentile(0.99):E3} max {klMax:E3}, "
        + $"top-1 agreement {same}/{scored} ({100.0 * same / scored:F2} %), max |logit diff| {diffMax:F4}");
}

static int Softmax(ReadOnlySpan<Half> row, double[] p)
{
    double max = double.NegativeInfinity;
    int best = 0;
    for (int i = 0; i < row.Length; i++)
    {
        if ((double)row[i] > max)
        {
            max = (double)row[i];
            best = i;
        }
    }

    double sum = 0;
    for (int i = 0; i < row.Length; i++)
    {
        p[i] = Math.Exp((double)row[i] - max);
        sum += p[i];
    }

    for (int i = 0; i < row.Length; i++)
    {
        p[i] /= sum;
    }

    return best;
}
