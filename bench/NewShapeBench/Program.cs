using System.Diagnostics;
using System.Globalization;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Speech;
using Sharplight.Tasks;

// #2900: what a new input length costs against one seen before. Each length runs twice in a row: the first request meets a new run shape
// (recording key), the second a seen one. Prints one line per length and a summary (median new / seen, ratio).
// usage: NewShapeBench asr <model> <wav> [provider] [count] [from-s] [to-s]
//        NewShapeBench llm <model> [provider] [count] [first-words] [step-words] [max-tokens]
// The submission budget of an integrated GPU on a discrete one: SHARPLIGHT_SUBMISSION_BUDGET_MS=250 (SHARPLIGHT_LOAD_TIMING=1 logs plans).
var inv = CultureInfo.InvariantCulture;
string mode = args[0];
string modelPath = args[1];
int a = mode == "asr" ? 3 : 2;
string providerName = args.Length > a ? args[a] : "vulkan";
int count = args.Length > a + 1 ? int.Parse(args[a + 1], inv) : 20;
using var runtime = new SampleRuntime();
var provider = runtime.Providers.TryFind(providerName, out var p) ? p : throw new InvalidOperationException($"no provider {providerName}");
var deviceInfo = SampleRuntime.GetDevice(provider, null);
Console.WriteLine($"device {provider.Name}: {deviceInfo.Name}");
using var device = provider.OpenDevice(deviceInfo);
var load = Stopwatch.StartNew();
using var model = await TaskModel.LoadAsync(runtime.Loader, new TaskLoadOptions { ModelPath = modelPath, Devices = [new DeviceSlot { Device = device }] });
Console.WriteLine($"load {load.Elapsed.TotalSeconds:F1} s");
var clients = runtime.Services.GetRequiredService<TaskClientProvider>();
var newMs = new List<double>();
var seenMs = new List<double>();
int differ = 0;
if (mode == "asr")
{
    double from = args.Length > a + 2 ? double.Parse(args[a + 2], inv) : 3;
    double to = args.Length > a + 3 ? double.Parse(args[a + 3], inv) : 8;
    using var recognizer = await clients.CreateAsync<ISpeechRecognizer>(model);
    using var decoded = runtime.Services.GetRequiredService<IAudioFileDecoder>().Decode(args[2]);
    var all = decoded.ConvertTo(16000, 1).Samples.ToArray();
    // Warm-up on a length outside the sweep (first-request costs that are not per shape).
    await recognizer.TranscribeAsync(new AudioBuffer(all.AsSpan(0, Math.Min(all.Length, 16000 * 2)).ToArray(), 16000, 1), new SpeechRecognitionOptions());
    for (int i = 0; i < count; i++)
    {
        // Lengths a few mel frames apart (odd sample counts), spread over [from, to].
        int n = Math.Min(all.Length, (int)((from + (to - from) * i / Math.Max(1, count - 1)) * 16000) + 37 * i + 1);
        var clip = new AudioBuffer(all.AsSpan(0, n).ToArray(), 16000, 1);
        var sw = Stopwatch.StartNew();
        var first = await recognizer.TranscribeAsync(clip, new SpeechRecognitionOptions());
        double t1 = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        var second = await recognizer.TranscribeAsync(clip, new SpeechRecognitionOptions());
        double t2 = sw.Elapsed.TotalMilliseconds;
        newMs.Add(t1);
        seenMs.Add(t2);
        differ += first.Text == second.Text ? 0 : 1;
        Console.WriteLine($"{n / 16000.0:F4} s: new {t1,8:F1} ms, seen {t2,8:F1} ms :: {first.Text}");
    }
}
else
{
    int firstWords = args.Length > a + 2 ? int.Parse(args[a + 2], inv) : 20;
    int step = args.Length > a + 3 ? int.Parse(args[a + 3], inv) : 7;
    int maxTokens = args.Length > a + 4 ? int.Parse(args[a + 4], inv) : 8;
    using var generator = await clients.CreateAsync<ITextGenerator>(model);
    string[] words = "the quick brown fox jumps over a lazy dog while seven bright stars shine above an old quiet harbor town".Split(' ');
    string Prompt(int w) => "Summarize in one sentence: " + string.Join(" ", Enumerable.Range(0, w).Select(k => words[k % words.Length]));
    var options = new TextGenerationOptions { MaxTokens = maxTokens, Sampling = SamplingOptions.Greedy };
    await generator.GenerateAsync(Prompt(3), options);
    for (int i = 0; i < count; i++)
    {
        string prompt = Prompt(firstWords + step * i);
        var sw = Stopwatch.StartNew();
        var first = await generator.GenerateAsync(prompt, options);
        double t1 = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        var second = await generator.GenerateAsync(prompt, options);
        double t2 = sw.Elapsed.TotalMilliseconds;
        newMs.Add(t1);
        seenMs.Add(t2);
        differ += first.Text == second.Text ? 0 : 1;
        Console.WriteLine($"{firstWords + step * i,4} words: new {t1,8:F1} ms, seen {t2,8:F1} ms :: {first.Text.ReplaceLineEndings(" ")}");
    }
}

static double Median(List<double> v) => v.Order().ElementAt(v.Count / 2);
Console.WriteLine($"summary: new median {Median(newMs):F1} ms (max {newMs.Max():F1}), seen median {Median(seenMs):F1} ms (max {seenMs.Max():F1}), "
    + $"ratio of medians {Median(newMs) / Median(seenMs):F2}, texts differing new vs seen: {differ}");
