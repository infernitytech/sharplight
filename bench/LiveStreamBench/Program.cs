using System.Diagnostics;
using System.Runtime.CompilerServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Speech;
using Sharplight.Tasks;

// #2870: live transcription at real-time pace, as a dictation app feeds it: the recording arrives in pieces of `piece` samples (16 kHz mono) every
// piece / 16000 s, then the stream ends. Prints each update's time from the stream's start, the first word's latency, how far the updates lag
// behind the audio (wall clock at the update − audio received) and the final's delay after the last piece.
// usage: LiveStreamBench <model> <wav> [provider|cpu] [interval-ms] [piece-samples] [seconds-cut] [language] [repeats]
string modelPath = args[0];
string wav = args[1];
string providerName = args.Length > 2 ? args[2] : "vulkan";
double intervalMs = args.Length > 3 ? double.Parse(args[3], System.Globalization.CultureInfo.InvariantCulture) : 32;
int piece = args.Length > 4 ? int.Parse(args[4], System.Globalization.CultureInfo.InvariantCulture) : 512;
double cut = args.Length > 5 ? double.Parse(args[5], System.Globalization.CultureInfo.InvariantCulture) : 0;
string? language = args.Length > 6 && args[6] != "-" ? args[6] : null;
int repeats = args.Length > 7 ? int.Parse(args[7], System.Globalization.CultureInfo.InvariantCulture) : 2;

using var runtime = new SampleRuntime();
var provider = providerName == "cpu" ? runtime.SelectProvider(true)
    : runtime.Providers.TryFind(providerName, out var p) ? p : throw new InvalidOperationException($"no provider {providerName}");
var deviceInfo = SampleRuntime.GetDevice(provider, null);
Console.WriteLine($"device {provider.Name}: {deviceInfo.Name}");
using var device = provider.OpenDevice(deviceInfo);
var load = Stopwatch.StartNew();
using var model = await TaskModel.LoadAsync(runtime.Loader, new TaskLoadOptions { ModelPath = modelPath, Devices = [new DeviceSlot { Device = device }] });
using var recognizer = await runtime.Services.GetRequiredService<TaskClientProvider>().CreateAsync<ISpeechRecognizer>(model);
Console.WriteLine($"load {load.Elapsed.TotalSeconds:F1} s");
var decoder = runtime.Services.GetRequiredService<IAudioFileDecoder>();
using var decoded = decoder.Decode(wav);
var all = decoded.ConvertTo(16000, 1).Samples.ToArray();
var samples = cut > 0 ? all.AsSpan(0, Math.Min(all.Length, (int)(cut * 16000))).ToArray() : all;
double duration = samples.Length / 16000.0;
Console.WriteLine($"clip {duration:F2} s, pieces of {piece}, interval {intervalMs} ms, language {language ?? "(none)"}");
var options = new SpeechRecognitionOptions { Language = language, Live = new LiveTranscriptionOptions { UpdateInterval = TimeSpan.FromMilliseconds(intervalMs) } };
for (int r = 0; r < repeats; r++)
{
    var clock = new Stopwatch();
    var feed = new FeedState();
    var updates = new List<(double At, SpeechRecognitionUpdate Update)>();
    clock.Start();
    await foreach (var update in recognizer.TranscribeLiveAsync(Feed(samples, piece, clock, feed), options))
    {
        updates.Add((clock.Elapsed.TotalSeconds, update));
    }

    double firstWord = updates.FirstOrDefault(u => u.Update.Text.Trim().Length > 0).At;
    double final = updates.Count > 0 ? updates[^1].At - feed.EndedAt : double.NaN;
    double maxLag = updates.Where(u => u.Update.Received.TotalSeconds > 0).Select(u => u.At - u.Update.Received.TotalSeconds).DefaultIfEmpty().Max();
    string text = string.Join(" ", updates.Where(u => u.Update.Kind == SpeechRecognitionUpdateKind.Final).Select(u => u.Update.Text.Trim()));
    Console.WriteLine($"run {r}: {updates.Count} updates, first word {firstWord:F2} s, final {final:F2} s after the last piece, "
        + $"max lag {maxLag:F2} s, feed ended {feed.EndedAt:F2} s (audio {duration:F2} s)");
    if (Environment.GetEnvironmentVariable("LIVE_BENCH_UPDATES") == "1")
    {
        foreach (var (at, u) in updates)
        {
            Console.WriteLine($"  {at,7:F3} s received {u.Received.TotalSeconds,6:F2} {u.Kind,-7} {u.Text}");
        }
    }

    Console.WriteLine($"  text: {text}");
}

static async IAsyncEnumerable<AudioBuffer> Feed(float[] samples, int piece, Stopwatch clock, FeedState state, [EnumeratorCancellation] CancellationToken token = default)
{
    for (int at = 0; at < samples.Length; at += piece)
    {
        // Real-time pace: piece k is available at k · piece / 16 kHz.
        double due = (double)at / 16000;
        double wait = due - clock.Elapsed.TotalSeconds;
        if (wait > 0)
        {
            await Task.Delay(TimeSpan.FromSeconds(wait), token);
        }

        int n = Math.Min(piece, samples.Length - at);
        yield return new AudioBuffer(samples.AsSpan(at, n).ToArray(), 16000, 1);
    }

    double end = (double)samples.Length / 16000;
    double rest = end - clock.Elapsed.TotalSeconds;
    if (rest > 0)
    {
        await Task.Delay(TimeSpan.FromSeconds(rest), token);
    }

    state.EndedAt = clock.Elapsed.TotalSeconds;
}
