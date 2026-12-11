using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Speech;
using Sharplight.Tasks;

// #2871: transcribes a list of WAV files with one speech recognizer (CPU, one model load) under several request configurations and appends
// one JSON line per file and configuration (text, segments with times, mean log probability, no-speech probability).
// usage: WhisperClipSweep <model> <list-of-wavs-file> <out.jsonl> [configs]
// A configuration is granularity:language[:flags]: granularity none | segment | word; language lang (from the file name: mls-german* / *-de
// -> de, mls-french* -> fr, else en) or auto (detected); flags prev (Prompt = the previous file's text of the first configuration),
// fb (TemperatureFallbackOptions.Whisper), cond (ConditionOnPreviousText). Default: none:lang,segment:lang,word:lang,none:auto,segment:auto.
// A/B the #2871 changes with SHARPLIGHT_SPEECH_COMPACT_SILENCE=0 / SHARPLIGHT_SPEECH_ALTERNATE_MODE=0, #2888 with SHARPLIGHT_SPEECH_CONTINUE_END=0.
string modelPath = args[0];
string[] files = File.ReadAllLines(args[1]).Where(l => l.Length > 0).ToArray();
string outPath = args[2];
string[] configs = args.Length > 3 ? args[3].Split(',') : ["none:lang", "segment:lang", "word:lang", "none:auto", "segment:auto"];
using var runtime = new SampleRuntime();
var provider = runtime.SelectProvider(true);
using var device = provider.OpenDevice(SampleRuntime.GetDevice(provider, null));
using var model = await TaskModel.LoadAsync(runtime.Loader, new TaskLoadOptions { ModelPath = modelPath, Devices = [new DeviceSlot { Device = device }] });
using var recognizer = await runtime.Services.GetRequiredService<TaskClientProvider>().CreateAsync<ISpeechRecognizer>(model);
var decoder = runtime.Services.GetRequiredService<IAudioFileDecoder>();
using var output = new StreamWriter(outPath, append: true);
string previous = "";
foreach (string file in files)
{
    using var audio = decoder.Decode(file);
    string lang = Path.GetFileName(file).StartsWith("mls-german") || Path.GetFileName(file).Contains("-de") ? "de"
        : Path.GetFileName(file).StartsWith("mls-french") ? "fr" : "en";
    string nextPrevious = "";
    foreach (string config in configs)
    {
        var parts = config.Split(':');
        var ts = parts[0] switch { "none" => TimestampGranularity.None, "word" => TimestampGranularity.Word, _ => TimestampGranularity.Segment };
        var options = new SpeechRecognitionOptions
        {
            Timestamps = ts, Language = parts[1] == "auto" ? null : lang,
            Prompt = parts.Contains("prev") && previous.Length > 0 ? previous : null,
            TemperatureFallback = parts.Contains("fb") ? TemperatureFallbackOptions.Whisper : null,
            ConditionOnPreviousText = parts.Contains("cond"),
        };
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var result = await recognizer.TranscribeAsync(audio, options);
        var line = JsonSerializer.Serialize(new
        {
            file = Path.GetFileName(file), config, seconds = sw.Elapsed.TotalSeconds, text = result.Text,
            words = result.Text.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length,
            segments = result.Segments.Select(s => new { s = s.Start.TotalSeconds, e = s.End.TotalSeconds, t = s.Text, lp = s.AverageLogProbability, ns = s.NoSpeechProbability }),
        });
        output.WriteLine(line);
        if (config == configs[0])
        {
            nextPrevious = result.Text;
        }
        output.Flush();
        Console.Out.Flush();
        Console.WriteLine($"{Path.GetFileName(file)} {config} {sw.Elapsed.TotalSeconds:F1}s chars={result.Text.Length} :: {result.Text}");
    }
    previous = nextPrevious;
}
