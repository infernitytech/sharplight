using System.Globalization;
using Android.Graphics;
using Android.Util;
using Android.Views;
using Sharplight.Cpu;
using Sharplight.Runtime;

namespace Sharplight.AndroidSample;

/// <summary>
/// The sample's one screen: the CPU device's capabilities, the model files, a pad to draw a digit for mnist-12 (ONNX), and a question for
/// SmolLM2-135M-Instruct with its tok/s. Started with the boolean extra <c>selftest</c>, it draws a fixed 7, asks a fixed question and logs
/// the results under the tag <see cref="LogTag"/> (.github/workflows/android.yml reads them from logcat).
/// </summary>
[Activity(Name = "dev.sharplight.sample.MainActivity", Label = "@string/app_name", MainLauncher = true)]
public sealed class MainActivity : Activity
{
    /// <summary>The logcat tag of the sample's lines.</summary>
    public const string LogTag = "SharplightSample";

    private const string SelfTestQuestion = "What is the capital of France?";

    private readonly CpuProvider cpu = new();
    private DeviceInfo device = null!;
    private ModelStore store = null!;
    private DigitClassifier? classifier;
    private SmallLlm? llm;
    private bool busy;

    private TextView modelsText = null!;
    private DigitPad pad = null!;
    private TextView digitText = null!;
    private EditText question = null!;
    private TextView replyText = null!;
    private TextView speedText = null!;

    /// <inheritdoc/>
    protected override void OnCreate(Bundle? savedInstanceState)
    {
        base.OnCreate(savedInstanceState);
        device = cpu.GetDevices()[0];
        store = new ModelStore(GetExternalFilesDir(null)?.AbsolutePath ?? FilesDir!.AbsolutePath);
        SetContentView(BuildLayout());
        UpdateModels();
        Log.Info(LogTag, $"device {device.Name}: " + string.Join(", ", device.Capabilities.OrderBy(c => c.Key, StringComparer.Ordinal).Select(c => $"{c.Key}={c.Value}")));
        if (Intent?.GetBooleanExtra("selftest", false) == true)
        {
            _ = SelfTestAsync();
        }
    }

    /// <inheritdoc/>
    protected override void OnDestroy()
    {
        classifier?.Dispose();
        if (llm is { } model)
        {
            // Off the UI thread's synchronization context, so the disposal cannot wait for this thread.
            Task.Run(() => model.DisposeAsync().AsTask()).Wait();
        }
        base.OnDestroy();
    }

    private View BuildLayout()
    {
        var column = new LinearLayout(this) { Orientation = Orientation.Vertical };
        int padding = Dp(16);
        column.SetPadding(padding, padding, padding, padding);

        column.AddView(Heading("CPU device"));
        column.AddView(new TextView(this) { Text = DeviceReport.Format(device), Typeface = Typeface.Monospace });

        column.AddView(Heading("Models"));
        modelsText = new TextView(this);
        column.AddView(modelsText);
        column.AddView(Button("Download models", () => Run(DownloadAsync)));

        column.AddView(Heading("Digit (mnist-12, ONNX)"));
        pad = new DigitPad(this);
        column.AddView(pad);
        var digitButtons = new LinearLayout(this) { Orientation = Orientation.Horizontal };
        digitButtons.AddView(Button("Classify", () => Run(ClassifyAsync)));
        digitButtons.AddView(Button("Clear", pad.Clear));
        digitButtons.AddView(Button("Sample 7", pad.DrawSample));
        column.AddView(digitButtons);
        digitText = new TextView(this) { Typeface = Typeface.Monospace };
        column.AddView(digitText);

        column.AddView(Heading("Chat (SmolLM2-135M-Instruct, GGUF)"));
        question = new EditText(this) { Text = SelfTestQuestion };
        column.AddView(question);
        column.AddView(Button("Generate", () => Run(() => AskAsync(question.Text ?? ""))));
        replyText = new TextView(this);
        column.AddView(replyText);
        speedText = new TextView(this) { Typeface = Typeface.Monospace };
        column.AddView(speedText);

        var scroll = new ScrollView(this);
        scroll.AddView(column);
        return scroll;
    }

    private TextView Heading(string text)
    {
        var view = new TextView(this) { Text = text, Typeface = Typeface.DefaultBold };
        view.SetTextSize(ComplexUnitType.Sp, 18);
        view.SetPadding(0, Dp(16), 0, Dp(4));
        return view;
    }

    private Button Button(string text, Action onClick)
    {
        var button = new Button(this) { Text = text };
        button.Click += (_, _) => onClick();
        return button;
    }

    private int Dp(int value) => (int)(value * Resources!.DisplayMetrics!.Density);

    private void UpdateModels()
        => modelsText.Text = $"{store.Folder}\n" + string.Join('\n', ModelStore.All.Select(m => $"{(store.Has(m) ? "✓" : "✗")} {m.Description}"));

    /// <summary>Runs one action at a time off the UI thread and shows its failure.</summary>
    private async void Run(Func<Task> action)
    {
        if (busy)
        {
            return;
        }

        busy = true;
        try
        {
            await action();
        }
        catch (Exception e)
        {
            Log.Error(LogTag, e.ToString());
            Toast.MakeText(this, e.Message, ToastLength.Long)!.Show();
        }
        finally
        {
            busy = false;
            UpdateModels();
        }
    }

    private async Task DownloadAsync()
    {
        var progress = new Progress<string>(line => modelsText.Text = line);
        foreach (var model in ModelStore.All)
        {
            await Task.Run(() => store.EnsureAsync(model, progress));
        }
    }

    private async Task<(int Digit, float Probability, TimeSpan Time)> ClassifyAsync()
    {
        float[] pixels = pad.ToPixels();
        digitText.Text = "…";
        var (probabilities, time) = await Task.Run(async () =>
        {
            classifier ??= new DigitClassifier(cpu, device, await store.EnsureAsync(ModelStore.Mnist, new Progress<string>()));
            return classifier.Classify(pixels);
        });
        int digit = Array.IndexOf(probabilities, probabilities.Max());
        digitText.Text = $"digit {digit} ({probabilities[digit]:P1}), run {time.TotalMilliseconds:F1} ms, load {classifier!.LoadTime.TotalMilliseconds:F0} ms\n"
            + string.Join("  ", probabilities.Select((p, i) => $"{i}:{p:F2}"));
        return (digit, probabilities[digit], time);
    }

    private async Task<ChatReply> AskAsync(string text)
    {
        replyText.Text = "";
        speedText.Text = "loading…";
        var reply = await Task.Run(async () =>
        {
            llm ??= new SmallLlm(cpu, device, await store.EnsureAsync(ModelStore.SmolLm, new Progress<string>()));
            return await llm.AskAsync(text, 256, piece => RunOnUiThread(() => replyText.Append(piece)));
        });
        speedText.Text = $"{reply.Tokens.Count} tokens, first after {reply.FirstToken.TotalMilliseconds:F0} ms, {reply.DecodeTokensPerSecond:F1} tok/s";
        return reply;
    }

    /// <summary>The CI run: models from the folder (pushed by adb), fixed inputs, results in logcat.</summary>
    private async Task SelfTestAsync()
    {
        busy = true;
        try
        {
            Log.Info(LogTag, string.Create(CultureInfo.InvariantCulture,
                $"selftest device isa={DeviceReport.Get(device, "isa")} performance_cores={DeviceReport.Get(device, "performance_cores")} threads={DeviceReport.Get(device, "threads")} android={OperatingSystem.IsAndroid()}"));
            Log.Info(LogTag, "selftest kernel-compiler " + KernelCompilerReport.Describe());
            pad.DrawSample();
            var (digit, probability, time) = await ClassifyAsync();
            Log.Info(LogTag, string.Create(CultureInfo.InvariantCulture, $"selftest onnx digit={digit} p={probability:F4} ms={time.TotalMilliseconds:F1}"));
            var reply = await AskAsync(SelfTestQuestion);
            Log.Info(LogTag, string.Create(CultureInfo.InvariantCulture,
                $"selftest llm tokens={reply.Tokens.Count} first_ms={reply.FirstToken.TotalMilliseconds:F0} tok_s={reply.DecodeTokensPerSecond:F1} ids={string.Join(',', reply.Tokens)} text={reply.Text.ReplaceLineEndings(" ")}"));
            Log.Info(LogTag, "selftest done");
        }
        catch (Exception e)
        {
            Log.Error(LogTag, "selftest failed: " + e.ToString().ReplaceLineEndings(" | "));
        }
        finally
        {
            busy = false;
            UpdateModels();
        }
    }
}
