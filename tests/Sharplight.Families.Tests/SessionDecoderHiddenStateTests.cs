using Sharplight.Cpu;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Families.Tests;

/// <summary>
/// The open engine's one-slot session decoder (<see cref="SessionBatchDecoder"/>) exposes the final hidden states as the multi-sequence decoder does
/// (#1974): a spoken answer in the model's own voice (MiniCPM-o, Qwen2.5-Omni) reads them through the request's hidden-state sink. The prompt chunk's and
/// each decode row's hidden states match a second session decoder fed the whole sequence as one chunk (the comparison with the multi-sequence decoder
/// lives in Sharplight Server's engine model tests since #1947). Skips when the model file is absent.
/// </summary>
public class SessionDecoderHiddenStateTests
{
    [Fact]
    public void SessionDecoder_HiddenStates_MatchOneChunkOverTheWholeSequence()
    {
        string path = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "Qwen3-0.6B", "Qwen3-0.6B-Q8_0.gguf");
        Assert.SkipUnless(File.Exists(path), $"{path} not present");
        var provider = new CpuProvider();
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path, Devices = [new DeviceSlot { Device = device }], ContextLength = 64, MaxBatchTokens = 16, DeviceSampling = false,
        }, cancellationToken: TestContext.Current.CancellationToken));
        int[] tokens = [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722];
        const int Prompt = 6;

        using var session = model.CreateBatchDecoder(1, 64);
        Assert.IsType<SessionBatchDecoder>(session);
        Assert.True(session.HiddenSize > 0);
        Assert.False(session.CaptureHiddenStates);
        int width = session.HiddenSize;
        session.CaptureHiddenStates = true;
        float[] whole;
        using (var reference = model.CreateBatchDecoder(1, 64))
        {
            reference.CaptureHiddenStates = true;
            reference.Step([new SequenceInput(0, tokens)]);
            whole = reference.HiddenStates(0, tokens.Length).ToArray();
        }

        // The prompt as one chunk (every row), then one row per step.
        for (int start = 0, n = Prompt; start < tokens.Length; start += n, n = 1)
        {
            var input = new SequenceInput(0, tokens.AsMemory(start, n));
            session.Step([input]);
            var expected = whole.AsSpan(start * width, n * width).ToArray();
            var actual = session.HiddenStates(0, n).ToArray();
            Assert.Equal(n * width, actual.Length);
            double scale = expected.Max(v => Math.Abs(v));
            double diff = expected.Zip(actual, (e, a) => Math.Abs(e - a)).Max();
            Assert.True(diff <= 0.02 * scale, $"rows {start}..{start + n}: max |d| {diff} of max |h| {scale}");
        }

        Assert.Throws<InvalidOperationException>(() => session.HiddenStates(0, 2));   // the last step fed one row
        session.CaptureHiddenStates = false;
        Assert.Throws<InvalidOperationException>(() => session.HiddenStates(0, 1));
    }
}
