using Sharplight.Cpu;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Families.Tests;

/// <summary>
/// The open engine's single-sequence decoder returns the logits of every row of a prompt chunk when created with <c>maxLogitsRows</c> (#1972; PplBench's
/// prompt path, which needed Sharplight Server's multi-sequence decoder before): each row's logits match the last-row logits of a default decoder fed the
/// sequence up to that row, including rows of a chunk longer than one pass (<see cref="IBatchDecoder.MaxBatchTokens"/>). Rows that end a pass are
/// bit-identical (both passes have the same rows); inside a pass the reference's last pass is shorter, and passes of one or two rows take other kernels
/// (Q8_0 matvec: 2.1 % of the largest logit measured), so those rows get a tolerance. Skips when the model file is absent.
/// </summary>
public class SessionDecoderAllRowsLogitsTests
{
    [Fact]
    public void SessionDecoder_AllRowsLogits_MatchLastRowLogitsOfEachPrefix()
    {
        string path = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "Qwen3-0.6B", "Qwen3-0.6B-Q8_0.gguf");
        Assert.SkipUnless(File.Exists(path), $"{path} not present");
        var provider = new CpuProvider();
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path, Devices = [new DeviceSlot { Device = device }], ContextLength = 64, MaxBatchTokens = 4, DeviceSampling = false,
        }, cancellationToken: TestContext.Current.CancellationToken));
        int[] tokens = [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315];
        const int Rows = 7;   // the last 7 of 10 rows: passes of 4, 4 and 2 rows return 1, 4 and 2 of them

        using var all = model.CreateBatchDecoder(1, 64, maxLogitsRows: Rows);
        Assert.Equal(Rows, all.MaxLogitsRows);
        int vocab = all.VocabSize;
        var logits = all.Step([new SequenceInput(0, tokens, LogitsRows: Rows)])[0].ToArray();
        Assert.Equal(Rows * vocab, logits.Length);
        Assert.Equal(tokens.Length, all.Length(0));
        Assert.Throws<NotSupportedException>(() => all.Step([new SequenceInput(0, tokens.AsMemory(0, Rows + 1), LogitsRows: Rows + 1)]));

        using var last = model.CreateBatchDecoder(1, 64);
        Assert.Equal(1, last.MaxLogitsRows);
        Assert.Throws<NotSupportedException>(() => last.Step([new SequenceInput(0, tokens.AsMemory(0, 2), LogitsRows: 2)]));
        for (int r = 0; r < Rows; r++)
        {
            int length = tokens.Length - Rows + r + 1;
            last.Reset(0);
            var expected = last.Step([new SequenceInput(0, tokens.AsMemory(0, length))])[0].ToArray();
            var actual = logits.AsSpan(r * vocab, vocab).ToArray();
            double scale = expected.Max(v => Math.Abs(v));
            double diff = expected.Zip(actual, (e, a) => Math.Abs(e - a)).Max();
            bool endsPass = length % 4 == 0 || length == tokens.Length;
            Assert.True(endsPass ? diff == 0 : diff <= 0.05 * scale, $"row {length - 1}: max |d| {diff} of max |logit| {scale}");
        }

        // The decoder goes on after the all-rows step: one more row, its logits only.
        var next = all.Step([new SequenceInput(0, new[] { 13 })])[0].ToArray();
        Assert.Equal(vocab, next.Length);
    }
}
