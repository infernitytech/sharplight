using System.Text;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

public static class T
{
    public static int[] Prompt(string s) => [.. Encoding.UTF8.GetBytes(s).Select(b => (int)b), FakeBatchDecoder.Marker];
    /// <summary>The open sequential engine over <paramref name="decoder"/> (one session) with the fake tokenizer.</summary>
    internal static SequentialEngine Sequential(IBatchDecoder decoder, ChatModelOptions? options = null)
        => new([decoder], new FakeTokenizer(), options ?? new ChatModelOptions());

    public static async Task<bool> WaitUntil(Func<bool> cond, int timeoutMs = 5000)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        while (sw.ElapsedMilliseconds < timeoutMs)
        {
            if (cond())
            {
                return true;
            }

            await Task.Delay(2);
        }
        return cond();
    }
}
