using System.Diagnostics;
using Sharplight.Speech;
using Xunit;

namespace Sharplight.Core.Tests.Speech;

/// <summary>The per-stage transcription timing of <c>SHARPLIGHT_SPEECH_TIMING=1</c> (#1260).</summary>
public sealed class SpeechStageTimingTests
{
    /// <summary>Stages with runs get one line each (wall, runs, per run); the report clears them.</summary>
    [Fact]
    public void Report_lists_the_stages_with_runs_and_clears_them()
    {
        var timing = new SpeechStageTiming();
        long started = Stopwatch.GetTimestamp();
        timing.Add(SpeechStageTiming.Stage.Features, started, null);
        timing.Add(SpeechStageTiming.Stage.Step, started, null);
        timing.Add(SpeechStageTiming.Stage.Step, started, null);

        string report = timing.TakeReport(Stopwatch.GetTimestamp() - started);
        Assert.StartsWith("[speech-timing] request ", report, StringComparison.Ordinal);
        Assert.Contains("  Features ", report, StringComparison.Ordinal);
        Assert.Matches(@"  Step +[\d.]+ ms +2 runs", report);
        Assert.DoesNotContain("Encoder", report, StringComparison.Ordinal);
        Assert.Contains("  other ", report, StringComparison.Ordinal);

        string again = timing.TakeReport(0);
        Assert.DoesNotContain("Step", again, StringComparison.Ordinal);
    }

    /// <summary>Layer indices and generated node numbers are masked, so one operation of every layer is one launch kind.</summary>
    [Theory]
    [InlineData("matmul encoder.layers.17.ffn_out [5120→1280] q8_0r ", "matmul encoder.layers.*.ffn_out [5120→1280] q8_0r ")]
    [InlineData("matmul matmul_37 [1280→5120] q8_0r T=1,E=0,R=1", "matmul matmul_* [1280→5120] q8_0r T=1,E=0,R=1")]
    [InlineData("attention decoder.layers.3.cross_attn combine T=1,E=0,R=1", "attention decoder.layers.*.cross_attn combine T=1,E=0,R=1")]
    [InlineData("matmul conv1 [3840→1280] f32", "matmul conv1 [3840→1280] f32")]
    public void Launch_kinds_mask_layer_and_node_numbers(string key, string kind)
        => Assert.Equal(kind, SpeechStageTiming.LaunchKind(key));
}
