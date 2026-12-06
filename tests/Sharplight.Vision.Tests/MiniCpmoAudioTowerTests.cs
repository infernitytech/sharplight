using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Import.Gguf;
using Sharplight.Import.HuggingFace;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Speech;

namespace Sharplight.Vision.Tests;

/// <summary>
/// MiniCPM-o 4.5's audio input (#171): openbmb's audio GGUF (<c>MiniCPM-o-4_5-gguf/audio/MiniCPM-o-4_5-audio-F16.gguf</c>, Whisper-medium encoder +
/// projector, pool step 5) through <see cref="PooledWhisperAudioEncoder"/> against <c>tools/minicpmo_audio_reference.py</c> (float32 on the GGUF's own
/// weights; itself checked against openbmb's remote code — <c>MiniCPMWhisperEncoder</c>, <c>get_audio_embedding</c> with the 1-s chunk mask,
/// <c>process_audio_batch</c> — by <c>minicpmo_audio_remote_check.py</c>: 1.8e-5 / 4.3e-5 of 7 / 15). Assets in <c>~/models/gguf/MiniCPM-o-4_5/</c>:
/// the GGUF, 16 kHz float wavs and <c>reference/&lt;name&gt;.{audio.f32,mel.f32,json}</c> (docs/model-support.md section 7). The 3-s clip is one window;
/// the 32-s concatenation is two (a full window and 235 frames: odd, so the zero padding the reference batches with reaches the last second's rows).
/// Measured on the CPU (#171): 5.4e-5 of 7 and 1.2e-4 of 15 (the CPU case allows 1e-4 of the peak). The GPU case (1e-2, f16 GEMMs over 24 layers) on
/// CUDA (RTX PRO 4500 Blackwell, #778): 8.8e-3 of 7 and 2.2e-2 of 15 (rms 5.7e-4 / 4.9e-4); Metal (Apple M6, #887): 9.4e-3 of 7 and 1.7e-2 of 15.2
/// (rms 5.6e-4 / 4.5e-4); Vulkan (RTX 4090, #886): 1.1e-2 of 7 and 2.4e-2 of 15.2 (rms 7.4e-4 / 4.6e-4).
/// </summary>
public class MiniCpmoAudioTowerTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/MiniCPM-o-4_5");

    [Fact]
    public void Audio_gguf_maps_onto_the_pooled_whisper_tower()
    {
        string gguf = Path.Combine(Dir, "MiniCPM-o-4_5-audio-F16.gguf");
        Assert.SkipUnless(File.Exists(gguf), "MiniCPM-o 4.5 audio GGUF not available");
        var src = GgufImporter.Open(gguf);
        try
        {
            var p = AudioTowerParameters.From(src)!;
            Assert.Equal(AudioTowerParameters.PooledWhisper, p.Tower);
            Assert.Equal((24, 1024, 16, 80, 5, 50, 3000, 2), (p.Layers, p.Hidden, p.Heads, p.MelBins, p.PoolStep, p.AttentionChunkRows, p.WindowFrames, p.ConvCount));
            Assert.Equal([1024L], src.Weight("audio.conv.0.bias")!.Shape.Dims.Select(d => d.Fixed));
            Assert.Equal([4096L, 1024L], src.Weight("audio.projector.1.weight")!.Shape.Dims.Select(d => d.Fixed));
        }
        finally
        {
            foreach (var owned in src.OwnedResources)
            {
                owned.Dispose();
            }
        }
    }

    [Fact]
    public void Layout_follows_the_processor_and_the_chunk_mask()
    {
        var layout = new PooledWhisperAudioLayout(3000, 5, 50, 80);
        Assert.Equal(30, layout.OutputRows(300));
        Assert.Equal(23, layout.OutputRows(235));
        Assert.Equal([10, 10, 3], layout.PlaceholderGroups(23));
        // One window of 235 frames: 118 real rows; padded to 240 frames (120 rows), the first convolution's rows from 235 on zeroed.
        Assert.Equal(240, layout.PaddedFrames(235, batched: false));
        var spans = layout.Spans(235, 240, batched: false);
        Assert.Equal((0, 50), (spans[0], spans[1]));
        Assert.Equal((0, 100), (spans[2 * 99], spans[(2 * 99) + 1]));
        Assert.Equal((0, 118), (spans[2 * 100], spans[(2 * 100) + 1]));
        Assert.Equal(0f, PooledWhisperAudioLayout.ConvMask(235, 240, batched: false)[235]);
        // The same window in a batch: keys up to the mel frame count (235 > 150 rows), so its last chunk sees rows 100-149.
        Assert.Equal(300, layout.PaddedFrames(235, batched: true));
        spans = layout.Spans(235, 300, batched: true);
        Assert.Equal(150, spans[(2 * 117) + 1]);
        Assert.Equal(1f, PooledWhisperAudioLayout.ConvMask(235, 300, batched: true)[299]);
    }

    [Theory]
    [InlineData("assistant_male_voice-16k", false)]
    [InlineData("concat-32s-16k", false)]
    [InlineData("assistant_male_voice-16k", true)]
    [InlineData("concat-32s-16k", true)]
    public void Audio_tower_matches_the_reference_on_the_gguf_weights(string clip, bool gpu)
    {
        string gguf = Path.Combine(Dir, "MiniCPM-o-4_5-audio-F16.gguf");
        string wav = Path.Combine(Dir, clip + ".wav");
        string refDir = Path.Combine(Dir, "reference");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(wav) && File.Exists(Path.Combine(refDir, clip + ".audio.f32")), $"MiniCPM-o 4.5 audio GGUF, {clip}.wav or its reference not available");
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(refDir, clip + ".json")));
        var r = doc.RootElement;
        var expected = Env.ReadFloats(Path.Combine(refDir, clip + ".audio.f32"));
        var src = GgufImporter.Open(gguf);
        try
        {
            var slot = gpu ? Env.Vulkan() : Env.Cpu();
            Assert.SkipWhen(slot is null, "no GPU under test");
            using var encoder = PooledWhisperAudioEncoder.Create(src, [slot!], TestContext.Current.CancellationToken);
            var samples = WavFile.Read(wav).ConvertTo(encoder.SampleRate, 1).Samples.ToArray();
            Assert.Equal(r.GetProperty("samples").GetInt32(), samples.Length);
            var mel = Env.ReadFloats(Path.Combine(refDir, clip + ".mel.f32"));
            var (melAbs, _, _) = Env.Compare(encoder.FeatureRows(samples), mel);
            Assert.True(melAbs < 1e-4, $"{clip}: log-mel features max |d| {melAbs}");
            var rows = encoder.Encode(samples);
            Assert.Equal(r.GetProperty("rows").GetInt32(), rows.Rows);
            Assert.Equal(r.GetProperty("hidden").GetInt32(), rows.Width);
            Assert.Equal(r.GetProperty("placeholder_groups").EnumerateArray().Select(e => e.GetInt32()), rows.Groups);
            var (maxAbs, _, rms) = Env.Compare(rows.Values, expected);
            float peak = expected.Max(MathF.Abs);
            TestContext.Current.TestOutputHelper?.WriteLine($"{clip} ({(gpu ? "GPU" : "CPU")}): {rows.Rows} rows, max |d| {maxAbs:g3} of {peak:g3}, rms {rms:g3}");
            Assert.True(maxAbs < (gpu ? 1e-2 : 1e-4) * peak, $"{clip}: max |d| {maxAbs} (peak {peak}, rms {rms})");
        }
        finally
        {
            foreach (var owned in src.OwnedResources)
            {
                owned.Dispose();
            }
        }
    }

    private static readonly string Hf26Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/MiniCPM-o-2_6-audio");

    /// <summary>
    /// MiniCPM-o 2.6 (#780): openbmb ships its audio tower only in the safetensors (<c>apm.*</c> + <c>audio_projection_layer.*</c>, bf16, pool step 2), which
    /// <c>MiniCpmVResamplerHfMapping</c> maps onto the same tower. <c>~/models/hf/MiniCPM-o-2_6-audio</c>: config.json, a model.safetensors holding just
    /// those tensors (byte ranges of the release's shard 4, ~650 MB), the 4.5 test wavs and <c>reference/</c> from <c>minicpmo_audio_reference.py</c> on that
    /// folder (itself 8.6e-6 of 10.5 / 7.8e-5 of 30 from openbmb's remote code, <c>minicpmo_audio_remote_check.py</c>). The tower is built from the mapping's
    /// audio part alone, as the full checkpoint is 17 GB. GPU on CUDA (RTX PRO 4500 Blackwell, #778): 7.8e-3 of 10.5 and 5.5e-2 of 30 (rms 4.8e-4 /
    /// 9.5e-4). Metal (Apple M6, #887): 3.5e-3 of 10.5 and 4.1e-2 of 30.1 (rms 4.1e-4 / 9.8e-4). Vulkan (RTX 4090, #886): 2.6e-3 of 10.5 and 4.4e-2 of
    /// 30.1 (rms 3.9e-4 / 9.3e-4).
    /// </summary>
    [Theory]
    [InlineData("assistant_male_voice-16k", false)]
    [InlineData("concat-32s-16k", false)]
    [InlineData("indian-accent-16k", false)]
    [InlineData("assistant_male_voice-16k", true)]
    [InlineData("concat-32s-16k", true)]
    public void Minicpmo26_audio_tower_from_the_safetensors_matches_the_reference(string clip, bool gpu)
    {
        string wav = Path.Combine(Hf26Dir, clip + ".wav");
        string refDir = Path.Combine(Hf26Dir, "reference");
        Assert.SkipUnless(File.Exists(Path.Combine(Hf26Dir, "model.safetensors")) && File.Exists(wav) && File.Exists(Path.Combine(refDir, clip + ".audio.f32")),
            $"MiniCPM-o 2.6 audio tensors, {clip}.wav or its reference not available");
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(refDir, clip + ".json")));
        var r = doc.RootElement;
        var expected = Env.ReadFloats(Path.Combine(refDir, clip + ".audio.f32"));
        var src = OpenHfAudioTower(Hf26Dir);
        try
        {
            var p = AudioTowerParameters.From(src)!;
            Assert.Equal((24, 1024, 16, 80, 2, 50, 3000, 2), (p.Layers, p.Hidden, p.Heads, p.MelBins, p.PoolStep, p.AttentionChunkRows, p.WindowFrames, p.ConvCount));
            var slot = gpu ? Env.Vulkan() : Env.Cpu();
            Assert.SkipWhen(slot is null, "no GPU under test");
            using var encoder = PooledWhisperAudioEncoder.Create(src, [slot!], TestContext.Current.CancellationToken);
            var samples = WavFile.Read(wav).ConvertTo(encoder.SampleRate, 1).Samples.ToArray();
            Assert.Equal(r.GetProperty("samples").GetInt32(), samples.Length);
            var mel = Env.ReadFloats(Path.Combine(refDir, clip + ".mel.f32"));
            var (melAbs, _, _) = Env.Compare(encoder.FeatureRows(samples), mel);
            Assert.True(melAbs < 1e-4, $"{clip}: log-mel features max |d| {melAbs}");
            var rows = encoder.Encode(samples);
            Assert.Equal(r.GetProperty("rows").GetInt32(), rows.Rows);
            Assert.Equal(r.GetProperty("hidden").GetInt32(), rows.Width);
            Assert.Equal(r.GetProperty("placeholder_groups").EnumerateArray().Select(e => e.GetInt32()), rows.Groups);
            var (maxAbs, _, rms) = Env.Compare(rows.Values, expected);
            float peak = expected.Max(MathF.Abs);
            TestContext.Current.TestOutputHelper?.WriteLine($"{clip} ({(gpu ? "GPU" : "CPU")}): {rows.Rows} rows, max |d| {maxAbs:g3} of {peak:g3}, rms {rms:g3}");
            Assert.True(maxAbs < (gpu ? 1e-2 : 1e-4) * peak, $"{clip}: max |d| {maxAbs} (peak {peak}, rms {rms})");
        }
        finally
        {
            foreach (var owned in src.OwnedResources)
            {
                owned.Dispose();
            }
        }
    }

    /// <summary>The audio part of a MiniCPM-o checkpoint folder as a model source (the keys, weights and filter bank the full import adds).</summary>
    private static ModelSource OpenHfAudioTower(string dir)
    {
        using var config = HfConfig.Load(dir);
        Assert.True(MiniCpmVResamplerHfMapping.HasAudio(config));
        var checkpoint = SafetensorsCheckpoint.Open(dir);
        var md = new Dictionary<string, object>(MiniCpmVResamplerHfMapping.AudioHyperParameters(config, "decoder"), StringComparer.Ordinal)
        {
            [CanonicalKeys.Architecture] = "decoder",
        };
        return new ModelSource
        {
            Format = "hf",
            Architecture = "decoder",
            Metadata = md,
            Weights = MiniCpmVResamplerHfMapping.MapAudioWeights(checkpoint.Tensors),
            Attachments = MiniCpmVResamplerHfMapping.AudioAttachments(config),
            OwnedResources = [checkpoint],
            Path = dir,
        };
    }
}
