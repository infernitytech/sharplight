using Sharplight.Audio;

namespace Sharplight.AudioModels.Tests;

/// <summary>
/// Demucs against the demucs package's apply_model with the same weights: the stems of a 10 s stereo mix, split into overlapping segments. htdemucs is KeighBee/demucs
/// (config.json + model.safetensors) on jfk.wav; htdemucs_ft (a bag of four per-stem models) and htdemucs_6s (six stems) are the package's Hub layout (adefossez/HTDemucs-ft,
/// HTDemucs-6s, <c>DemucsImporter</c>) on the synthetic music mix of <c>tools/audio-reference/reference_demucs.py</c>.
/// </summary>
public class DemucsTests
{
    private const string Model = "htdemucs";

    private static double Sdr(ReadOnlySpan<float> estimate, ReadOnlySpan<float> reference)
    {
        double signal = 0;
        double noise = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            signal += (double)reference[i] * reference[i];
            double d = estimate[i] - reference[i];
            noise += d * d;
        }

        return 10 * Math.Log10(Math.Max(signal, 1e-20) / Math.Max(noise, 1e-20));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Stems_match_the_reference(bool gpu)
    {
        AudioModels.Require(AudioModels.Model(Model), AudioModels.Reference("demucs_in.f32"), AudioModels.Reference("demucs_out.f32"));
        using var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(Model));
        using var separator = AudioModels.Client<IAudioSeparator>(model);
        Assert.Equal(44100, separator.SampleRate);
        Assert.Equal(["drums", "bass", "other", "vocals"], separator.Stems);

        // The reference tensors are channel-major [channels, samples] (mixture) and [stems, channels, samples].
        var planar = AudioModels.Floats("demucs_in.f32");
        int length = planar.Length / 2;
        var interleaved = new float[planar.Length];
        for (int i = 0; i < length; i++)
        {
            interleaved[2 * i] = planar[i];
            interleaved[(2 * i) + 1] = planar[length + i];
        }

        var stems = await separator.SeparateAsync(new AudioBuffer(interleaved, 44100, 2), cancellationToken: TestContext.Current.CancellationToken);
        var expected = AudioModels.Floats("demucs_out.f32");
        Assert.Equal(4, stems.Count);
        for (int s = 0; s < 4; s++)
        {
            Assert.Equal(length, stems[s].Audio.FrameCount);
            for (int c = 0; c < 2; c++)
            {
                var estimate = new float[length];
                for (int i = 0; i < length; i++)
                {
                    estimate[i] = stems[s].Audio.Samples.Span[(2 * i) + c];
                }

                double sdr = Sdr(estimate, expected.AsSpan(((s * 2) + c) * length, length));
                ParityReport.Write($"demucs {AudioModels.Provider(gpu)} {stems[s].Name} channel {c}: SDR {sdr:F1} dB");
                Assert.True(sdr > 35, $"{stems[s].Name} channel {c}: SDR against the reference {sdr:0.0} dB");
            }
        }
    }

    [Theory]
    [InlineData("htdemucs_ft", false)]
    [InlineData("htdemucs_ft", true)]
    [InlineData("htdemucs_6s", false)]
    [InlineData("htdemucs_6s", true)]
    public async Task Hub_layout_stems_match_the_reference(string name, bool gpu)
    {
        string[] stemNames = name == "htdemucs_6s" ? ["drums", "bass", "other", "vocals", "guitar", "piano"] : ["drums", "bass", "other", "vocals"];
        AudioModels.Require(AudioModels.Model(name), AudioModels.Reference("demucs_mix_in.f32"), AudioModels.Reference($"demucs_{name}_out.f32"));
        using var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(name));
        using var separator = AudioModels.Client<IAudioSeparator>(model);
        Assert.Equal(44100, separator.SampleRate);
        Assert.Equal(stemNames, separator.Stems);

        var planar = AudioModels.Floats("demucs_mix_in.f32");
        int length = planar.Length / 2;
        var interleaved = new float[planar.Length];
        double mixture = 0;
        for (int i = 0; i < length; i++)
        {
            interleaved[2 * i] = planar[i];
            interleaved[(2 * i) + 1] = planar[length + i];
        }

        foreach (float v in planar)
        {
            mixture += (double)v * v;
        }

        var stems = await separator.SeparateAsync(new AudioBuffer(interleaved, 44100, 2), cancellationToken: TestContext.Current.CancellationToken);
        var expected = AudioModels.Floats($"demucs_{name}_out.f32");
        Assert.Equal(stemNames.Length, stems.Count);
        for (int s = 0; s < stems.Count; s++)
        {
            Assert.Equal(length, stems[s].Audio.FrameCount);
            for (int c = 0; c < 2; c++)
            {
                var estimate = new float[length];
                for (int i = 0; i < length; i++)
                {
                    estimate[i] = stems[s].Audio.Samples.Span[(2 * i) + c];
                }

                var reference = expected.AsSpan(((s * 2) + c) * length, length);
                double sdr = Sdr(estimate, reference);
                // A stem the model leaves (nearly) silent (htdemucs_6s' "other" here) has no meaningful SDR: its error is measured against the mixture instead.
                double noise = 0;
                double signal = 0;
                for (int i = 0; i < length; i++)
                {
                    double d = estimate[i] - reference[i];
                    noise += d * d;
                    signal += (double)reference[i] * reference[i];
                }

                double toMixture = 10 * Math.Log10(mixture / 2 / Math.Max(noise, 1e-20));
                ParityReport.Write($"demucs {name} {AudioModels.Provider(gpu)} {stems[s].Name} channel {c}: SDR {sdr:F1} dB, error {toMixture:F1} dB below the mixture");
                bool quiet = signal < 1e-4 * mixture / 2;
                Assert.True(quiet ? toMixture > 60 : sdr > 35, $"{stems[s].Name} channel {c}: SDR against the reference {sdr:0.0} dB, error {toMixture:0.0} dB below the mixture");
            }
        }
    }

    [Fact]
    public void Hub_layout_opens_from_the_folder_the_yaml_or_a_model_file()
    {
        AudioModels.Require(AudioModels.Model("htdemucs_ft"), AudioModels.Model("htdemucs_6s"));
        var importer = new Sharplight.Import.HuggingFace.DemucsImporter();
        string ft = AudioModels.Model("htdemucs_ft");
        foreach (string path in new[] { ft, Path.Combine(ft, "htdemucs_ft.yaml"), Path.Combine(ft, "92cfc3b6.safetensors") })
        {
            Assert.True(importer.CanOpen(path), path);
            var source = importer.Open(path);
            Assert.Equal("htdemucs_ft", source.Get<string>(Models.CanonicalKeys.Name));
            Assert.Equal("1,0,0,0;0,1,0,0;0,0,1,0;0,0,0,1", source.Get<string>("demucs.bag.weights"));
            Assert.Contains("models.3.crosstransformer.layers.0.self_attn.q.weight", source.Weights.Keys);
            Assert.All(source.Weights.Values, w => Assert.Equal(Tensors.DataType.F32, w.Type));
            Release(source);
        }

        var sixStems = importer.Open(AudioModels.Model("htdemucs_6s"));
        Assert.Equal("drums,bass,other,vocals,guitar,piano", sixStems.Get<string>("demucs.sources"));
        Assert.Equal(0, sixStems.Get<int>("demucs.bottom_channels"));
        Assert.Equal(1536, sixStems.Get<int>("demucs.transformer.hidden_size"));
        Assert.False(sixStems.Metadata.ContainsKey("demucs.bag.weights"));
        Assert.Contains("crosstransformer.layers.0.self_attn.q.weight", sixStems.Weights.Keys);
        Release(sixStems);

        // Other folders (KeighBee/demucs with config.json) are not this layout.
        Assert.False(importer.CanOpen(AudioModels.Model("htdemucs")));
    }

    private static void Release(Models.ModelSource source)
    {
        foreach (var resource in source.OwnedResources)
        {
            resource.Dispose();
        }
    }

    [Fact]
    public void Spectral_transform_inverts_itself()
    {
        var signal = new float[20000];
        var random = new Random(1);
        for (int i = 0; i < signal.Length; i++)
        {
            signal[i] = (float)random.NextDouble() - 0.5f;
        }

        var transform = new SpectralTransform(4096, 1024);
        int frames = transform.Frames(signal.Length);
        var re = new float[transform.Bins * frames];
        var im = new float[re.Length];
        transform.Forward(signal, re, im);
        var back = transform.Inverse(re, im, frames, signal.Length);
        Assert.True(AudioModels.RelativeRms(back, signal) < 1e-5);
    }
}
