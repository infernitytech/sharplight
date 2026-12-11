using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Spoken-language identification with an ECAPA-TDNN embedding and an x-vector classifier head (canonical arch <c>ecapa_language_id</c>, kind
/// <see cref="ModelKinds.SpokenLanguageIdentification"/>; SpeechBrain's <c>lang-id-voxlingua107-ecapa</c>, #2872). The graph <see cref="SpokenLanguageGraphs.Graph"/> runs
/// <see cref="EcapaTdnnGraph.Encode"/> (with SpeechBrain's batch norms) over the recording's log-mel frames, then the head: LeakyReLU, batch norm, the
/// hidden blocks (linear, LeakyReLU, batch norm) and the output layer, one logit per language. The front end is SpeechBrain's <c>Fbank</c> (a 25 ms
/// Hamming window every 10 ms, zero-padded centered frames, the power spectrum through symmetric triangular mel filters, 10·log10 with an 80 dB range
/// below the recording's peak) followed by its sentence mean normalization (each mel channel minus its mean over the recording).
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>ecapa_language_id.*</c>): <c>sample_rate</c>, <c>fft_size</c>, <c>window_size</c>, <c>hop_length</c>, <c>mel_bins</c>, <c>channels</c>,
/// <c>kernels</c>, <c>dilations</c> (int[] of the encoder's layers), <c>attention_channels</c>, <c>res2net_scale</c>, <c>se_channels</c>, <c>embedding</c>,
/// <c>classifier_blocks</c> (the head's hidden blocks); the language codes in <see cref="CanonicalKeys.ClassifierLabels"/>. Weights: the encoder under
/// <c>encoder.</c> (<see cref="EcapaTdnnGraph"/>'s names with batch norms), the head under <c>classifier.</c>: <c>norm.</c>, <c>blocks.{i}.linear</c>
/// (<c>.weight</c> [out, in], <c>.bias</c>), <c>blocks.{i}.norm.</c>, <c>out</c> (each norm's <c>weight</c>, <c>bias</c>, <c>running_mean</c>, <c>running_var</c>).
/// </remarks>
internal sealed class EcapaLanguageIdentifierAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "ecapa_language_id";

    /// <summary>The weight prefix of the ECAPA-TDNN encoder.</summary>
    public const string EncoderPrefix = "encoder.";

    /// <summary>The weight prefix of the classifier head.</summary>
    public const string ClassifierPrefix = "classifier.";

    private const string MelFiltersAttachment = "feature-extractor/mel-filters";

    // The longest analyzed stretch (30 s at a 10 ms hop) and the shortest input (the widest dilated convolution's reflection needs more than 4 frames).
    private const int MaxSeconds = 30;
    private const int MinFrames = 11;

    private const float LeakySlope = 0.01f;

    /// <inheritdoc/>
    public string Name => "ECAPA-TDNN language identifier";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        int sampleRate = src.Arch<int>("sample_rate");
        int fftSize = src.Arch<int>("fft_size");
        int hop = src.Arch<int>("hop_length");
        var encoder = new EcapaTdnnParameters(src.Arch<int>("mel_bins"), src.Arch<int>("embedding"), src.Arch<int[]>("channels"), src.Arch<int[]>("kernels"),
            src.Arch<int[]>("dilations"), src.Arch<int>("attention_channels"), src.Arch<int>("res2net_scale"), src.Arch<int>("se_channels"));
        string[] labels = src.Get(CanonicalKeys.ClassifierLabels, Array.Empty<string>());
        if (labels.Length == 0)
        {
            throw new NotSupportedException($"{Architecture}: the model names no languages ({CanonicalKeys.ClassifierLabels}).");
        }

        var b = new GraphBuilder(SpokenLanguageGraphs.Graph, BatchNormWeights.With(src.Weight, EcapaTdnnGraph.BatchNormEpsilon));
        var features = b.Input(SpokenLanguageGraphs.FeaturesInput, InputRole.AudioFeatures, DataType.F32, new Shape(Dim.Sym(WellKnown.TokenSymbol), encoder.MelBins));
        var x = EcapaTdnnGraph.Encode(b, features, encoder, EncoderPrefix);
        b.Output(SpokenLanguageGraphs.LogitsOutput, ClassifierHead(b, x, src.Arch<int>("classifier_blocks")));

        int maxFrames = (MaxSeconds * sampleRate / hop) + 1;
        var attachments = new Dictionary<string, IWeightSource>(src.Attachments, StringComparer.Ordinal);
        attachments.TryAdd(MelFiltersAttachment, new MemoryWeightSource(() => MemoryMarshal.AsBytes(
            HtkMelFilterBank.Create(encoder.MelBins, fftSize, sampleRate, symmetric: true).AsSpan()).ToArray()));
        var description = new ModelDescription
        {
            Kind = ModelKinds.SpokenLanguageIdentification,
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.Encoder,
                    Graphs = [SpokenLanguageGraphs.Graph],
                    Config = ComponentConfig.Of((SpokenLanguageGraphs.MaxFramesKey, maxFrames), (SpokenLanguageGraphs.MinFramesKey, MinFrames))
                        .Append(new(SpokenLanguageGraphs.LabelsKey, ComponentConfig.Element(labels))).ToDictionary(),
                    SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = maxFrames },
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = ComponentConfig.Of(("type", LogMelSpectrogram.Type), ("sampleRate", sampleRate), ("fftSize", fftSize), ("hopLength", hop),
                        ("windowSize", src.Arch("window_size", fftSize)), ("melBins", encoder.MelBins), ("window", "hamming"), ("padMode", "constant"),
                        ("logBase", "10"), ("logFloor", 1e-10), ("dynamicRange", 8.0), ("logScale", 10.0), ("normalize", "per-channel-mean")),
                    Attachments = new Dictionary<string, string>(StringComparer.Ordinal) { [ModelComponentAttachments.MelFilters] = MelFiltersAttachment },
                },
            ],
        };
        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = new Dictionary<string, ComputeGraph>(StringComparer.Ordinal) { [SpokenLanguageGraphs.Graph] = b.Build() },
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Attachments = attachments,
            Description = description,
        };
    }

    // SpeechBrain's x-vector Classifier: LeakyReLU and a batch norm on the embedding, the hidden blocks (linear, LeakyReLU, batch norm), the output layer.
    private static Value ClassifierHead(GraphBuilder b, Value embedding, int blocks)
    {
        var x = BatchNormWeights.BatchNorm(b, LeakyRelu(b, embedding), ClassifierPrefix + "norm.");
        for (int i = 0; i < blocks; i++)
        {
            string n = $"{ClassifierPrefix}blocks.{i}.";
            x = BatchNormWeights.BatchNorm(b, LeakyRelu(b, b.LinearModule(x, n + "linear")), n + "norm.");
        }

        return b.LinearModule(x, ClassifierPrefix + "out");
    }

    private static Value LeakyRelu(GraphBuilder b, Value x) => b.Emit1("LeakyRelu", [x], Attributes.From(("alpha", LeakySlope)));
}
