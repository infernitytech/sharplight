using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Bio;
using Sharplight.Classification;
using Sharplight.Embeddings;
using Sharplight.Hosting.Loaders;
using Sharplight.Models;
using Sharplight.Scoring;
using Sharplight.Speech;
using Sharplight.Tasks;
using Sharplight.ThreeD;
using Sharplight.TimeSeries;
using Sharplight.VideoEnhancement;
using Sharplight.VideoGeneration;
using Sharplight.Vision;
using Sharplight.ImageGeneration;

namespace Sharplight.Native;

/// <summary><c>sharplight_task_info</c> (#1494).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTaskInfo
{
    public uint StructSize;
    public uint Flags;
    public byte* Task;
    public byte* ModelName;
    public byte* Architecture;
    public int Dimensions;
    public int SampleRate;
    public int Channels;
    public int MaxSequenceLength;
    public nuint VoiceCount;
    public byte** Voices;
    public nuint LanguageCount;
    public byte** Languages;
    public nuint LabelCount;
    public byte** Labels;
    public nuint PromptCount;
    public byte** PromptNames;
    public byte** Prompts;
    public nuint GuidanceScaleCount;
    public float* GuidanceScales;

    /// <summary>Flag <c>SHARPLIGHT_TASK_INFO_DETECTS_LANGUAGE</c>.</summary>
    public const uint DetectsLanguage = 1;

    /// <summary>Flag <c>SHARPLIGHT_TASK_INFO_REQUIRES_LANGUAGE</c>.</summary>
    public const uint RequiresLanguage = 2;

    /// <summary>Flag <c>SHARPLIGHT_TASK_INFO_TRANSLATES</c>.</summary>
    public const uint Translates = 4;

    /// <summary>Flag <c>SHARPLIGHT_TASK_INFO_SCORES_IMAGES</c> (#1497).</summary>
    public const uint ScoresImages = 8;

    /// <summary>
    /// The client of the model's task <paramref name="task"/> (<see cref="TaskKindClients.ClientTypes"/>), or <see langword="null"/> when the model
    /// has none. A switch over the kinds rather than reflection (the library is compiled ahead of time).
    /// </summary>
    public static ITaskClient? Client(ITaskClientModel model, string task) => task switch
    {
        ModelKinds.SpeechRecognition => model.FindClient<ISpeechRecognizer>(),
        ModelKinds.SpeechSynthesis => model.FindClient<ISpeechSynthesizer>(),
        ModelKinds.ImageGeneration => model.FindClient<IImageGenerator>(),
        ModelKinds.VideoGeneration => model.FindClient<IVideoGenerator>(),
        ModelKinds.VideoEnhancement => model.FindClient<IVideoEnhancer>(),
        ModelKinds.ImageClassification => model.FindClient<IImageClassifier>(),
        ModelKinds.ImageEmbedding => model.FindClient<IImageEmbedder>(),
        ModelKinds.ObjectDetection => model.FindClient<IObjectDetector>(),
        ModelKinds.DepthEstimation => model.FindClient<IDepthEstimator>(),
        ModelKinds.ImageSegmentation => model.FindClient<IPromptableSegmenter>(),
        ModelKinds.SemanticSegmentation => model.FindClient<ISemanticSegmenter>(),
        ModelKinds.Ocr => model.FindClient<ITextRecognizer>(),
        ModelKinds.ImageUpscaling => model.FindClient<IImageUpscaler>(),
        ModelKinds.AudioCodec => model.FindClient<IAudioCodec>(),
        ModelKinds.VoiceActivity => model.FindClient<IVoiceActivityDetector>(),
        ModelKinds.SpokenLanguageIdentification => model.FindClient<ISpokenLanguageIdentifier>(),
        ModelKinds.AudioEmbedding => model.FindClient<IAudioEmbedder>(),
        ModelKinds.MusicGeneration => model.FindClient<IMusicGenerator>(),
        ModelKinds.AudioGeneration => model.FindClient<IAudioGenerator>(),
        ModelKinds.AudioSeparation => model.FindClient<IAudioSeparator>(),
        ModelKinds.SpeechToSpeech => model.FindClient<ISpeechConversation>(),
        ModelKinds.TextEmbedding => model.FindClient<ITextEmbedder>(),
        ModelKinds.TextReranking => model.FindClient<ITextReranker>(),
        ModelKinds.MultiVectorEmbedding => model.FindClient<IMultiVectorEmbedder>(),
        ModelKinds.SparseEmbedding => model.FindClient<ISparseEmbedder>(),
        ModelKinds.TextClassification => model.FindClient<ITextClassifier>(),
        ModelKinds.ZeroShotClassification => model.FindClient<IZeroShotTextClassifier>(),
        ModelKinds.TokenClassification => model.FindClient<ITokenClassifier>(),
        ModelKinds.EntityExtraction => model.FindClient<IEntityExtractor>(),
        ModelKinds.SpanScoring => model.FindClient<ISpanScorer>(),
        ModelKinds.TimeSeriesForecasting => model.FindClient<ITimeSeriesForecaster>(),
        ModelKinds.ThreeDGeneration => model.FindClient<IMeshGenerator>(),
        ModelKinds.BioSequence => model.FindClient<IBioSequenceModel>(),
        ModelKinds.ProteinStructure => model.FindClient<IProteinStructurePredictor>(),
        _ => null,
    };

    /// <summary>A <c>sharplight_task_info</c> of a model created for <paramref name="task"/> ("chat" with no client) with <paramref name="client"/>.</summary>
    public static NativeTaskInfo* Create(string task, ITaskClient? client)
    {
        IReadOnlyList<string> voices = [], languages = [], labels = [];
        IReadOnlyList<float> guidance = [];
        IReadOnlyDictionary<string, string> prompts = new Dictionary<string, string>();
        int dimensions = 0, sampleRate = 0, channels = 0, maxSequenceLength = 0;
        uint flags = 0;
        switch (client)
        {
            case ISpeechSynthesizer synthesizer:
                voices = synthesizer.Voices;
                languages = synthesizer.SupportedLanguages;
                guidance = synthesizer.GuidanceScales;
                sampleRate = synthesizer.SampleRate;
                channels = 1;
                break;
            case ISpeechRecognizer recognizer:
                languages = recognizer.SupportedLanguages;
                sampleRate = recognizer.SampleRate;
                channels = 1;
                flags = (recognizer.CanDetectLanguage ? DetectsLanguage : 0) | (recognizer.RequiresLanguage ? RequiresLanguage : 0)
                    | (recognizer.CanTranslate ? Translates : 0);
                break;
            case ISpanScorer scorer:
                maxSequenceLength = scorer.MaxPromptTokens;
                flags = scorer.SupportsImages ? ScoresImages : 0;
                break;
            case ISpeechConversation conversation:
                sampleRate = conversation.SampleRate;
                channels = 1;
                break;
            case ITextEmbedder embedder:
                dimensions = embedder.Dimensions;
                maxSequenceLength = embedder.MaxSequenceLength;
                prompts = embedder.Prompts;
                break;
            case IMultiVectorEmbedder embedder:
                dimensions = embedder.Dimensions;
                maxSequenceLength = embedder.DocumentLength;
                break;
            case ISparseEmbedder embedder:
                dimensions = embedder.VocabularySize;
                maxSequenceLength = embedder.MaxSequenceLength;
                break;
            case ITextReranker reranker:
                maxSequenceLength = reranker.MaxSequenceLength;
                break;
            case ITextClassifier classifier:
                labels = classifier.Labels;
                maxSequenceLength = classifier.MaxSequenceLength;
                break;
            case IZeroShotTextClassifier classifier:
                maxSequenceLength = classifier.MaxSequenceLength;
                break;
            case ITokenClassifier classifier:
                labels = classifier.Labels;
                maxSequenceLength = classifier.MaxSequenceLength;
                break;
            case IEntityExtractor extractor:
                maxSequenceLength = extractor.MaxSequenceLength;
                break;
            case IImageClassifier classifier:
                labels = classifier.Labels;
                break;
            case IObjectDetector detector:
                labels = detector.Labels;
                break;
            case ISemanticSegmenter segmenter:
                labels = segmenter.ClassNames;
                break;
            case IImageEmbedder embedder:
                dimensions = embedder.Dimensions;
                break;
            case IAudioEmbedder embedder:
                dimensions = embedder.Dimensions;
                sampleRate = embedder.SampleRate;
                channels = 1;
                break;
            case IAudioSeparator separator:
                labels = separator.Stems;
                sampleRate = separator.SampleRate;
                channels = separator.Channels;
                break;
            case IAudioCodec codec:
                sampleRate = codec.SampleRate;
                channels = codec.Channels;
                if (codec is IVoicedAudioCodec voiced)
                {
                    voices = voiced.Voices;
                }

                break;
            case IVoiceActivityDetector detector:
                sampleRate = detector.SampleRate;
                channels = 1;
                break;
            case ISpokenLanguageIdentifier identifier:
                languages = identifier.Languages;
                sampleRate = identifier.SampleRate;
                channels = 1;
                break;
            case IMusicGenerator generator:
                sampleRate = generator.SampleRate;
                break;
            case IAudioGenerator generator:
                sampleRate = generator.SampleRate;
                channels = generator.Channels;
                break;
        }

        var names = prompts.Keys.Order(StringComparer.Ordinal).ToArray();
        var texts = names.Select(name => prompts[name]).ToArray();
        var block = new NativeBlock();
        int header = block.Reserve<NativeTaskInfo>(1);
        int guidanceAt = block.Reserve<float>(guidance.Count);
        var voicesAt = Reserve(block, voices);
        var languagesAt = Reserve(block, languages);
        var labelsAt = Reserve(block, labels);
        var namesAt = Reserve(block, names);
        var textsAt = Reserve(block, texts);
        int taskAt = block.Reserve(task);
        int modelNameAt = block.Reserve(client?.Metadata.ModelName ?? "");
        int architectureAt = block.Reserve(client?.Metadata.Architecture ?? "");
        block.Allocate();
        for (int i = 0; i < guidance.Count; i++)
        {
            block.At<float>(guidanceAt)[i] = guidance[i];
        }

        var info = block.At<NativeTaskInfo>(header);
        *info = new NativeTaskInfo
        {
            StructSize = (uint)sizeof(NativeTaskInfo),
            Flags = flags,
            Task = block.Put(taskAt, task),
            ModelName = block.Put(modelNameAt, client?.Metadata.ModelName ?? ""),
            Architecture = block.Put(architectureAt, client?.Metadata.Architecture ?? ""),
            Dimensions = dimensions,
            SampleRate = sampleRate,
            Channels = channels,
            MaxSequenceLength = maxSequenceLength,
            VoiceCount = (nuint)voices.Count,
            Voices = Put(block, voicesAt, voices),
            LanguageCount = (nuint)languages.Count,
            Languages = Put(block, languagesAt, languages),
            LabelCount = (nuint)labels.Count,
            Labels = Put(block, labelsAt, labels),
            PromptCount = (nuint)names.Length,
            PromptNames = Put(block, namesAt, names),
            Prompts = Put(block, textsAt, texts),
            GuidanceScaleCount = (nuint)guidance.Count,
            GuidanceScales = block.At<float>(guidanceAt),
        };
        return info;
    }

    /// <summary>Reserves an array of string pointers and the strings; returns the array's offset and each string's.</summary>
    private static (int Array, int[] Strings) Reserve(NativeBlock block, IReadOnlyList<string> values)
    {
        int array = block.Reserve<nint>(values.Count);
        var strings = new int[values.Count];
        for (int i = 0; i < values.Count; i++)
        {
            strings[i] = block.Reserve(values[i] ?? "");
        }

        return (array, strings);
    }

    /// <summary>Writes the strings reserved by <see cref="Reserve"/> and their pointer array; null for none.</summary>
    private static byte** Put(NativeBlock block, (int Array, int[] Strings) at, IReadOnlyList<string> values)
    {
        var array = (byte**)block.At<nint>(at.Array);
        for (int i = 0; i < values.Count; i++)
        {
            array[i] = block.Put(at.Strings[i], values[i] ?? "");
        }

        return array;
    }
}
