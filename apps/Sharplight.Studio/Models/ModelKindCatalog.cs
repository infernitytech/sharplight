using Sharplight.Hub;
using Sharplight.Models;

namespace Sharplight.Studio.Models;

/// <summary>
/// The model kinds Studio knows, with their presentation. A kind is the open-ended string of a model description, so a kind that is
/// not listed gets a generic entry (<see cref="For(string?)"/>). Which kinds are <see cref="ModelKindInfo.Runnable"/> is the one place
/// that changes when the engine learns a new kind.
/// </summary>
internal static class ModelKindCatalog
{
    /// <summary>The kind of embedding models (a package describes them as text generation; its graphs tell them apart).</summary>
    public const string Embeddings = "embeddings";

    /// <summary>The kind of rerankers (cross-encoders and yes/no decoders that score a document against a query); served on <c>/v1/rerank</c>, used by Search.</summary>
    public const string Reranker = "reranker";

    /// <summary>The kind of LoRA adapter files: not models of their own, they attach to image models in the load panel.</summary>
    public const string Lora = "lora";

    /// <summary>The kind of ControlNet files and folders: not models of their own, they attach to image models in the load panel (role <c>controlnet</c>).</summary>
    public const string ControlNet = "controlnet";

    /// <summary>The kind of models that fit no other.</summary>
    public const string Other = "other";

    /// <summary>Every kind Studio knows, in the order the filters list them.</summary>
    public static IReadOnlyList<ModelKindInfo> All { get; } =
    [
        new(ModelKinds.TextGeneration, "Text generation", "IconChat", [ModelTask.TextGeneration, ModelTask.VisionLanguage], Runnable: true),
        new(ModelKinds.SpeechRecognition, "Speech to text", "IconMic", [ModelTask.SpeechToText], Runnable: true),
        new(ModelKinds.SpeechSynthesis, "Text to speech", "IconSpeaker", [ModelTask.TextToSpeech], Runnable: true),
        // Spoken conversation (Moshi): the Converse page.
        new(ModelKinds.SpeechToSpeech, "Speech to speech", "IconMic", [ModelTask.SpeechToSpeech], Runnable: true),
        new(ModelKinds.ImageGeneration, "Image generation", "IconImage", [ModelTask.ImageGeneration], Runnable: true),
        new(Lora, "LoRA", "IconImage", [], Runnable: false),
        new(ControlNet, "ControlNet", "IconImage", [], Runnable: false),
        new(ModelKinds.VideoGeneration, "Video generation", "IconVideo", [ModelTask.VideoGeneration], Runnable: true),
        new(ModelKinds.VideoEnhancement, "Video enhancement", "IconUpscale", [], Runnable: true),
        new(ModelKinds.ImageClassification, "Image classification", "IconTag", [ModelTask.ImageClassification], Runnable: true),
        new(ModelKinds.ImageEmbedding, "Image embedding", "IconEmbed", [], Runnable: true),
        new(ModelKinds.ObjectDetection, "Object detection", "IconScan", [ModelTask.ObjectDetection], Runnable: true),
        new(ModelKinds.ImageSegmentation, "Segmentation", "IconSegment", [ModelTask.Segmentation], Runnable: true),
        new(ModelKinds.SemanticSegmentation, "Semantic segmentation", "IconSegment", [], Runnable: true),
        new(ModelKinds.DepthEstimation, "Depth estimation", "IconLayers", [ModelTask.DepthEstimation], Runnable: true),
        new(ModelKinds.Ocr, "OCR", "IconDocument", [ModelTask.Ocr], Runnable: true),
        new(ModelKinds.ImageUpscaling, "Upscaling", "IconUpscale", [ModelTask.Upscaling], Runnable: true),
        new("audio", "Audio", "IconWave", [ModelTask.Audio], Runnable: false),
        new(ModelKinds.AudioCodec, "Audio codec", "IconWave", [], Runnable: true),
        new(ModelKinds.VoiceActivity, "Voice activity", "IconWave", [], Runnable: true),
        // Spoken-language identification (VoxLingua107 ECAPA, #2880): the Audio page's "Identify language" mode and the Transcribe page's "Automatic" language.
        new(ModelKinds.SpokenLanguageIdentification, "Language identification", "IconWave", [], Runnable: true),
        new(ModelKinds.AudioGeneration, "Audio generation", "IconWave", [], Runnable: true),
        new(ModelKinds.MusicGeneration, "Music generation", "IconWave", [], Runnable: true),
        new(ModelKinds.AudioSeparation, "Audio separation", "IconWave", [], Runnable: true),
        new(ModelKinds.AudioEmbedding, "Audio embedding", "IconEmbed", [], Runnable: true),
        new(Embeddings, "Embeddings", "IconEmbed", [ModelTask.Embeddings], Runnable: true),
        new(ModelKinds.TextEmbedding, "Text embedding", "IconEmbed", [], Runnable: true),
        new(Reranker, "Reranker", "IconEmbed", [], Runnable: true),
        new(ModelKinds.TextReranking, "Text reranking", "IconEmbed", [], Runnable: true),
        // ColBERT (late interaction: token vectors scored by MaxSim; also a reranker) and SPLADE (sparse vocabulary weights): Search indexes them.
        new(ModelKinds.MultiVectorEmbedding, "Multi-vector embedding", "IconEmbed", [], Runnable: true),
        new(ModelKinds.SparseEmbedding, "Sparse embedding", "IconEmbed", [], Runnable: true),
        // Encoder classifiers (*ForSequenceClassification, *ForTokenClassification): the Classify page runs them.
        new(ModelKinds.TextClassification, "Text classification", "IconTag", [], Runnable: true),
        new(ModelKinds.ZeroShotClassification, "Zero-shot classification", "IconTag", [], Runnable: true),
        new(ModelKinds.TokenClassification, "Token classification", "IconTag", [], Runnable: true),
        // GLiNER (zero-shot entity extraction: the user names the entity types): the Classify page runs it.
        new(ModelKinds.EntityExtraction, "Entity extraction", "IconTag", [], Runnable: true),
        new(ModelKinds.TimeSeriesForecasting, "Time series", "IconStats", [ModelTask.TimeSeries], Runnable: true),
        // 3D runs image-to-mesh models (TripoSR, #27).
        new(ModelKinds.ThreeDGeneration, "3D", "IconCube", [ModelTask.ThreeD], Runnable: true),
        // Protein / DNA language models (ESM-2, #28): the Protein / DNA page embeds, predicts masked residues and scores variants.
        new(ModelKinds.BioSequence, "Protein / DNA", "IconBio", [ModelTask.Bio], Runnable: true),
        // Protein structure prediction (ESMFold, #1851): the Protein / DNA page's Structure mode.
        new(ModelKinds.ProteinStructure, "Protein structure", "IconBio", [], Runnable: true),
        // Vision-language-action policies (OpenVLA, #29): the Robotics page predicts actions from camera images and an instruction.
        new(ModelKinds.RobotAction, "Robotics", "IconChip", [ModelTask.Robotics], Runnable: true),
        new(Other, "Other", "IconModels", [ModelTask.Other], Runnable: false),
    ];

    /// <summary>The presentation of a kind; a generic entry (titled by the kind, not runnable) for one that is not listed.</summary>
    /// <param name="kind">The kind of a model description.</param>
    public static ModelKindInfo For(string? kind)
    {
        foreach (var info in All)
        {
            if (string.Equals(info.Id, kind, StringComparison.OrdinalIgnoreCase))
            {
                return info;
            }
        }

        return string.IsNullOrEmpty(kind)
            ? For(Other)
            : new ModelKindInfo(kind, kind.Replace('-', ' '), "IconModels", [], Runnable: false);
    }

    /// <summary>The kind of the models of a Hub task.</summary>
    /// <param name="task">The task.</param>
    public static ModelKindInfo For(ModelTask task) => All.First(info => info.Tasks.Contains(task));
}
