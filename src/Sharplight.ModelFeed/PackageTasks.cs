namespace Sharplight.ModelFeed;

/// <summary>Task names of <see cref="PackageModel.Tasks"/>: what a host may offer a model for.</summary>
public static class PackageTasks
{
    /// <summary>Chat completions.</summary>
    public const string Chat = "chat";

    /// <summary>Plain text completions.</summary>
    public const string Completion = "completion";

    /// <summary>Text embeddings.</summary>
    public const string Embedding = "embedding";

    /// <summary>Reranking (cross-encoder scores).</summary>
    public const string Rerank = "rerank";

    /// <summary>Speech to text.</summary>
    public const string Transcription = "transcription";

    /// <summary>Text to speech.</summary>
    public const string Speech = "speech";

    /// <summary>Voice activity detection.</summary>
    public const string VoiceActivity = "voice-activity";

    /// <summary>Image generation.</summary>
    public const string ImageGeneration = "image-generation";

    /// <summary>Video generation.</summary>
    public const string VideoGeneration = "video-generation";

    /// <summary>Image embeddings.</summary>
    public const string ImageEmbedding = "image-embedding";

    /// <summary>Image classification.</summary>
    public const string ImageClassification = "image-classification";

    /// <summary>Object detection.</summary>
    public const string ObjectDetection = "object-detection";

    /// <summary>Image segmentation.</summary>
    public const string ImageSegmentation = "image-segmentation";

    /// <summary>Depth estimation.</summary>
    public const string DepthEstimation = "depth-estimation";

    /// <summary>Text recognition in images.</summary>
    public const string Ocr = "ocr";

    /// <summary>Image upscaling.</summary>
    public const string ImageUpscaling = "image-upscaling";

    /// <summary>Audio encoding and decoding.</summary>
    public const string AudioCodec = "audio-codec";

    /// <summary>Video (and still image) restoration and super-resolution.</summary>
    public const string VideoEnhancement = "video-enhancement";

    /// <summary>Probabilistic time-series forecasting (<c>/v1/timeseries/forecast</c>).</summary>
    public const string TimeSeries = "time-series";

    /// <summary>Sequence classification of texts and text pairs (<c>/v1/classify</c>).</summary>
    public const string TextClassification = "text-classification";

    /// <summary>Zero-shot text classification through natural language inference (<c>/v1/classify/zero-shot</c>).</summary>
    public const string ZeroShotClassification = "zero-shot-classification";

    /// <summary>Token classification and named entity recognition (<c>/v1/classify/tokens</c>).</summary>
    public const string TokenClassification = "token-classification";

    /// <summary>Image to 3D: a coloured mesh or point cloud from an image (<c>Sharplight.ThreeD.IMeshGenerator</c>).</summary>
    public const string ThreeDGeneration = "3d-generation";

    /// <summary>Protein / nucleotide sequences in, embeddings, masked-residue predictions and variant scores out (ESM-2).</summary>
    public const string BioSequence = "bio-sequence";

    /// <summary>A protein sequence in, its predicted 3D structure (atom coordinates, pLDDT, pTM, PDB) out (ESMFold).</summary>
    public const string ProteinStructure = "protein-structure";
}
