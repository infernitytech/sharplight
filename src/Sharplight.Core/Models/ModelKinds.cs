namespace Sharplight.Models;

/// <summary>
/// Well-known model kinds (<see cref="ModelDescription.Kind"/>). The set is open-ended: a kind is any lowercase, hyphenated string,
/// so new model classes (object detection, depth, audio codecs, time series, ...) use their own kind without changing the package
/// format, this list or any other Core type. The kinds listed here are the ones the Core task layer has client abstractions for.
/// </summary>
public static class ModelKinds
{
    /// <summary>Autoregressive or masked-diffusion text generation (<c>Sharplight.Llm.ITextGenerator</c>, <c>LlmModel</c>).</summary>
    public const string TextGeneration = "text-generation";

    /// <summary>Texts in, embedding vectors out (<c>Sharplight.Embeddings.ITextEmbedder</c>).</summary>
    public const string TextEmbedding = "text-embedding";

    /// <summary>A query and documents in, relevance scores out (<c>Sharplight.Embeddings.ITextReranker</c>).</summary>
    public const string TextReranking = "text-reranking";

    /// <summary>
    /// Texts in, one vector per token out, scored by late interaction (MaxSim): ColBERT-style retrieval (<c>Sharplight.Embeddings.IMultiVectorEmbedder</c>).
    /// </summary>
    public const string MultiVectorEmbedding = "multi-vector-embedding";

    /// <summary>Texts in, sparse weights over the vocabulary out: SPLADE-style learned sparse retrieval (<c>Sharplight.Embeddings.ISparseEmbedder</c>).</summary>
    public const string SparseEmbedding = "sparse-embedding";

    /// <summary>Texts or text pairs in, label scores out (<c>Sharplight.Classification.ITextClassifier</c>: sentiment, NLI, topic classifiers).</summary>
    public const string TextClassification = "text-classification";

    /// <summary>
    /// Texts and candidate labels in, label scores out, through natural language inference (<c>Sharplight.Classification.IZeroShotTextClassifier</c>:
    /// MNLI-trained sequence classifiers).
    /// </summary>
    public const string ZeroShotClassification = "zero-shot-classification";

    /// <summary>Texts in, labelled tokens or entities with character offsets out (<c>Sharplight.Classification.ITokenClassifier</c>: NER, POS tagging).</summary>
    public const string TokenClassification = "token-classification";

    /// <summary>
    /// Texts and entity types (free-form labels) in, entities with character offsets out (<c>Sharplight.Classification.IEntityExtractor</c>:
    /// zero-shot NER, GLiNER).
    /// </summary>
    public const string EntityExtraction = "entity-extraction";

    /// <summary>Audio in, text with timestamps out (<c>Sharplight.Speech.ISpeechRecognizer</c>).</summary>
    public const string SpeechRecognition = "speech-recognition";

    /// <summary>Text in, audio out (<c>Sharplight.Speech.ISpeechSynthesizer</c>).</summary>
    public const string SpeechSynthesis = "speech-synthesis";

    /// <summary>
    /// Audio in, spoken reply out (<c>Sharplight.Speech.ISpeechConversation</c>: full-duplex conversation models such as Moshi, which listen and speak on one timeline).
    /// </summary>
    public const string SpeechToSpeech = "speech-to-speech";

    /// <summary>Text and optionally an image in, images out (<c>Sharplight.ImageGeneration.IImageGenerator</c>).</summary>
    public const string ImageGeneration = "image-generation";

    /// <summary>Text and optionally a start image in, video frames out (<c>Sharplight.VideoGeneration.IVideoGenerator</c>).</summary>
    public const string VideoGeneration = "video-generation";

    /// <summary>Image in, class scores out (<c>Sharplight.Vision.IImageClassifier</c>).</summary>
    public const string ImageClassification = "image-classification";

    /// <summary>Image (and optionally text) in, embedding vectors out; zero-shot classification with a text tower (<c>Sharplight.Vision.IImageEmbedder</c>).</summary>
    public const string ImageEmbedding = "image-embedding";

    /// <summary>Image in, labelled boxes out.</summary>
    public const string ObjectDetection = "object-detection";

    /// <summary>Image (and optionally prompts) in, masks out: semantic, instance or promptable segmentation.</summary>
    public const string ImageSegmentation = "image-segmentation";

    /// <summary>Image in, a class label per pixel out (<c>Sharplight.Vision.ISemanticSegmenter</c>: SegFormer, background removal).</summary>
    public const string SemanticSegmentation = "image-segmentation-semantic";

    /// <summary>Image in, per-pixel depth out.</summary>
    public const string DepthEstimation = "depth-estimation";

    /// <summary>Image in, recognized text out.</summary>
    public const string Ocr = "ocr";

    /// <summary>Image in, larger image out.</summary>
    public const string ImageUpscaling = "image-upscaling";

    /// <summary>
    /// Video frames (or one image) in, restored and usually enlarged frames out: super-resolution and restoration of whole clips
    /// (<c>Sharplight.VideoEnhancement.IVideoEnhancer</c>).
    /// </summary>
    public const string VideoEnhancement = "video-enhancement";

    /// <summary>Audio in, discrete codes out and codes back to audio (<c>Sharplight.Audio.IAudioCodec</c>).</summary>
    public const string AudioCodec = "audio-codec";

    /// <summary>Audio in, speech segments out (<c>Sharplight.Audio.IVoiceActivityDetector</c>).</summary>
    public const string VoiceActivity = "voice-activity";

    /// <summary>Speech in, the spoken language out, ranked with probabilities (<c>Sharplight.Speech.ISpokenLanguageIdentifier</c>: SpeechBrain's ECAPA VoxLingua107).</summary>
    public const string SpokenLanguageIdentification = "spoken-language-identification";

    /// <summary>A mixture in, its sources (stems) out (<c>Sharplight.Audio.IAudioSeparator</c>).</summary>
    public const string AudioSeparation = "audio-separation";

    /// <summary>Audio and text in, vectors in a shared space out; zero-shot audio classification (<c>Sharplight.Audio.IAudioEmbedder</c>).</summary>
    public const string AudioEmbedding = "audio-embedding";

    /// <summary>Text in, music audio out (<c>Sharplight.Audio.IMusicGenerator</c>).</summary>
    public const string MusicGeneration = "music-generation";

    /// <summary>Text (and lyrics) in, music or sound out with a latent diffusion model (<c>Sharplight.Audio.IAudioGenerator</c>).</summary>
    public const string AudioGeneration = "audio-generation";

    /// <summary>
    /// Histories in, quantile forecasts of the next steps out (<c>Sharplight.TimeSeries.ITimeSeriesForecaster</c>: Chronos, Chronos-Bolt, TimesFM, Moirai;
    /// Chronos-2 also forecasts several series jointly with covariates).
    /// </summary>
    public const string TimeSeriesForecasting = "time-series";

    /// <summary>
    /// Protein or nucleotide sequences in, embeddings, masked-residue predictions and variant effect scores out (<c>Sharplight.Bio.IBioSequenceModel</c>:
    /// ESM-2 protein language models).
    /// </summary>
    public const string BioSequence = "bio-sequence";

    /// <summary>
    /// A protein sequence in, its predicted 3D structure out: atom coordinates with per-residue confidence (pLDDT), pTM and the predicted aligned
    /// error, writable as PDB (<c>Sharplight.Bio.IProteinStructurePredictor</c>: ESMFold).
    /// </summary>
    public const string ProteinStructure = "protein-structure";

    /// <summary>
    /// An image (or a prompt) in, a 3D object out: a triangle mesh with vertex colours, or a coloured point cloud (<c>Sharplight.ThreeD.IMeshGenerator</c>;
    /// image-to-3D models such as TripoSR, Hunyuan3D and TRELLIS, reconstruction models such as VGGT).
    /// </summary>
    public const string ThreeDGeneration = "3d-generation";

    /// <summary>
    /// Camera images, a language instruction (and the robot's state) in, the next robot action(s) out: vision-language-action policies
    /// (<c>Sharplight.Robotics.IRobotActionPredictor</c>: OpenVLA).
    /// </summary>
    public const string RobotAction = "robot-action";

    /// <summary>
    /// A prompt with questions and their options in, one score per option out: decision models with a span scoring head
    /// (<c>Sharplight.Scoring.ISpanScorer</c>: Clef, vLLM Decision 2.0).
    /// </summary>
    public const string SpanScoring = "span-scoring";
}
