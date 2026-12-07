namespace Sharplight.ModelFeed.Sets;

/// <summary>
/// Roles of a <see cref="FeedSetComponent"/>: the job a model does in its set. A host maps each role to its own setting (Sharplight
/// Server's knowledge settings: embedding model, reranker, sparse model, document parser, captioner, speech model). One package may fill
/// several roles of a set (a vision chat model as captioner and as the model that answers). Readers ignore roles they do not know.
/// </summary>
public static class FeedSetRoles
{
    /// <summary>Dense text embeddings of chunks and queries (vector search). Every RAG set has one.</summary>
    public const string Embedding = "embedding";

    /// <summary>Cross-encoder that re-scores the search hits of a query.</summary>
    public const string Reranker = "reranker";

    /// <summary>Sparse (lexical) embeddings for hybrid search.</summary>
    public const string SparseEmbedding = "sparse-embedding";

    /// <summary>Vision model that reads scanned pages and images (OCR, tables, formulas) when documents are parsed.</summary>
    public const string DocumentParser = "document-parser";

    /// <summary>Vision chat model that describes pictures and video frames, so they are found by text queries.</summary>
    public const string Captioner = "captioner";

    /// <summary>Speech to text of audio files and of the sound track of videos.</summary>
    public const string SpeechRecognition = "speech-recognition";

    /// <summary>Voice activity detection that cuts long recordings before transcription.</summary>
    public const string VoiceActivity = "voice-activity";

    /// <summary>Image embeddings in a space shared with text (pictures found by text queries without captions).</summary>
    public const string ImageEmbedding = "image-embedding";

    /// <summary>Multi-vector (late interaction) embeddings of page images: visual document retrieval without OCR.</summary>
    public const string VisualDocumentEmbedding = "visual-document-embedding";

    /// <summary>Chat model that answers from the retrieved passages.</summary>
    public const string Generation = "generation";
}
