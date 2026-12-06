namespace Sharplight.AspNetCore;

/// <summary>
/// Short, stable names of the API operations for usage records and metrics (<see cref="SharplightUsage.Api"/>), independent of the route
/// group the endpoints are mapped into.
/// </summary>
public static class SharplightApiNames
{
    /// <summary>OpenAI <c>POST /v1/chat/completions</c>.</summary>
    public const string OpenAiChatCompletions = "openai.chat.completions";

    /// <summary>OpenAI <c>POST /v1/responses</c> (Responses API).</summary>
    public const string OpenAiResponses = "openai.responses";

    /// <summary>OpenAI <c>POST /v1/completions</c>.</summary>
    public const string OpenAiCompletions = "openai.completions";

    /// <summary>OpenAI <c>POST /v1/embeddings</c>.</summary>
    public const string OpenAiEmbeddings = "openai.embeddings";

    /// <summary>OpenAI <c>POST /v1/audio/transcriptions</c>.</summary>
    public const string OpenAiAudioTranscriptions = "openai.audio.transcriptions";

    /// <summary>OpenAI Realtime transcription (<c>GET /v1/realtime</c>, a WebSocket).</summary>
    public const string OpenAiRealtimeTranscription = "openai.realtime.transcription";

    /// <summary>OpenAI <c>POST /v1/audio/translations</c>.</summary>
    public const string OpenAiAudioTranslations = "openai.audio.translations";

    /// <summary>OpenAI <c>POST /v1/audio/speech</c>.</summary>
    public const string OpenAiAudioSpeech = "openai.audio.speech";

    /// <summary>Sharplight <c>POST /v1/audio/conversation</c> (a recording) and its WebSocket form (<c>GET</c>, a live conversation).</summary>
    public const string AudioConversation = "audio.conversation";

    /// <summary>Sharplight <c>/v1/audio/voices</c> (saved voices, #1163): <c>POST</c> (the recording is metered as input audio), <c>GET</c> and <c>DELETE /{name}</c>.</summary>
    public const string AudioVoices = "audio.voices";

    /// <summary>OpenAI <c>POST /v1/images/generations</c>.</summary>
    public const string OpenAiImagesGenerations = "openai.images.generations";

    /// <summary>OpenAI <c>POST /v1/images/edits</c>.</summary>
    public const string OpenAiImagesEdits = "openai.images.edits";

    /// <summary>Sharplight <c>POST /v1/timeseries/forecast</c>.</summary>
    public const string TimeSeriesForecast = "timeseries.forecast";

    /// <summary>Sharplight <c>POST /v1/bio/embeddings</c> (biological sequence embeddings).</summary>
    public const string BioEmbeddings = "bio.embeddings";

    /// <summary>Sharplight <c>POST /v1/bio/predict</c> (masked residue predictions).</summary>
    public const string BioPredict = "bio.predict";

    /// <summary>Sharplight <c>POST /v1/bio/variants</c> (zero-shot variant effect scores).</summary>
    public const string BioVariants = "bio.variants";

    /// <summary>Sharplight <c>POST /v1/bio/contacts</c> (residue contact maps).</summary>
    public const string BioContacts = "bio.contacts";

    /// <summary>Sharplight <c>POST /v1/bio/likelihood</c> (sequence log-likelihoods under a causal model).</summary>
    public const string BioLikelihood = "bio.likelihood";

    /// <summary>Sharplight <c>POST /v1/bio/structure</c> (protein structure prediction).</summary>
    public const string BioStructure = "bio.structure";

    /// <summary>Sharplight <c>POST /v1/classify</c>.</summary>
    public const string Classify = "classify";

    /// <summary>Sharplight <c>POST /v1/classify/zero-shot</c>.</summary>
    public const string ClassifyZeroShot = "classify.zero-shot";

    /// <summary>Sharplight <c>POST /v1/classify/tokens</c>.</summary>
    public const string ClassifyTokens = "classify.tokens";

    /// <summary>Sharplight <c>POST /v1/classify/entities</c> (zero-shot entity extraction, GLiNER).</summary>
    public const string ClassifyEntities = "classify.entities";

    /// <summary>Sharplight <c>POST /v1/score/spans</c> (decision models).</summary>
    public const string ScoreSpans = "score.spans";

    /// <summary>llama.cpp-compatible <c>POST /v1/systemone</c> (typed decisions of decision models).</summary>
    public const string SystemOne = "systemone";

    /// <summary>Anthropic <c>POST /v1/messages</c>.</summary>
    public const string AnthropicMessages = "anthropic.messages";

    /// <summary>Anthropic <c>POST /v1/messages/count_tokens</c>.</summary>
    public const string AnthropicCountTokens = "anthropic.messages.count_tokens";

    /// <summary>Cohere / Jina style <c>POST /v1/rerank</c> (also <c>/v2/rerank</c>, <c>/rerank</c>).</summary>
    public const string Rerank = "rerank";

    /// <summary><c>GET /v1/models</c>.</summary>
    public const string ModelsList = "models.list";

    /// <summary><c>GET /v1/models/{id}</c>.</summary>
    public const string ModelsGet = "models.get";

    private static readonly (string Suffix, string Name)[] s_routes =
    [
        ("/v1/messages/count_tokens", AnthropicCountTokens),
        ("/v1/messages", AnthropicMessages),
        ("/v1/chat/completions", OpenAiChatCompletions),
        ("/v1/completions", OpenAiCompletions),
        ("/v1/responses", OpenAiResponses),
        ("/v1/embeddings", OpenAiEmbeddings),
        ("/v1/audio/transcriptions", OpenAiAudioTranscriptions),
        ("/v1/realtime", OpenAiRealtimeTranscription),
        ("/v1/audio/translations", OpenAiAudioTranslations),
        ("/v1/audio/speech", OpenAiAudioSpeech),
        ("/v1/audio/conversation", AudioConversation),
        ("/v1/audio/voices", AudioVoices),
        ("/v1/audio/voices/{name}", AudioVoices),
        ("/v1/images/generations", OpenAiImagesGenerations),
        ("/v1/images/edits", OpenAiImagesEdits),
        ("/v1/timeseries/forecast", TimeSeriesForecast),
        ("/v1/bio/embeddings", BioEmbeddings),
        ("/v1/bio/predict", BioPredict),
        ("/v1/bio/variants", BioVariants),
        ("/v1/bio/contacts", BioContacts),
        ("/v1/bio/likelihood", BioLikelihood),
        ("/v1/bio/structure", BioStructure),
        ("/v1/classify/zero-shot", ClassifyZeroShot),
        ("/v1/classify/tokens", ClassifyTokens),
        ("/v1/classify/entities", ClassifyEntities),
        ("/v1/classify", Classify),
        ("/v1/score/spans", ScoreSpans),
        ("/v1/systemone", SystemOne),
        ("/rerank", Rerank),
        ("/v1/models/{id}", ModelsGet),
        ("/v1/models", ModelsList),
    ];

    /// <summary>The name of the operation a route pattern serves (matched by its end, so any group prefix works); the pattern itself when unknown.</summary>
    /// <param name="routePattern">The endpoint's route pattern.</param>
    /// <returns>The name.</returns>
    public static string Of(string routePattern)
    {
        ArgumentNullException.ThrowIfNull(routePattern);
        foreach (var (suffix, name) in s_routes)
        {
            if (routePattern.EndsWith(suffix, StringComparison.Ordinal))
            {
                return name;
            }
        }

        return routePattern;
    }
}
