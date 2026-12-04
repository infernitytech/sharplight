using System.Text.Json;

namespace Sharplight.Llm.Structured;

/// <summary>
/// A requested output structure (OpenAI <c>response_format</c>, vLLM <c>structured_outputs</c>): a JSON object, a JSON
/// schema, a regular expression, a GBNF grammar or a fixed set of choices. The chat layer compiles it into a grammar,
/// combined with the model's reasoning block and tool-call syntax where needed, and enforces it with token masks.
/// Immutable.
/// </summary>
public sealed class OutputFormat
{
    private enum FormatKind
    {
        JsonObject,
        JsonSchema,
        Regex,
        Gbnf,
        Choice,
    }

    private readonly FormatKind _kind;
    private readonly string _text;
    private readonly IReadOnlyList<string> _choices;

    private OutputFormat(FormatKind kind, string text, IReadOnlyList<string>? choices = null, bool? addsPromptHint = null)
    {
        _kind = kind;
        _text = text;
        _choices = choices ?? [];
        AddsPromptHint = addsPromptHint;
    }

    /// <summary>Any JSON object.</summary>
    public static OutputFormat JsonObject { get; } = new(FormatKind.JsonObject, "");

    /// <summary>JSON valid under <paramref name="schemaJson"/> (see <see cref="Grammar.FromJsonSchema(string)"/> for the supported subset).</summary>
    public static OutputFormat JsonSchema(string schemaJson) => new(FormatKind.JsonSchema, schemaJson);

    /// <summary>Text matching the regular expression as a whole (see <see cref="Grammar.FromRegex"/>).</summary>
    public static OutputFormat Regex(string pattern) => new(FormatKind.Regex, pattern);

    /// <summary>Text matching a GBNF grammar from its <c>root</c> rule (see <see cref="Grammar.FromGbnf"/>).</summary>
    public static OutputFormat Gbnf(string grammar) => new(FormatKind.Gbnf, grammar);

    /// <summary>Exactly one of <paramref name="choices"/>.</summary>
    public static OutputFormat Choice(IReadOnlyList<string> choices) => new(FormatKind.Choice, "", choices);

    /// <summary>True for the JSON formats (the chat layer adds a JSON instruction to the prompt for them, see <see cref="PromptHint"/>).</summary>
    public bool IsJson => _kind is FormatKind.JsonObject or FormatKind.JsonSchema;

    /// <summary>
    /// The instruction the chat layers append to the system prompt for a JSON format (the schema included for <see cref="JsonSchema"/>), or
    /// null for the other formats. The grammar enforces the format either way; the hint keeps models from spending tokens fighting the
    /// mask, at the cost of the prompt tokens. Switch it off per request (<see cref="WithPromptHint"/>, HTTP <c>response_format_hint</c>) or
    /// per model (<c>ModelServiceOptions.ResponseFormatHint</c>). One wording for every chat layer, so the
    /// same request renders the same prompt (and hits the same prefix cache) through each of them.
    /// </summary>
    public string? PromptHint => _kind switch
    {
        FormatKind.JsonSchema => "Respond only with valid JSON that matches this JSON schema, and no other text:\n" + _text,
        FormatKind.JsonObject => "Respond only with a single valid JSON object and no other text.",
        _ => null,
    };

    /// <summary>
    /// Whether the chat layer appends <see cref="PromptHint"/> to the system prompt for this format; null = the model's default
    /// (<c>ModelServiceOptions.ResponseFormatHint</c>). Enforcement by the grammar is the same either way. With false the rendered prompt equals
    /// the one without a response format, so a warm-up request without it shares the whole prefix.
    /// </summary>
    public bool? AddsPromptHint { get; }

    /// <summary>The same format with <see cref="AddsPromptHint"/> set (null = the model's default).</summary>
    public OutputFormat WithPromptHint(bool? add) => add == AddsPromptHint ? this : new(_kind, _text, _choices, add);

    /// <summary>Identifies the format for caching compiled grammars.</summary>
    internal string CacheKey => $"{_kind}\u0001{_text}\u0001{string.Join('\u0001', _choices)}";

    /// <summary>Compiles the format alone into a grammar, validating it.</summary>
    /// <exception cref="FormatException">An invalid regex or grammar.</exception>
    /// <exception cref="ArgumentException">An invalid grammar (undefined or left-recursive rules) or an empty choice list.</exception>
    /// <exception cref="JsonException">The schema is not JSON.</exception>
    /// <exception cref="NotSupportedException">The schema uses an unsupported construct.</exception>
    public Grammar ToGrammar()
    {
        var builder = new GrammarBuilder();
        builder.Add("root", AddTo(builder));
        return builder.Build("root");
    }

    /// <summary>
    /// <see cref="AddTo"/> for a chat answer: a JSON format may also come inside a Markdown code fence (<c>```json\n</c> or <c>```\n</c>
    /// before the value, <c>```</c> after its trailing whitespace), as llama.cpp's chat parsers allow (#753; its Gemma 4 parser even requires
    /// the fence). The chat output parser strips the fence (<see cref="Serving.Chat.ChatOutputParserOptions.StripJsonFence"/>), so the content
    /// is the JSON value either way. Unlike <see cref="AddTo"/>, a JSON answer starts with the value or the fence, without leading whitespace
    /// (#987): a model that would rather write prose takes every blank the grammar allows before it is forced into the JSON (Gemma 4 12B wrote
    /// the whole 80-byte allowance). Other formats are returned as <see cref="AddTo"/> gives them.
    /// </summary>
    internal GrammarExpr AddChatAnswerTo(GrammarBuilder builder)
    {
        if (!IsJson)
        {
            return AddTo(builder);
        }

        string name = builder.NewName("json-answer");
        builder.Add(name, GrammarExpr.Seq(AddJsonValueTo(builder), JsonSchemaCompiler.Whitespace()));
        var json = GrammarExpr.Ref(name);
        return GrammarExpr.Choice(json, GrammarExpr.Seq(
            GrammarExpr.Literal("```"), GrammarExpr.Optional(GrammarExpr.Literal("json")), GrammarExpr.Literal("\n"), json, GrammarExpr.Literal("```")));
    }

    /// <summary>Adds the rules of this format to <paramref name="builder"/> and returns the expression of the formatted text.</summary>
    internal GrammarExpr AddTo(GrammarBuilder builder)
    {
        switch (_kind)
        {
            case FormatKind.JsonObject:
            case FormatKind.JsonSchema:
                return JsonSchemaCompiler.Document(AddJsonValueTo(builder));

            case FormatKind.Regex:
                return RegexCompiler.Compile(_text);
            case FormatKind.Gbnf:
            {
                string prefix = builder.NewName("gbnf") + ":";
                GbnfParser.ParseInto(builder, _text, prefix);
                if (!builder.Contains(prefix + "root"))
                {
                    throw new ArgumentException("The grammar has no 'root' rule.");
                }

                return GrammarExpr.Ref(prefix + "root");
            }

            default:
                if (_choices.Count == 0)
                {
                    throw new ArgumentException("A choice format needs at least one choice.");
                }

                return GrammarExpr.Choice(_choices.Select(GrammarExpr.Literal));
        }
    }

    /// <summary>The JSON value of a JSON format, without the surrounding whitespace of a document.</summary>
    private GrammarExpr AddJsonValueTo(GrammarBuilder builder)
    {
        if (_kind == FormatKind.JsonObject)
        {
            JsonSchemaCompiler.DefineCommonRules(builder);
            return JsonSchemaCompiler.AnyObject();
        }

        using var doc = JsonDocument.Parse(_text);
        var compiler = new JsonSchemaCompiler(builder, doc.RootElement);
        return compiler.Compile(doc.RootElement);
    }
}
