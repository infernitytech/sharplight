using System.Text.Json.Nodes;

namespace Sharplight.Scoring;

/// <summary>
/// A typed question of a <see cref="DecisionRequest"/> (llama.cpp's <c>/v1/systemone</c> question). <see cref="Criteria"/> depends on the kind:
/// for <see cref="QuestionKind.Choice"/> the options in request order, for <see cref="QuestionKind.Score"/> the levels lowest first with the keys
/// "0", "1", ..., for <see cref="QuestionKind.Binary"/> (llama.cpp's "noul") the descriptions of "true" and / or "false" (none, one or both, in
/// request order). The prompt format decides the order the model sees (<see cref="DecisionPrompts.Options"/>).
/// </summary>
/// <param name="Id">The id of the question; the answer carries it.</param>
/// <param name="Kind">What the question asks.</param>
/// <param name="Instructions">The question: text, or a JSON object or array (given to the model as JSON text).</param>
/// <param name="Criteria">The options or descriptions, see above.</param>
public sealed record DecisionQuestion(string Id, QuestionKind Kind, JsonNode? Instructions, IReadOnlyList<DecisionOption> Criteria)
{
    /// <summary>A choice among <paramref name="options"/>.</summary>
    /// <param name="id">The id of the question.</param>
    /// <param name="instructions">The question.</param>
    /// <param name="options">The options (key and description).</param>
    /// <returns>The question.</returns>
    public static DecisionQuestion Choice(string id, JsonNode? instructions, params IEnumerable<DecisionOption> options)
        => new(id, QuestionKind.Choice, instructions, [.. options]);

    /// <summary>A level on a scale; the levels get the keys "0", "1", ... (lowest first).</summary>
    /// <param name="id">The id of the question.</param>
    /// <param name="instructions">The question.</param>
    /// <param name="levels">The descriptions of the levels, lowest first.</param>
    /// <returns>The question.</returns>
    public static DecisionQuestion Score(string id, JsonNode? instructions, params IEnumerable<JsonNode?> levels)
        => new(id, QuestionKind.Score, instructions, [.. levels.Select((d, i) => new DecisionOption(i.ToString(System.Globalization.CultureInfo.InvariantCulture), d))]);

    /// <summary>A yes/no question; <paramref name="descriptions"/> may describe "true" and "false" (the format has defaults).</summary>
    /// <param name="id">The id of the question.</param>
    /// <param name="instructions">The question.</param>
    /// <param name="descriptions">Options with the key "true" or "false" and their descriptions, in request order.</param>
    /// <returns>The question.</returns>
    public static DecisionQuestion Binary(string id, JsonNode? instructions, params IEnumerable<DecisionOption> descriptions)
        => new(id, QuestionKind.Binary, instructions, [.. descriptions]);
}
