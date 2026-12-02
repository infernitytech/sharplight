namespace Sharplight.Studio.Models;

/// <summary>The result of a classification as the Classify page keeps it (<c>result.json</c> of the run).</summary>
internal sealed record ClassificationResultFile
{
    /// <summary>
    /// The result's mode: <c>text</c> (labels of the model), <c>zero-shot</c> (the candidate labels), <c>token</c> (entities of a token
    /// classifier) or <c>entities</c> (entities of the types in <see cref="Candidates"/>, entity extraction).
    /// </summary>
    public string Mode { get; init; } = "text";

    /// <summary>The classified text.</summary>
    public string Text { get; init; } = "";

    /// <summary>The model.</summary>
    public string Model { get; init; } = "";

    /// <summary>The number of tokens the model read.</summary>
    public int Tokens { get; init; }

    /// <summary>The candidate labels of a zero-shot run, the entity types of an entity extraction, else empty.</summary>
    public List<string> Candidates { get; init; } = [];

    /// <summary>The labels with their scores, best first (text and zero-shot modes).</summary>
    public List<ClassificationLabelRecord> Labels { get; init; } = [];

    /// <summary>The entities in text order (token and entities modes).</summary>
    public List<ClassificationEntityRecord> Entities { get; init; } = [];
}
