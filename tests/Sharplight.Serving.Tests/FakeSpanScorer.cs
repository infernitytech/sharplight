using Sharplight.Models;
using Sharplight.Scoring;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A span scorer whose option score is the number of exclamation marks in the option's text; a prompt costs one token per character.
/// Options belong to questions by <see cref="ISpanScorer.ScoreAsync"/>'s rule. By default at most 2 questions, 4 options and 64 tokens per
/// prompt (over the token limit throws like the real scorer) and no decision prompt format. Records the segments and options of every call, and
/// the images of <see cref="ISpanScorer.ScoreWithImagesAsync"/> (taken only with <c>images</c>).
/// </summary>
internal sealed class FakeSpanScorer(DecisionPromptFormat? format = null, int maxTokens = 64, int maxQuestions = 2, int maxOptions = 4, bool images = false) : ISpanScorer
{
    public bool SupportsImages => images;

    public List<IReadOnlyList<RgbImage>> Images { get; } = [];

    public Task<SpanScoringResult> ScoreWithImagesAsync(IReadOnlyList<PromptSegment> segments, IReadOnlyList<RgbImage> given, SpanScoringOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        if (given.Count > 0 && !images)
        {
            throw new NotSupportedException("fake: no images");
        }

        Images.Add(given);
        return ScoreAsync(segments, options, cancellationToken);
    }

    public TaskClientMetadata Metadata { get; } = new(ModelKinds.SpanScoring, "fake-decision", "fake");

    public DecisionPromptFormat? DecisionFormat => format;

    public int MaxPromptTokens => maxTokens;

    public int MaxQuestions => maxQuestions;

    public int MaxOptions => maxOptions;

    public List<(IReadOnlyList<PromptSegment> Segments, SpanScoringOptions? Options)> Calls { get; } = [];

    public Task<SpanScoringResult> ScoreAsync(IReadOnlyList<PromptSegment> segments, SpanScoringOptions? options = null, CancellationToken cancellationToken = default)
    {
        Calls.Add((segments, options));
        int tokens = segments.Sum(s => s.Text.Length);
        if (tokens > MaxPromptTokens)
        {
            return Task.FromException<SpanScoringResult>(new ArgumentException($"The prompt has {tokens} tokens; at most {MaxPromptTokens} tokens are accepted."));
        }

        var scores = new List<float>();
        var questions = new List<int>();
        int question = -1;
        var pending = new List<int>();
        foreach (var s in segments)
        {
            if (s.Role == PromptSegmentRole.Question)
            {
                question++;
                foreach (int i in pending)
                {
                    questions[i] = question;
                }

                pending.Clear();
            }
            else if (s.Role == PromptSegmentRole.Option)
            {
                if (question < 0)
                {
                    pending.Add(scores.Count);
                }

                scores.Add(s.Text.Count(c => c == '!'));
                questions.Add(Math.Max(0, question));
            }
        }

        return Task.FromResult(new SpanScoringResult(scores, questions, tokens));
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
