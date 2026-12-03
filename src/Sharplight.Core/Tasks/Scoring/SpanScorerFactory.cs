using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Scoring;

/// <summary>Creates <see cref="ISpanScorer"/>s for models with a span scoring head (<see cref="WellKnown.ScoreSpansGraph"/>).</summary>
/// <param name="kind">The model kind served.</param>
internal sealed class SpanScorerFactory(string kind) : ITaskClientFactory
{
    public string Kind => kind;

    public Type ClientType => typeof(ISpanScorer);

    public bool CanCreate(TaskModel model) => model.Definition.Graphs.ContainsKey(WellKnown.ScoreSpansGraph);

    public ITaskClient Create(TaskModel model) => new SpanScorerClient(model);
}
