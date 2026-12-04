using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Tensors;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>Switching single passes off (<see cref="GraphOptimizer.Without"/>, loaders' disabled passes) and the stateless-only projection merge.</summary>
public class GraphOptimizerPassSwitchTests
{
    private const int K = 16;
    private const string MainGraph = "t";

    /// <summary>A graph with a GELU written out and two projections of one x, over the weights of <paramref name="tg"/>.</summary>
    private static ComputeGraph Model(TestGraph tg, bool projections = true)
    {
        var b = tg.B;
        var x = tg.InF("x", 4, K);
        var phi = b.Add(b.Unary("Erf", b.Mul(x, Scalar(b, 0.70710678f))), Scalar(b, 1));
        b.Output("gelu", b.Mul(b.Mul(x, Scalar(b, 0.5f)), phi));
        if (projections)
        {
            b.Output("a", b.Silu(b.MatMul(x, tg.WF("wa", Kit.Rand(8 * K, 1, 0.3f), 8, K))));
            b.Output("b", b.Silu(b.MatMul(x, tg.WF("wb", Kit.Rand(8 * K, 2, 0.3f), 8, K))));
        }

        return b.Build();
    }

    private static ModelDefinition Definition(TestGraph tg, IEnumerable<ComputeGraph> graphs, IReadOnlyList<StateDefinition>? states = null) => new()
    {
        Architecture = "test",
        Weights = new Dictionary<string, WeightInfo>(tg.Weights),
        Graphs = graphs.ToDictionary(g => g.Name),
        States = states ?? [],
    };

    [Fact]
    public void DefaultPipelineNamesAreThePassNames()
    {
        Assert.Equal(GraphPasses.All, GraphOptimizer.Default.PassNames);
        Assert.Contains(GraphPasses.ScaleFolding, GraphPasses.All);
        Assert.Contains(GraphPasses.ProjectionMerge, GraphPasses.All);
    }

    [Fact]
    public void WithoutRemovesTheNamedPassesAndNamesThemInTheId()
    {
        var without = GraphOptimizer.Default.Without([GraphPasses.GeluFusion]);

        Assert.DoesNotContain(GraphPasses.GeluFusion, without.PassNames);
        Assert.Equal(GraphOptimizer.Default.PassNames.Count - 1, without.PassNames.Count);
        Assert.NotEqual(GraphOptimizer.Default.Id, without.Id);
        Assert.Contains(GraphPasses.GeluFusion, without.Id);
        Assert.Equal(GraphOptimizer.Default.PassNames.Where(n => n != GraphPasses.GeluFusion), without.PassNames);
    }

    [Fact]
    public void IdDependsOnTheSetOfLeftOutPassesOnly()
    {
        var a = GraphOptimizer.Default.Without([GraphPasses.GeluFusion, GraphPasses.AttentionFusion]);
        var b = GraphOptimizer.Default.Without([GraphPasses.AttentionFusion, GraphPasses.GeluFusion, GraphPasses.AttentionFusion]);
        var c = GraphOptimizer.Default.Without([GraphPasses.GeluFusion]);

        Assert.Equal(a.Id, b.Id);
        Assert.NotEqual(a.Id, c.Id);
        Assert.Contains(GraphPasses.AttentionFusion, a.Id);
    }

    [Fact]
    public void WithoutNothingIsTheDefaultPipeline() => Assert.Same(GraphOptimizer.Default, GraphOptimizer.Default.Without([]));

    [Fact]
    public void WithoutAnUnknownPassThrows()
    {
        var e = Assert.Throws<ArgumentException>(() => GraphOptimizer.Default.Without([GraphPasses.GeluFusion, "no-such-pass"]));

        Assert.Contains("no-such-pass", e.Message);
        Assert.Throws<ArgumentNullException>(() => GraphOptimizer.Default.Without(null!));
        Assert.Throws<ArgumentException>(() => GraphOptimizer.Default.Without([GraphPasses.GeluFusion]).Without([GraphPasses.GeluFusion]));
    }

    [Fact]
    public void LeftOutFusionStaysWrittenOut()
    {
        var g = Model(new TestGraph(), projections: false);

        var fused = GraphOptimizer.Default.Optimize(g).Graph;
        var kept = GraphOptimizer.Default.Without([GraphPasses.GeluFusion]).Optimize(g).Graph;

        Assert.Equal(1, Count(fused, "Gelu"));
        Assert.Equal(0, Count(fused, "Erf"));
        Assert.Equal(0, Count(kept, "Gelu"));
        Assert.Equal(1, Count(kept, "Erf"));
        AssertClose(g, kept, RandomInputs(g));
    }

    [Fact]
    public void PrepareForLoadWithDisabledPassesKeepsThePatternAndRecordsIt()
    {
        var tg = new TestGraph();
        var definition = Definition(tg, [Model(tg)]);
        var disabled = new[] { GraphPasses.GeluFusion };

        var prepared = GraphOptimizer.PrepareForLoad(definition, disabledPasses: disabled);

        Assert.NotSame(definition, prepared);
        Assert.Equal(1, Count(prepared.Graphs[MainGraph], "Erf"));
        Assert.Equal(0, Count(prepared.Graphs[MainGraph], "Gelu"));
        Assert.Equal(1, Count(prepared.Graphs[MainGraph], "MatMul"));   // the other passes ran
        Assert.Equal(GraphOptimizer.Default.Without(disabled).Id, prepared.Properties[GraphOptimizer.OptimizedProperty]);
        Assert.False(GraphOptimizer.IsOptimized(prepared));
        Assert.Same(prepared, GraphOptimizer.PrepareForLoad(prepared, disabledPasses: disabled));

        // The whole pipeline does not take the partly optimized definition as its own.
        var full = GraphOptimizer.PrepareForLoad(prepared);
        Assert.NotSame(prepared, full);
        Assert.Equal(1, Count(full.Graphs[MainGraph], "Gelu"));
        Assert.True(GraphOptimizer.IsOptimized(full));
    }

    [Fact]
    public void PrepareForLoadWithAnUnknownPassThrows()
    {
        var tg = new TestGraph();
        var definition = Definition(tg, [Model(tg)]);

        Assert.Throws<ArgumentException>(() => GraphOptimizer.PrepareForLoad(definition, disabledPasses: ["bogus"]));
    }

    [Fact]
    public void PrepareForLoadWithEmptyDisabledPassesIsTheDefaultPipeline()
    {
        var tg = new TestGraph();
        var definition = Definition(tg, [Model(tg)]);

        var prepared = GraphOptimizer.PrepareForLoad(definition, disabledPasses: []);

        Assert.True(GraphOptimizer.IsOptimized(prepared));
    }

    [Fact]
    public void AdapterOptionsDisableNoPassByDefault()
    {
        Assert.Empty(new AdapterOptions().DisabledGraphPasses);
    }

    [Fact]
    public void ProjectionMergeKeepsTheMembersAndReadsAMergedView()
    {
        var tg = new TestGraph();
        var definition = Definition(tg, [Model(tg)]);

        var result = GraphOptimizer.Default.Optimize(definition).Definition;

        Assert.Equal(["wa", "wb"], result.Weights.Keys.Order());   // adapters rebuild graphs from the members
        var graph = result.Graphs[MainGraph];
        Assert.Equal(1, Count(graph, "MatMul"));
        var merged = graph.Weights.Single().Weight!;
        Assert.Equal("wa+wb", merged.Name);
        Assert.Equal(new Shape(16, K), merged.Shape);
        Assert.Same(merged, NarrowProductMerging.Resolve("wa+wb", result.Weights.GetValueOrDefault));   // what a package reader resolves
    }

    [Fact]
    public void AnotherGraphStillReadsAMember()
    {
        var tg = new TestGraph();
        var main = Model(tg);
        var b = new GraphBuilder("other", n => tg.Weights.GetValueOrDefault(n));
        var x = b.Input("x", InputRole.Other, DataType.F32, new Shape(4, K));
        b.Output("a", b.MatMul(x, b.Weight("wa")));
        var definition = Definition(tg, [main, b.Build()]);

        var result = GraphOptimizer.Default.Optimize(definition).Definition;

        Assert.Equal(["wa", "wb"], result.Weights.Keys.Order());
        Assert.Equal(1, Count(result.Graphs[MainGraph], "MatMul"));
        Assert.Equal("wa", result.Graphs["other"].Weights.Single().Weight!.Name);
    }

    [Fact]
    public void ProjectionMergeIsSkippedForDefinitionsWithStates()
    {
        var tg = new TestGraph();
        var state = new StateDefinition { Name = "kv", Type = DataType.F32, Shape = new Shape(Dim.Sym("ctx"), 8), Kind = StateKind.KeyCache };
        var definition = Definition(tg, [Model(tg)], [state]);

        var result = GraphOptimizer.Default.Optimize(definition);

        Assert.Equal(["wa", "wb"], result.Definition.Weights.Keys.Order());
        Assert.Equal(2, Count(result.Definition.Graphs[MainGraph], "MatMul"));
        Assert.Equal(1, Count(result.Definition.Graphs[MainGraph], "Gelu"));   // the other passes still run
        Assert.DoesNotContain(result.Statistics, s => s.Pass == GraphPasses.ProjectionMerge);
        Assert.Equal(GraphOptimizer.PipelineId, result.Definition.Properties[GraphOptimizer.OptimizedProperty]);
    }

    [Fact]
    public void WithoutProjectionMergeKeepsTheMembers()
    {
        var tg = new TestGraph();
        var definition = Definition(tg, [Model(tg)]);

        var result = GraphOptimizer.Default.Without([GraphPasses.ProjectionMerge]).Optimize(definition).Definition;

        Assert.Equal(["wa", "wb"], result.Weights.Keys.Order());
        Assert.Equal(2, Count(result.Graphs[MainGraph], "MatMul"));
    }

    [Fact]
    public void ProjectionMergeKeepsTheResultsOfTheModel()
    {
        var tg = new TestGraph();
        var g = Model(tg);
        var definition = Definition(tg, [g]);

        var result = GraphOptimizer.Default.Optimize(definition).Definition;

        AssertClose(g, result.Graphs[MainGraph], RandomInputs(g), 1e-5);
    }
}
