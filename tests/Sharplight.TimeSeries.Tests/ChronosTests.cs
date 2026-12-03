namespace Sharplight.TimeSeries.Tests;

/// <summary>
/// Chronos (T5 token forecasters) against the chronos-forecasting package's ChronosPipeline with the same weights, decoded greedily (top-k 1, one sample) so that both
/// sides are deterministic (<c>tools/timeseries-reference/reference_chronos.py</c>).
/// </summary>
public class ChronosTests
{
    [Theory]
    [InlineData("chronos-t5-tiny", false)]
    [InlineData("chronos-t5-tiny", true)]
    [InlineData("chronos-t5-mini", false)]
    [InlineData("chronos-t5-mini", true)]
    [InlineData("chronos-t5-small", false)]
    [InlineData("chronos-t5-small", true)]
    [InlineData("chronos-t5-base", false)]
    [InlineData("chronos-t5-base", true)]
    [InlineData("chronos-t5-large", false)]
    [InlineData("chronos-t5-large", true)]
    public async Task Greedy_forecasts_match_the_reference(string name, bool gpu)
    {
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        Assert.Equal(512, forecaster.ContextLength);
        Assert.Equal(64, forecaster.DefaultHorizon);
        foreach (var reference in TimeSeriesModels.Cases(name))
        {
            var options = new TimeSeriesForecastOptions { Horizon = reference.Horizon, QuantileLevels = reference.Levels, SampleCount = 1, TopK = 1 };
            var forecast = await forecaster.ForecastSeriesAsync(reference.History, options, TestContext.Current.CancellationToken);
            Assert.Equal(reference.Horizon, forecast.Horizon);
            double error = TimeSeriesModels.RelativeError(forecast.Quantiles, reference.Quantiles);
            TestContext.Current.TestOutputHelper?.WriteLine($"{reference.Name}: error {error:E2} (of the forecast's range)");
            Assert.True(error < 1e-4, $"{reference.Name}: error {error:E2}");
        }
    }

    [Fact]
    public async Task Sampled_forecasts_are_reproducible_with_a_seed_and_ordered()
    {
        string name = "chronos-t5-tiny";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu: false), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        var history = TimeSeriesModels.Cases(name)[0].History;
        var options = new TimeSeriesForecastOptions { Horizon = 24, SampleCount = 8, Seed = 3 };
        var a = await forecaster.ForecastSeriesAsync(history, options, TestContext.Current.CancellationToken);
        var b = await forecaster.ForecastSeriesAsync(history, options, TestContext.Current.CancellationToken);
        Assert.Equal(a.Quantiles, b.Quantiles);
        Assert.Equal(9, a.QuantileLevels.Count);
        for (int t = 0; t < 24; t++)
        {
            for (int q = 1; q < a.Quantiles.Count; q++)
            {
                Assert.True(a.Quantiles[q][t] >= a.Quantiles[q - 1][t]);
            }
        }
    }

    [Theory]
    [InlineData("chronos-t5-tiny", false)]
    [InlineData("chronos-t5-small", false)]
    [InlineData("chronos-t5-small", true)]
    public async Task Batched_greedy_paths_of_several_series_match_the_reference(string name, bool gpu)
    {
        // Every case's paths in shared decoder passes (ForecastBatchAsync, three greedy paths each): each must still be the reference's forecast.
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        var client = Assert.IsType<TokenForecasterClient>(forecaster);
        TestContext.Current.TestOutputHelper?.WriteLine($"{client.LanesPerPass} lanes, {client.ContextsPerPass} contexts per pass");
        Assert.True(client.ContextsPerPass > 1);
        foreach (var group in TimeSeriesModels.Cases(name).GroupBy(c => (c.Horizon, string.Join(",", c.Levels))))
        {
            var cases = group.ToArray();
            var options = new TimeSeriesForecastOptions { Horizon = cases[0].Horizon, QuantileLevels = cases[0].Levels, SampleCount = 3, TopK = 1 };
            var forecasts = await forecaster.ForecastSeriesBatchAsync([.. cases.Select(c => (ReadOnlyMemory<float>)c.History)], options, TestContext.Current.CancellationToken);
            for (int i = 0; i < cases.Length; i++)
            {
                double error = TimeSeriesModels.RelativeError(forecasts[i].Quantiles, cases[i].Quantiles);
                TestContext.Current.TestOutputHelper?.WriteLine($"{cases[i].Name}: error {error:E2} (of the forecast's range)");
                Assert.True(error < 1e-4, $"{cases[i].Name}: error {error:E2}");
            }
        }
    }

    [Fact]
    public async Task Batched_and_one_by_one_sampling_draw_the_same_distribution()
    {
        // 256 paths drawn in batched passes against 256 drawn one path per pass (other seeds): per step, the two-sample Kolmogorov-Smirnov
        // statistic stays below its critical value at the 1e-4 level, c(a) * sqrt(2 / n) = 2.23 * 0.088 ~ 0.2 (12 steps: 1.2e-3 overall). The same
        // statistic must tell temperature 0.15 apart, so the test has power.
        string name = "chronos-t5-tiny";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu: false), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        var client = Assert.IsType<TokenForecasterClient>(forecaster);
        var history = TimeSeriesModels.Cases(name)[0].History;
        const int Paths = 256;
        const int Horizon = 12;
        var batched = (await client.SamplePathsAsync([history], new TimeSeriesForecastOptions { Horizon = Horizon, SampleCount = Paths, Seed = 1 },
            int.MaxValue, TestContext.Current.CancellationToken))[0];
        var single = (await client.SamplePathsAsync([history], new TimeSeriesForecastOptions { Horizon = Horizon, SampleCount = Paths, Seed = 2 },
            1, TestContext.Current.CancellationToken))[0];
        var colder = (await client.SamplePathsAsync([history], new TimeSeriesForecastOptions { Horizon = Horizon, SampleCount = Paths, Seed = 3, Temperature = 0.15f },
            int.MaxValue, TestContext.Current.CancellationToken))[0];
        double worst = 0;
        double power = 0;
        for (int t = 0; t < Horizon; t++)
        {
            double d = KolmogorovSmirnov(Column(batched, t), Column(single, t));
            worst = Math.Max(worst, d);
            power = Math.Max(power, KolmogorovSmirnov(Column(batched, t), Column(colder, t)));
            TestContext.Current.TestOutputHelper?.WriteLine($"step {t}: KS {d:F3}");
        }

        TestContext.Current.TestOutputHelper?.WriteLine($"largest KS {worst:F3}; against temperature 0.15: {power:F3}");
        Assert.True(worst < 0.2, $"KS statistic {worst:F3}");
        Assert.True(power > 0.2, $"the test does not tell temperature 0.15 apart (KS {power:F3})");
    }

    [Fact]
    public async Task Seeded_paths_do_not_depend_on_how_the_lanes_share_passes()
    {
        // Every path draws from its own generator: the same seed gives the same paths in 1-, 7- and full-lane passes, and in a batch with other series.
        string name = "chronos-t5-tiny";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu: false), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        var client = Assert.IsType<TokenForecasterClient>(forecaster);
        var cases = TimeSeriesModels.Cases(name);
        var options = new TimeSeriesForecastOptions { Horizon = 70, SampleCount = 12, Seed = 5 };
        var full = (await client.SamplePathsAsync([cases[0].History], options, int.MaxValue, TestContext.Current.CancellationToken))[0];
        var one = (await client.SamplePathsAsync([cases[0].History], options, 1, TestContext.Current.CancellationToken))[0];
        var seven = (await client.SamplePathsAsync([cases[0].History], options, 7, TestContext.Current.CancellationToken))[0];
        var batch = (await client.SamplePathsAsync([cases[1].History, cases[0].History], options, int.MaxValue, TestContext.Current.CancellationToken))[1];
        foreach (var other in new[] { one, seven, batch })
        {
            int same = 0;
            for (int p = 0; p < full.Length; p++)
            {
                same += full[p].Zip(other[p]).Count(x => x.First == x.Second);
            }

            double fraction = same / (double)(full.Length * full[0].Length);
            TestContext.Current.TestOutputHelper?.WriteLine($"equal steps: {fraction:P2}");
            Assert.True(fraction > 0.95, $"only {fraction:P2} of the steps agree");
        }
    }

    [Theory(Explicit = true)]
    [InlineData("chronos-t5-small", false)]
    [InlineData("chronos-t5-small", true)]
    [InlineData("chronos-t5-base", true)]
    [InlineData("chronos-t5-large", true)]
    public async Task Batched_sampling_speed(string name, bool gpu)
    {
        // Wall time of a default forecast (20 paths, 64 steps) one path per pass and batched, and of 8 series in one ForecastBatchAsync call.
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        var client = Assert.IsType<TokenForecasterClient>(forecaster);
        var cases = TimeSeriesModels.Cases(name);
        var histories = Enumerable.Range(0, 8).Select(i => (ReadOnlyMemory<float>)cases[i % cases.Count].History).ToArray();
        var options = new TimeSeriesForecastOptions { Seed = 1 };
        var token = TestContext.Current.CancellationToken;
        await client.SamplePathsAsync([histories[0]], options, int.MaxValue, token);
        async Task<double> Time(Func<Task> run)
        {
            var best = double.MaxValue;
            for (int r = 0; r < 3; r++)
            {
                var watch = System.Diagnostics.Stopwatch.StartNew();
                await run();
                best = Math.Min(best, watch.Elapsed.TotalMilliseconds);
            }

            return best;
        }

        double one = await Time(() => client.SamplePathsAsync([histories[0]], options, 1, token));
        double batched = await Time(() => client.SamplePathsAsync([histories[0]], options, int.MaxValue, token));
        double serial = await Time(async () =>
        {
            foreach (var history in histories)
            {
                await client.SamplePathsAsync([history], options, int.MaxValue, token);
            }
        });
        double series = await Time(() => client.SamplePathsAsync(histories, options, int.MaxValue, token));
        TestContext.Current.TestOutputHelper?.WriteLine(
            $"{name} {(gpu ? "GPU" : "CPU")} ({client.LanesPerPass} lanes, {client.ContextsPerPass} contexts per pass): one path per pass {one:F0} ms, batched {batched:F0} ms ({one / batched:F1}x); "
            + $"8 series one after another {serial:F0} ms, in one batch {series:F0} ms ({serial / series:F1}x)");
    }

    private static float[] Column(float[][] paths, int step) => [.. paths.Select(p => p[step])];

    // The largest gap between the two empirical distribution functions.
    private static double KolmogorovSmirnov(float[] a, float[] b)
    {
        var x = a.Order().ToArray();
        var y = b.Order().ToArray();
        int i = 0;
        int j = 0;
        double d = 0;
        while (i < x.Length && j < y.Length)
        {
            float v = Math.Min(x[i], y[j]);
            while (i < x.Length && x[i] == v)
            {
                i++;
            }

            while (j < y.Length && y[j] == v)
            {
                j++;
            }

            d = Math.Max(d, Math.Abs((i / (double)x.Length) - (j / (double)y.Length)));
        }

        return d;
    }
}
