using System.Text.Json;

namespace Sharplight.TimeSeries.Tests;

/// <summary>
/// Moirai against uni2ts on the same weights (<c>tools/timeseries-reference/reference_moirai.py</c>): Moirai 2.0's quantile forecasts exactly (Moirai2Forecast), Moirai
/// 1.1's mixture parameters per step exactly and its sampled quantiles statistically (MoiraiForecast at patch size 32; torch's RNG is not reproduced).
/// </summary>
public class MoiraiTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Moirai2_forecasts_match_the_reference(bool gpu)
    {
        const string name = "moirai-2.0-R-small";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        Assert.Equal(1680, forecaster.ContextLength);
        Assert.Equal(64, forecaster.DefaultHorizon);
        Assert.Equal([0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f], forecaster.QuantileLevels);
        const double bound = 1e-4;
        foreach (var expected in TimeSeriesModels.Cases(name))
        {
            var forecast = await forecaster.ForecastSeriesAsync(expected.History, new TimeSeriesForecastOptions { Horizon = expected.Horizon, QuantileLevels = expected.Levels },
                TestContext.Current.CancellationToken);
            Assert.Equal(expected.Levels, forecast.QuantileLevels);
            Assert.Equal(expected.Horizon, forecast.Horizon);
            double error = TimeSeriesModels.RelativeError(forecast.Quantiles, expected.Quantiles);
            double meanError = TimeSeriesModels.RelativeError([forecast.Mean], [expected.Mean]);
            TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name}: quantile error {error:E2}, point error {meanError:E2} (of the forecast's range)");
            Assert.True(error < bound, $"{expected.Name}: quantile error {error:E2}");
            Assert.True(meanError < bound, $"{expected.Name}: point error {meanError:E2}");
        }
    }

    // Several targets and covariates packed as variates (#112; refs/<name>-multivariate.json from reference_moirai.py --multivariate): Moirai2Forecast's
    // quantiles of every target exactly, horizons beyond one pass included (the reference fixes uni2ts' multi-target recursion, see the script).
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Moirai2_multivariate_forecasts_match_the_reference(bool gpu)
    {
        const string name = "moirai-2.0-R-small";
        string multivariate = name + "-multivariate";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(multivariate));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        Assert.True(forecaster.SupportsCovariates);
        foreach (var expected in TimeSeriesModels.MultivariateCases(multivariate))
        {
            var forecast = await forecaster.ForecastAsync(expected.Request, new TimeSeriesForecastOptions { Horizon = expected.Horizon, QuantileLevels = expected.Levels },
                TestContext.Current.CancellationToken);
            Assert.Equal(expected.Quantiles.Length, forecast.Targets.Count);
            for (int d = 0; d < forecast.Targets.Count; d++)
            {
                var target = forecast.Targets[d];
                Assert.Equal(expected.Horizon, target.Horizon);
                double error = TimeSeriesModels.RelativeError(target.Quantiles, expected.Quantiles[d]);
                double meanError = TimeSeriesModels.RelativeError([target.Mean], [expected.Mean[d]]);
                TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name} target {d}: quantile error {error:E2}, point error {meanError:E2} (of the forecast's range)");
                Assert.True(error < 1e-4, $"{expected.Name} target {d}: quantile error {error:E2}");
                Assert.True(meanError < 1e-4, $"{expected.Name} target {d}: point error {meanError:E2}");
            }
        }
    }

    // A request with one target and no covariates is the univariate call; covariates change the forecast.
    [Fact]
    public async Task Moirai2_univariate_requests_take_the_univariate_path_and_covariates_matter()
    {
        const string name = "moirai-2.0-R-small";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu: false), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        var history = TimeSeriesModels.Cases(name)[0].History;
        var options = new TimeSeriesForecastOptions { Horizon = 40 };
        var single = await forecaster.ForecastSeriesAsync(history, options, TestContext.Current.CancellationToken);
        var request = await forecaster.ForecastAsync(TimeSeriesForecastRequest.Univariate(history), options, TestContext.Current.CancellationToken);
        Assert.Equal(single.Quantiles, request.Targets[0].Quantiles);
        var covariate = new TimeSeriesCovariate { Name = "ramp", History = Enumerable.Range(0, history.Length).Select(i => (float)Math.Sin(i * 0.3)).ToArray() };
        var withCovariate = await forecaster.ForecastAsync(new TimeSeriesForecastRequest { Targets = [history], Covariates = [covariate] }, options,
            TestContext.Current.CancellationToken);
        Assert.NotEqual(single.Quantiles[4], withCovariate.Targets[0].Quantiles[4]);
        await Assert.ThrowsAsync<ArgumentException>(() => forecaster.ForecastAsync(new TimeSeriesForecastRequest { Targets = [history, history[..^1]] }, options,
            TestContext.Current.CancellationToken));
    }

    [Theory]
    [InlineData("moirai-1.1-R-small", false)]
    [InlineData("moirai-1.1-R-small", true)]
    [InlineData("moirai-1.1-R-base", false)]
    [InlineData("moirai-1.1-R-large", false)]
    public async Task Moirai1_distribution_matches_the_reference(string name, bool gpu)
    {
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        Assert.Equal(1000, forecaster.ContextLength);
        var client = Assert.IsType<MaskedEncoderForecasterClient>(forecaster);
        Assert.Equal([8, 16, 32, 64, 128], client.PatchSizes);
        using var document = JsonDocument.Parse(File.ReadAllText(TimeSeriesModels.Reference(name)));
        var cases = TimeSeriesModels.Cases(name);
        int index = 0;
        foreach (var c in document.RootElement.GetProperty("cases").EnumerateArray())
        {
            var expected = cases[index++];
            var (loc, scale, parameters) = await client.DistributionAsync(expected.History, expected.Horizon, c.GetProperty("patch_size").GetInt32());
            Assert.Equal(c.GetProperty("loc").GetDouble(), loc, 1e-5 * Math.Max(1, Math.Abs(loc)));
            Assert.Equal(c.GetProperty("scale").GetDouble(), scale, 1e-5 * Math.Max(1, scale));
            var (worst, worstName) = ParameterError(c.GetProperty("params"), parameters, expected.Horizon);
            TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name}: largest parameter error {worst:E2} ({worstName})");
            Assert.True(worst < 1e-3, $"{expected.Name}: parameter error {worst:E2} ({worstName})");
        }
    }

    // uni2ts' patch_size="auto": the validation loss of every patch size on the history's last 1000 + horizon steps, the same choice, then that size's
    // distribution (refs/<name>-auto.json from reference_moirai.py --auto).
    [Theory]
    [InlineData("moirai-1.1-R-small", false)]
    [InlineData("moirai-1.1-R-small", true)]
    [InlineData("moirai-1.1-R-base", false)]
    public async Task Moirai1_auto_patch_size_matches_the_reference(string name, bool gpu)
    {
        string auto = name + "-auto";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(auto));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        var client = Assert.IsType<MaskedEncoderForecasterClient>(forecaster);
        using var document = JsonDocument.Parse(File.ReadAllText(TimeSeriesModels.Reference(auto)));
        var cases = TimeSeriesModels.Cases(auto);
        int index = 0;
        foreach (var c in document.RootElement.GetProperty("cases").EnumerateArray())
        {
            var expected = cases[index++];
            var expectedLosses = c.GetProperty("val_loss").EnumerateArray().Select(v => v.GetDouble()).ToArray();
            var (losses, patchSize) = await client.ValidationLossesAsync(expected.History, expected.Horizon);
            double lossError = losses.Zip(expectedLosses, (a, b) => Math.Abs(a - b) / Math.Max(1, Math.Abs(b))).Max();
            TestContext.Current.TestOutputHelper?.WriteLine(
                $"{expected.Name}: patch size {patchSize} (reference {c.GetProperty("patch_size").GetInt32()}), largest validation loss error {lossError:E2}");
            Assert.True(lossError < 1e-4, $"{expected.Name}: validation loss error {lossError:E2}");
            Assert.Equal(c.GetProperty("patch_size").GetInt32(), patchSize);
            var (loc, scale, parameters) = await client.DistributionAsync(expected.History, expected.Horizon, TimeSeriesForecastOptions.AutoPatchSize);
            Assert.Equal(c.GetProperty("loc").GetDouble(), loc, 1e-5 * Math.Max(1, Math.Abs(loc)));
            Assert.Equal(c.GetProperty("scale").GetDouble(), scale, 1e-5 * Math.Max(1, scale));
            var (worst, worstName) = ParameterError(c.GetProperty("params"), parameters, expected.Horizon);
            Assert.True(worst < 1e-3, $"{expected.Name}: parameter error {worst:E2} ({worstName})");
        }

        var options = new TimeSeriesForecastOptions { Horizon = 24, SampleCount = 20, Seed = 1, PatchSize = TimeSeriesForecastOptions.AutoPatchSize };
        var forecast = await forecaster.ForecastSeriesAsync(cases[0].History, options, TestContext.Current.CancellationToken);
        Assert.Equal(24, forecast.Horizon);
    }

    // Moirai-MoE, decoder-only: the distribution of every forecast patch after the context and a fixed fed path (the reference's Student-t locations),
    // compared per pass (scaler and mixture parameters of the patch's 16 steps).
    [Theory]
    [InlineData("moirai-moe-1.0-R-small", false)]
    [InlineData("moirai-moe-1.0-R-small", true)]
    [InlineData("moirai-moe-1.0-R-base", false)]
    public async Task MoiraiMoe_step_distributions_match_the_reference(string name, bool gpu)
    {
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        Assert.Equal(1000, forecaster.ContextLength);
        var client = Assert.IsType<MixtureDecoderForecasterClient>(forecaster);
        using var document = JsonDocument.Parse(File.ReadAllText(TimeSeriesModels.Reference(name)));
        var cases = TimeSeriesModels.Cases(name);
        int index = 0;
        foreach (var c in document.RootElement.GetProperty("cases").EnumerateArray())
        {
            var expected = cases[index++];
            var fed = new List<float>();
            double worst = 0;
            string worstName = "";
            foreach (var step in c.GetProperty("steps").EnumerateArray())
            {
                var (loc, scale, parameters) = await client.StepDistributionAsync(expected.History, [.. fed]);
                Assert.Equal(step.GetProperty("loc").GetDouble(), loc, 1e-5 * Math.Max(1, Math.Abs(loc)));
                Assert.Equal(step.GetProperty("scale").GetDouble(), scale, 1e-5 * Math.Max(1, scale));
                var (error, where) = ParameterError(step.GetProperty("params"), parameters, parameters.Length);
                if (error > worst)
                {
                    worst = error;
                    worstName = $"{where} of patch {fed.Count / 16}";
                }

                fed.AddRange(step.GetProperty("feed").EnumerateArray().Select(v => v.GetSingle()));
            }

            TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name}: largest parameter error {worst:E2} ({worstName})");
            Assert.True(worst < 1e-3, $"{expected.Name}: parameter error {worst:E2} ({worstName})");
        }
    }

    // The sampled forecast in probability space as for Moirai 1.1, with 4000 reference paths (refs: MOE_SAMPLES) against 8000 seeded ones: the bracket
    // l ± 0.04 is about five standard errors of the level difference, sqrt(0.25 / 4000 + 0.25 / 8000).
    [Theory]
    [InlineData("moirai-moe-1.0-R-small")]
    public async Task MoiraiMoe_sampled_quantiles_match_the_reference_statistically(string name)
    {
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu: false), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        const float delta = 0.04f;
        int outside = 0;
        int total = 0;
        foreach (var expected in TimeSeriesModels.Cases(name))
        {
            float[] bracket = [.. expected.Levels.SelectMany(l => new[] { Math.Max(0.001f, l - delta), Math.Min(0.999f, l + delta) })];
            var forecast = await forecaster.ForecastSeriesAsync(expected.History,
                new TimeSeriesForecastOptions { Horizon = expected.Horizon, QuantileLevels = bracket, SampleCount = 8000, Seed = 5 },
                TestContext.Current.CancellationToken);
            int caseOutside = 0;
            for (int l = 0; l < expected.Levels.Length; l++)
            {
                var low = forecast.Quantiles[2 * l];
                var high = forecast.Quantiles[(2 * l) + 1];
                for (int t = 0; t < expected.Horizon; t++)
                {
                    float value = expected.Quantiles[l][t];
                    float slack = 1e-5f * Math.Max(1f, Math.Abs(value));
                    total++;
                    if (value < low[t] - slack || value > high[t] + slack)
                    {
                        caseOutside++;
                        TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name}: level {expected.Levels[l]} step {t}: {value} not in [{low[t]}, {high[t]}]");
                    }
                }
            }

            TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name}: {caseOutside} of {expected.Levels.Length * expected.Horizon} reference quantiles outside the bracket");
            outside += caseOutside;
        }

        Assert.Equal(0, outside);
    }

    [Fact]
    public void Mixture_log_density_follows_the_component_distributions()
    {
        Assert.Equal(0, MixtureDistribution.LogGamma(1), 1e-14);
        Assert.Equal(Math.Log(24), MixtureDistribution.LogGamma(5), 1e-13);
        Assert.Equal(0.5 * Math.Log(Math.PI), MixtureDistribution.LogGamma(0.5), 1e-13);
        Assert.Equal(Math.Log(Math.Sqrt(Math.PI) * 4 / 3), MixtureDistribution.LogGamma(-1.5), 1e-12);
        var mixture = new MixtureDistribution("student_t,normal_fixed:0.5,negative_binomial,log_normal");
        // Mapped layout: 4 weights, student_t (df, loc, scale), normal_fixed (loc), negative_binomial (total_count, logits), log_normal (loc, scale).
        double[] Only(int component, params double[] parameters)
        {
            var mapped = new double[mixture.Columns];
            mapped[component] = 1;
            parameters.CopyTo(mapped, mixture.Offset(component));
            return mapped;
        }

        // Student-t with df 1 is the Cauchy distribution.
        Assert.Equal(-Math.Log(Math.PI * 2 * (1 + 0.25)), mixture.LogProb(Only(0, 1, 1, 2), 2), 1e-12);
        Assert.Equal(-Math.Log(0.5 * Math.Sqrt(2 * Math.PI)) - 2, mixture.LogProb(Only(1, 0), 1), 1e-12);
        // Negative binomial with total count 1 is geometric: P(k) = (1 − p) p^k with p = sigmoid(logits); 0 below 0.
        double probability = 1 / (1 + Math.Exp(-0.3));
        double[] negativeBinomial = Only(2, 1, 0.3);
        Assert.Equal(Math.Log((1 - probability) * Math.Pow(probability, 3)), mixture.LogProb(negativeBinomial, 3), 1e-12);
        Assert.Equal(double.NegativeInfinity, mixture.LogProb(negativeBinomial, -1));
        Assert.Equal(-1.5 - Math.Log(Math.Sqrt(2 * Math.PI)), mixture.LogProb(Only(3, 0, 1), Math.E), 1e-12);
        // Two components: the weighted sum of the densities; the log-normal's support does not cover 0.
        var both = Only(1, 0);
        both[1] = 0.25;
        both[3] = 0.75;
        both[mixture.Offset(3)] = 0;
        both[mixture.Offset(3) + 1] = 1;
        double normalAtOne = -Math.Log(0.5 * Math.Sqrt(2 * Math.PI)) - 2;
        double logNormalAtOne = -Math.Log(Math.Sqrt(2 * Math.PI));
        Assert.Equal(Math.Log((0.25 * Math.Exp(normalAtOne)) + (0.75 * Math.Exp(logNormalAtOne))), mixture.LogProb(both, 1), 1e-12);
        Assert.Equal(Math.Log(0.25) - Math.Log(0.5 * Math.Sqrt(2 * Math.PI)), mixture.LogProb(both, 0), 1e-12);
    }

    // In probability space, so heavy tails do not matter: the reference's empirical quantile at level l (20000 torch samples) lies between this forecast's
    // quantiles at l ± 0.025 (20000 seeded samples; about five standard errors of the difference of two sample quantiles' levels, sqrt(2 · 0.25 / 20000)).
    [Theory]
    [InlineData("moirai-1.1-R-small")]
    public async Task Moirai1_sampled_quantiles_match_the_reference_statistically(string name)
    {
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu: false), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        Assert.Equal(64, forecaster.DefaultHorizon);
        const float delta = 0.025f;
        foreach (var expected in TimeSeriesModels.Cases(name))
        {
            float[] bracket = [.. expected.Levels.SelectMany(l => new[] { l - delta, l + delta })];
            var forecast = await forecaster.ForecastSeriesAsync(expected.History,
                new TimeSeriesForecastOptions { Horizon = expected.Horizon, QuantileLevels = bracket, SampleCount = 20000, Seed = 5 },
                TestContext.Current.CancellationToken);
            int outside = 0;
            for (int l = 0; l < expected.Levels.Length; l++)
            {
                var low = forecast.Quantiles[2 * l];
                var high = forecast.Quantiles[(2 * l) + 1];
                for (int t = 0; t < expected.Horizon; t++)
                {
                    float value = expected.Quantiles[l][t];
                    float slack = 1e-5f * Math.Max(1f, Math.Abs(value));
                    if (value < low[t] - slack || value > high[t] + slack)
                    {
                        outside++;
                        TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name}: level {expected.Levels[l]} step {t}: {value} not in [{low[t]}, {high[t]}]");
                    }
                }
            }

            TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name}: {outside} of {expected.Levels.Length * expected.Horizon} reference quantiles outside the bracket");
            Assert.Equal(0, outside);
        }
    }

    // Moirai-MoE on several targets and covariates (#218; refs/<name>-multivariate.json from reference_moirai.py --multivariate): per forecast patch the
    // distribution of every target's next patch after a fixed fed path (every target fed its Student-t locations), as MoiraiMoe_step_distributions_match_the_reference.
    [Theory]
    [InlineData("moirai-moe-1.0-R-small", false)]
    [InlineData("moirai-moe-1.0-R-small", true)]
    [InlineData("moirai-moe-1.0-R-base", false)]
    public async Task MoiraiMoe_multivariate_step_distributions_match_the_reference(string name, bool gpu)
    {
        string multivariate = name + "-multivariate";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(multivariate));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        Assert.True(forecaster.SupportsCovariates);
        var client = Assert.IsType<MixtureDecoderForecasterClient>(forecaster);
        using var document = JsonDocument.Parse(File.ReadAllText(TimeSeriesModels.Reference(multivariate)));
        var cases = TimeSeriesModels.MultivariateCases(multivariate);
        int index = 0;
        foreach (var c in document.RootElement.GetProperty("cases").EnumerateArray())
        {
            var expected = cases[index++];
            var steps = c.GetProperty("forecasts").EnumerateArray().Select(f => f.GetProperty("steps").EnumerateArray().ToArray()).ToArray();
            int targets = steps.Length;
            var fed = Enumerable.Range(0, targets).Select(_ => new List<float>()).ToArray();
            double worst = 0;
            string worstName = "";
            for (int j = 0; j < steps[0].Length; j++)
            {
                var distributions = await client.StepDistributionAsync(expected.Request, expected.Horizon, [.. fed.Select(f => f.ToArray())]);
                Assert.Equal(targets, distributions.Length);
                for (int d = 0; d < targets; d++)
                {
                    var step = steps[d][j];
                    var (loc, scale, parameters) = distributions[d];
                    Assert.Equal(step.GetProperty("loc").GetDouble(), loc, 1e-5 * Math.Max(1, Math.Abs(loc)));
                    Assert.Equal(step.GetProperty("scale").GetDouble(), scale, 1e-5 * Math.Max(1, scale));
                    var (error, where) = ParameterError(step.GetProperty("params"), parameters, parameters.Length);
                    if (error > worst)
                    {
                        worst = error;
                        worstName = $"{where} of target {d} patch {j}";
                    }

                    fed[d].AddRange(step.GetProperty("feed").EnumerateArray().Select(v => v.GetSingle()));
                }
            }

            TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name}: largest parameter error {worst:E2} ({worstName})");
            Assert.True(worst < 1e-3, $"{expected.Name}: parameter error {worst:E2} ({worstName})");
        }
    }

    // The sampled multivariate Moirai-MoE forecast in probability space, as MoiraiMoe_sampled_quantiles_match_the_reference_statistically.
    [Theory]
    [InlineData("moirai-moe-1.0-R-small")]
    public async Task MoiraiMoe_multivariate_sampled_quantiles_match_the_reference_statistically(string name)
    {
        string multivariate = name + "-multivariate";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(multivariate));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu: false), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        const float delta = 0.04f;
        int outside = 0;
        foreach (var expected in TimeSeriesModels.MultivariateCases(multivariate))
        {
            float[] bracket = [.. expected.Levels.SelectMany(l => new[] { Math.Max(0.001f, l - delta), Math.Min(0.999f, l + delta) })];
            var forecast = await forecaster.ForecastAsync(expected.Request,
                new TimeSeriesForecastOptions { Horizon = expected.Horizon, QuantileLevels = bracket, SampleCount = 8000, Seed = 5 },
                TestContext.Current.CancellationToken);
            Assert.Equal(expected.Quantiles.Length, forecast.Targets.Count);
            int caseOutside = 0;
            for (int d = 0; d < forecast.Targets.Count; d++)
            {
                for (int l = 0; l < expected.Levels.Length; l++)
                {
                    var low = forecast.Targets[d].Quantiles[2 * l];
                    var high = forecast.Targets[d].Quantiles[(2 * l) + 1];
                    for (int t = 0; t < expected.Horizon; t++)
                    {
                        float value = expected.Quantiles[d][l][t];
                        float slack = 1e-5f * Math.Max(1f, Math.Abs(value));
                        if (value < low[t] - slack || value > high[t] + slack)
                        {
                            caseOutside++;
                            TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name} target {d}: level {expected.Levels[l]} step {t}: {value} not in [{low[t]}, {high[t]}]");
                        }
                    }
                }
            }

            TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name}: {caseOutside} reference quantiles outside the bracket");
            outside += caseOutside;
        }

        Assert.Equal(0, outside);
    }

    // The automatic patch size on multivariate requests (#218; refs/<name>-auto-multivariate.json from reference_moirai.py --auto --multivariate): the
    // validation loss of every patch size (SampleNLLLoss over all targets), the chosen size and its distribution of every target.
    [Theory]
    [InlineData("moirai-1.1-R-small", false)]
    [InlineData("moirai-1.1-R-small", true)]
    public async Task Moirai1_multivariate_auto_patch_size_matches_the_reference(string name, bool gpu)
    {
        string auto = name + "-auto-multivariate";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(auto));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        var client = Assert.IsType<MaskedEncoderForecasterClient>(forecaster);
        using var document = JsonDocument.Parse(File.ReadAllText(TimeSeriesModels.Reference(auto)));
        var cases = TimeSeriesModels.MultivariateCases(auto);
        int index = 0;
        foreach (var c in document.RootElement.GetProperty("cases").EnumerateArray())
        {
            var expected = cases[index++];
            var expectedLosses = c.GetProperty("val_loss").EnumerateArray().Select(v => v.GetDouble()).ToArray();
            var (losses, patchSize) = await client.ValidationLossesAsync(expected.Request, expected.Horizon);
            double lossError = losses.Zip(expectedLosses, (a, b) => Math.Abs(a - b) / Math.Max(1, Math.Abs(b))).Max();
            TestContext.Current.TestOutputHelper?.WriteLine(
                $"{expected.Name}: patch size {patchSize} (reference {c.GetProperty("patch_size").GetInt32()}), largest validation loss error {lossError:E2}");
            Assert.True(lossError < 1e-4, $"{expected.Name}: validation loss error {lossError:E2}");
            Assert.Equal(c.GetProperty("patch_size").GetInt32(), patchSize);
            var distributions = await client.DistributionAsync(expected.Request, expected.Horizon, TimeSeriesForecastOptions.AutoPatchSize);
            var targets = c.GetProperty("distributions").EnumerateArray().ToArray();
            Assert.Equal(targets.Length, distributions.Length);
            for (int d = 0; d < targets.Length; d++)
            {
                var (loc, scale, parameters) = distributions[d];
                Assert.Equal(targets[d].GetProperty("loc").GetDouble(), loc, 1e-5 * Math.Max(1, Math.Abs(loc)));
                Assert.Equal(targets[d].GetProperty("scale").GetDouble(), scale, 1e-5 * Math.Max(1, scale));
                var (worst, worstName) = ParameterError(targets[d].GetProperty("params"), parameters, expected.Horizon);
                Assert.True(worst < 1e-3, $"{expected.Name} target {d}: parameter error {worst:E2} ({worstName})");
            }
        }

        var options = new TimeSeriesForecastOptions { Horizon = cases[0].Horizon, SampleCount = 20, Seed = 1, PatchSize = TimeSeriesForecastOptions.AutoPatchSize };
        var forecast = await forecaster.ForecastAsync(cases[0].Request, options, TestContext.Current.CancellationToken);
        Assert.Equal(cases[0].Request.Targets.Count, forecast.Targets.Count);
        // The validation holds the horizon out: a history no longer than the horizon is refused.
        var request = cases[0].Request;
        await Assert.ThrowsAsync<ArgumentException>(() => forecaster.ForecastAsync(request,
            options with { Horizon = request.Targets[0].Length }, TestContext.Current.CancellationToken));
    }

    // Several targets and covariates packed as variates of one pass (#112; refs/<name>-multivariate.json from reference_moirai.py --multivariate): per
    // target the scaler and the mixture parameters of every step against MoiraiForecast._get_distr at patch size 32.
    [Theory]
    [InlineData("moirai-1.1-R-small", false)]
    [InlineData("moirai-1.1-R-small", true)]
    public async Task Moirai1_multivariate_distributions_match_the_reference(string name, bool gpu)
    {
        string multivariate = name + "-multivariate";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(multivariate));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        Assert.True(forecaster.SupportsCovariates);
        var client = Assert.IsType<MaskedEncoderForecasterClient>(forecaster);
        using var document = JsonDocument.Parse(File.ReadAllText(TimeSeriesModels.Reference(multivariate)));
        var cases = TimeSeriesModels.MultivariateCases(multivariate);
        int index = 0;
        foreach (var c in document.RootElement.GetProperty("cases").EnumerateArray())
        {
            var expected = cases[index++];
            var distributions = await client.DistributionAsync(expected.Request, expected.Horizon, 32);
            var forecasts = c.GetProperty("forecasts").EnumerateArray().ToArray();
            Assert.Equal(forecasts.Length, distributions.Length);
            for (int d = 0; d < forecasts.Length; d++)
            {
                var (loc, scale, parameters) = distributions[d];
                Assert.Equal(forecasts[d].GetProperty("loc").GetDouble(), loc, 1e-5 * Math.Max(1, Math.Abs(loc)));
                Assert.Equal(forecasts[d].GetProperty("scale").GetDouble(), scale, 1e-5 * Math.Max(1, scale));
                var (worst, worstName) = ParameterError(forecasts[d].GetProperty("params"), parameters, expected.Horizon);
                TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name} target {d}: largest parameter error {worst:E2} ({worstName})");
                Assert.True(worst < 1e-3, $"{expected.Name} target {d}: parameter error {worst:E2} ({worstName})");
            }
        }
    }

    // The sampled multivariate forecast in probability space, as Moirai1_sampled_quantiles_match_the_reference_statistically.
    [Theory]
    [InlineData("moirai-1.1-R-small")]
    public async Task Moirai1_multivariate_sampled_quantiles_match_the_reference_statistically(string name)
    {
        string multivariate = name + "-multivariate";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(multivariate));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu: false), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        const float delta = 0.025f;
        foreach (var expected in TimeSeriesModels.MultivariateCases(multivariate))
        {
            float[] bracket = [.. expected.Levels.SelectMany(l => new[] { l - delta, l + delta })];
            var forecast = await forecaster.ForecastAsync(expected.Request,
                new TimeSeriesForecastOptions { Horizon = expected.Horizon, QuantileLevels = bracket, SampleCount = 20000, Seed = 5, PatchSize = 32 },
                TestContext.Current.CancellationToken);
            Assert.Equal(expected.Quantiles.Length, forecast.Targets.Count);
            int outside = 0;
            for (int d = 0; d < forecast.Targets.Count; d++)
            {
                for (int l = 0; l < expected.Levels.Length; l++)
                {
                    var low = forecast.Targets[d].Quantiles[2 * l];
                    var high = forecast.Targets[d].Quantiles[(2 * l) + 1];
                    for (int t = 0; t < expected.Horizon; t++)
                    {
                        float value = expected.Quantiles[d][l][t];
                        float slack = 1e-5f * Math.Max(1f, Math.Abs(value));
                        if (value < low[t] - slack || value > high[t] + slack)
                        {
                            outside++;
                            TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name} target {d}: level {expected.Levels[l]} step {t}: {value} not in [{low[t]}, {high[t]}]");
                        }
                    }
                }
            }

            TestContext.Current.TestOutputHelper?.WriteLine($"{expected.Name}: {outside} reference quantiles outside the bracket");
            Assert.Equal(0, outside);
        }
    }

    [Fact]
    public async Task Moirai1_seeded_forecasts_repeat_and_patch_sizes_are_checked()
    {
        const string name = "moirai-1.1-R-small";
        TimeSeriesModels.Require(TimeSeriesModels.Model(name), TimeSeriesModels.Reference(name));
        using var model = TimeSeriesModels.Load(TimeSeriesModels.Open(gpu: false), TimeSeriesModels.Model(name));
        using var forecaster = TimeSeriesModels.Client<ITimeSeriesForecaster>(model);
        var history = TimeSeriesModels.Cases(name)[0].History;
        var options = new TimeSeriesForecastOptions { Horizon = 40, SampleCount = 50, Seed = 3, PatchSize = 16 };
        var a = await forecaster.ForecastSeriesAsync(history, options, TestContext.Current.CancellationToken);
        var b = await forecaster.ForecastSeriesAsync(history, options, TestContext.Current.CancellationToken);
        Assert.Equal(a.Quantiles, b.Quantiles);
        Assert.Equal(a.Mean, b.Mean);
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => forecaster.ForecastSeriesAsync(history, options with { PatchSize = 12 }, TestContext.Current.CancellationToken));
    }

    private static (double Worst, string Name) ParameterError(JsonElement p, double[][] parameters, int horizon)
    {
        var reference = new List<(string Name, double[] Values, int Column)>
        {
            ("student_t.df", Values(p, "student_t", "df"), 4), ("student_t.loc", Values(p, "student_t", "loc"), 5),
            ("student_t.scale", Values(p, "student_t", "scale"), 6), ("normal.loc", Values(p, "normal", "loc"), 7),
            ("negative_binomial.total_count", Values(p, "negative_binomial", "total_count"), 8),
            ("negative_binomial.logits", Values(p, "negative_binomial", "logits"), 9), ("log_normal.loc", Values(p, "log_normal", "loc"), 10),
            ("log_normal.scale", Values(p, "log_normal", "scale"), 11),
        };
        var weights = p.GetProperty("weights").EnumerateArray().Select(row => row.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray();
        for (int k = 0; k < 4; k++)
        {
            reference.Add(($"weights[{k}]", [.. weights.Select(row => row[k])], k));
        }

        double worst = 0;
        string worstName = "";
        foreach (var (parameter, values, column) in reference)
        {
            for (int t = 0; t < horizon; t++)
            {
                double error = Math.Abs(parameters[t][column] - values[t]) / Math.Max(1, Math.Abs(values[t]));
                if (error > worst)
                {
                    worst = error;
                    worstName = $"{parameter} at step {t}";
                }
            }
        }

        return (worst, worstName);
    }

    [Fact]
    public void Time_ids_and_scaling_follow_uni2ts()
    {
        float n = float.NaN;
        var (values, observed) = MoiraiPatches.Pad([n, n, n, 1, 2, n, 4, 5, 6], 2);   // 10 values: one padding value, then the context
        Assert.Equal([0, 0, 0, 0, 1, 2, 0, 4, 5, 6], values);
        Assert.Equal([0, 0, 0, 1, 2], MoiraiPatches.TimeIds(observed, 2));
        var (loc, scale) = MoiraiPatches.Scale(values, observed);
        Assert.Equal(3.6f, loc, 1e-6f);
        Assert.Equal((float)Math.Sqrt((((2.6 * 2.6) + (1.6 * 1.6) + (0.4 * 0.4) + (1.4 * 1.4) + (2.4 * 2.4)) / 4) + 1e-5), scale, 1e-6f);
        Assert.Equal((float)Math.Sqrt(1e-5), MoiraiPatches.Scale([7f], [true]).Scale, 1e-9f);
    }

    [Fact]
    public void Mixture_samples_follow_the_component_distributions()
    {
        var mixture = new MixtureDistribution("student_t,normal_fixed:0.001,negative_binomial,log_normal");
        var sampler = new VariateSampler(new Random(1));
        // Raw parameters: logits selecting one component at a time, then the components' raw parameters.
        double Mean(int component, float[] raw)
        {
            var logits = new float[4];
            Array.Fill(logits, -50f);
            logits[component] = 50f;
            var mapped = mixture.Map([.. logits, .. raw]);
            double sum = 0;
            for (int i = 0; i < 200000; i++)
            {
                sum += mixture.Sample(mapped, sampler);
            }

            return sum / 200000;
        }

        float[] parameters = [3f, 1.5f, 0f, 2f, 3f, 0.5f, 0.2f, -0.5f];
        double softplus(double x) => Math.Log(1 + Math.Exp(x));
        Assert.Equal(1.5, Mean(0, parameters), 0.02);                                         // Student-t: its loc (df > 2)
        Assert.Equal(2.0, Mean(1, parameters), 0.01);                                         // normal with the fixed scale
        Assert.Equal(softplus(3) * Math.Exp(0.5), Mean(2, parameters), 0.05);                 // negative binomial: r · exp(logits)
        double sigma = softplus(-0.5);
        Assert.Equal(Math.Exp(0.2 + (sigma * sigma / 2)), Mean(3, parameters), 0.02);        // log-normal
        Assert.Equal(25.0, Enumerable.Range(0, 100000).Average(_ => sampler.Poisson(25)), 0.1);
        Assert.Equal(0.3, Enumerable.Range(0, 100000).Average(_ => sampler.Gamma(0.3)), 0.01);
    }

    private static double[] Values(JsonElement p, string component, string parameter)
        => [.. p.GetProperty(component).GetProperty(parameter).EnumerateArray().Select(v => v.GetDouble())];
}
