namespace Sharplight.ImageGeneration;

/// <summary>
/// The CogVideoX schedulers, step by step as diffusers' <c>CogVideoXDDIMScheduler</c> (deterministic DDIM, the pipelines' default) and
/// <c>CogVideoXDPMScheduler</c> (stochastic second-order DPM-Solver, recommended for CogVideoX-5B): integer timesteps of the schedule's
/// spacing (CogVideoX: <c>trailing</c>), ᾱ with the SNR shift and the zero-terminal-SNR rescale computed in double precision as diffusers
/// does, previous timestep t − train / steps (the final alpha after the last step). The update is written in the ᾱ form that stays finite at
/// the zero-SNR first timestep.
/// </summary>
internal sealed class CogVideoXSampler : DiffusionSampler
{
    private readonly int[] _timesteps;
    private readonly float[] _timestepValues;
    private readonly double[] _alphas;
    private readonly double _finalAlpha;
    private readonly int _stride;
    private readonly bool _dpm;
    private float[]? _previousOriginal;

    /// <summary>Prepares a run.</summary>
    /// <param name="schedule">The model's noise schedule.</param>
    /// <param name="steps">Denoising steps.</param>
    /// <param name="dpm">The DPM-Solver form instead of DDIM.</param>
    public CogVideoXSampler(NoiseSchedule schedule, int steps, bool dpm)
        : base(schedule)
    {
        if (steps > schedule.TrainSteps)
        {
            throw new ArgumentOutOfRangeException(nameof(steps), $"At most {schedule.TrainSteps} steps.");
        }

        _dpm = dpm;
        _timesteps = IntegerTimesteps(steps, "leading");
        _timestepValues = [.. _timesteps.Select(t => (float)t)];
        _stride = schedule.TrainSteps / steps;
        _alphas = AlphasCumulativeDouble(schedule);
        _finalAlpha = (schedule.SetAlphaToOne ?? true) ? 1.0 : _alphas[0];
    }

    /// <inheritdoc/>
    public override IReadOnlyList<float> Timesteps => _timestepValues;

    /// <inheritdoc/>
    public override float InitialNoiseScale => 1f;

    /// <inheritdoc/>
    public override float ModelInputScale(int index) => 1f;

    /// <inheritdoc/>
    public override void Step(int index, ReadOnlySpan<float> prediction, Span<float> sample, Func<float[]> noise)
    {
        int t = _timesteps[index];
        int previous = t - _stride;
        double alpha = _alphas[t];
        double alphaPrevious = previous >= 0 ? _alphas[previous] : _finalAlpha;
        var original = Original(prediction, sample, alpha);
        if (!_dpm)
        {
            // prev = a_t x + b_t x̂₀, a_t = √((1 − ᾱ_prev) / (1 − ᾱ_t)), b_t = √ᾱ_prev − √ᾱ_t a_t.
            double a = Math.Sqrt((1 - alphaPrevious) / (1 - alpha));
            double b = Math.Sqrt(alphaPrevious) - Math.Sqrt(alpha) * a;
            for (int i = 0; i < sample.Length; i++)
            {
                sample[i] = (float)(a * sample[i] + b * original[i]);
            }
        }
        else
        {
            StepDpm(index, alpha, alphaPrevious, previous, original, sample, noise);
        }

        PredictedOriginal = original;
    }

    /// <summary>
    /// <c>CogVideoXDPMScheduler.step</c>: λ = log √(ᾱ / (1 − ᾱ)), h = λ_prev − λ_t; x ← √((1 − ᾱ_prev) / (1 − ᾱ_t)) e^(−h) x −
    /// (e^(−2h) − 1) √ᾱ_prev D + √(1 − ᾱ_prev) √(1 − e^(−2h)) ε with D = x̂₀ for the first step and the last (previous timestep &lt; 0),
    /// else D = (1 + 1/(2r)) x̂₀ − 1/(2r) x̂₀,prev with r = h_last / h. Infinite λ at the zero-SNR first timestep resolve as in IEEE
    /// arithmetic (the reference's float64 tensors).
    /// </summary>
    private void StepDpm(int index, double alpha, double alphaPrevious, int previous, float[] original, Span<float> sample, Func<float[]> noise)
    {
        static double Lambda(double a) => Math.Log(Math.Sqrt(a / (1 - a)));
        double lambda = Lambda(alpha);
        double h = Lambda(alphaPrevious) - lambda;
        double mult1 = Math.Sqrt((1 - alphaPrevious) / (1 - alpha)) * Math.Exp(-h);
        double mult2 = (Math.Exp(-2 * h) - 1) * Math.Sqrt(alphaPrevious);
        double multNoise = Math.Sqrt(1 - alphaPrevious) * Math.Sqrt(1 - Math.Exp(-2 * h));
        var epsilon = multNoise != 0 ? noise() : null;
        if (_previousOriginal is null || previous < 0 || index == 0)
        {
            for (int i = 0; i < sample.Length; i++)
            {
                sample[i] = (float)(mult1 * sample[i] - mult2 * original[i] + (epsilon is null ? 0 : multNoise * epsilon[i]));
            }
        }
        else
        {
            double alphaBack = _alphas[_timesteps[index - 1]];
            double hLast = lambda - Lambda(alphaBack);
            double r = hLast / h;
            double mult3 = 1 + 1 / (2 * r);
            double mult4 = 1 / (2 * r);
            for (int i = 0; i < sample.Length; i++)
            {
                double denoised = mult3 * original[i] - mult4 * _previousOriginal[i];
                sample[i] = (float)(mult1 * sample[i] - mult2 * denoised + (epsilon is null ? 0 : multNoise * epsilon[i]));
            }
        }

        _previousOriginal = original;
    }

    /// <summary>The clean-sample estimate x̂₀ of a prediction at cumulative alpha ᾱ.</summary>
    private float[] Original(ReadOnlySpan<float> prediction, ReadOnlySpan<float> sample, double alpha)
    {
        var original = new float[sample.Length];
        double signal = Math.Sqrt(alpha);
        double noiseLevel = Math.Sqrt(1 - alpha);
        switch (Schedule.PredictionType)
        {
            case "v_prediction":
                for (int i = 0; i < sample.Length; i++)
                {
                    original[i] = (float)(signal * sample[i] - noiseLevel * prediction[i]);
                }

                break;
            case "epsilon":
                for (int i = 0; i < sample.Length; i++)
                {
                    original[i] = (float)((sample[i] - noiseLevel * prediction[i]) / signal);
                }

                break;
            case "sample":
                prediction.CopyTo(original);
                break;
            default:
                throw new NotSupportedException($"Prediction type '{Schedule.PredictionType}' is not supported.");
        }

        return original;
    }

    /// <inheritdoc/>
    public override void AddNoise(ReadOnlySpan<float> original, ReadOnlySpan<float> noise, int index, Span<float> sample)
    {
        double alpha = _alphas[_timesteps[index]];
        double signal = Math.Sqrt(alpha);
        double noiseLevel = Math.Sqrt(1 - alpha);
        for (int i = 0; i < sample.Length; i++)
        {
            sample[i] = (float)(signal * original[i] + noiseLevel * noise[i]);
        }
    }

    /// <summary>ᾱ per training timestep in double precision: betas, cumulative product, SNR shift, zero-terminal-SNR rescale.</summary>
    internal static double[] AlphasCumulativeDouble(NoiseSchedule schedule)
    {
        int n = schedule.TrainSteps;
        var betas = new double[n];
        double Lerp(double first, double last, int t) => n == 1 ? first : first + (last - first) * t / (n - 1);
        for (int t = 0; t < n; t++)
        {
            betas[t] = schedule.BetaSchedule switch
            {
                "linear" => (double)(float)Lerp(schedule.BetaStart, schedule.BetaEnd, t),
                "scaled_linear" => Math.Pow(Lerp(Math.Sqrt(schedule.BetaStart), Math.Sqrt(schedule.BetaEnd), t), 2),
                _ => throw new NotSupportedException($"Beta schedule '{schedule.BetaSchedule}' is not supported by the CogVideoX samplers (linear, scaled_linear)."),
            };
        }

        var alphas = new double[n];
        double product = 1;
        for (int t = 0; t < n; t++)
        {
            product *= 1 - betas[t];
            alphas[t] = product / (schedule.SnrShiftScale + (1 - schedule.SnrShiftScale) * product);
        }

        if (schedule.ZeroTerminalSnr)
        {
            double first = Math.Sqrt(alphas[0]);
            double last = Math.Sqrt(alphas[^1]);
            for (int t = 0; t < n; t++)
            {
                double shifted = (Math.Sqrt(alphas[t]) - last) * first / (first - last);
                alphas[t] = shifted * shifted;
            }
        }

        return alphas;
    }
}
