using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// The noise schedule and default sampler of a diffusion model, translated from a diffusers <c>scheduler_config.json</c> (or the
/// family defaults of a checkpoint without one) into the canonical <c>latent_diffusion.scheduler.*</c> keys, which the adapter puts
/// into the model's <c>scheduler</c> component.
/// </summary>
internal sealed record SchedulerSettings
{
    /// <summary>Training timesteps.</summary>
    public int TrainSteps { get; init; } = 1000;

    /// <summary>First beta.</summary>
    public float BetaStart { get; init; } = 0.00085f;

    /// <summary>Last beta.</summary>
    public float BetaEnd { get; init; } = 0.012f;

    /// <summary>Beta schedule: <c>linear</c>, <c>scaled_linear</c> or <c>squaredcos_cap_v2</c>.</summary>
    public string BetaSchedule { get; init; } = "scaled_linear";

    /// <summary>What the denoiser predicts: <c>epsilon</c>, <c>v_prediction</c> or <c>sample</c>.</summary>
    public string PredictionType { get; init; } = "epsilon";

    /// <summary>
    /// How inference timesteps are spaced (<c>leading</c>, <c>trailing</c> or <c>linspace</c>), or <see langword="null"/> when the
    /// configuration leaves it to each sampler's default.
    /// </summary>
    public string? TimestepSpacing { get; init; }

    /// <summary>Offset added to <c>leading</c> timesteps.</summary>
    public int StepsOffset { get; init; } = 1;

    /// <summary>
    /// Whether DDIM's final step goes to alpha 1 (instead of the first training alpha), or <see langword="null"/> for the sampler's
    /// default (diffusers: DDIM on, PNDM off) when the configuration does not say.
    /// </summary>
    public bool? SetAlphaToOne { get; init; } = false;

    /// <summary>Whether the betas are rescaled to zero terminal SNR.</summary>
    public bool ZeroTerminalSnr { get; init; }

    /// <summary>Whether DDIM clips its clean-sample estimate, or <see langword="null"/> for the sampler's default (clipping on).</summary>
    public bool? ClipSample { get; init; }

    /// <summary>The sampler the model was published with (Sharplight sampler name, e.g. <c>pndm</c>, <c>euler</c>, <c>dpm++2m-karras</c>).</summary>
    public string Sampler { get; init; } = "pndm";

    /// <summary>The default number of denoising steps (distilled models such as SDXL-Turbo need 1 to 4), or <see langword="null"/> for the generic default.</summary>
    public int? DefaultSteps { get; init; }

    /// <summary>The default classifier-free guidance scale (distilled models run unguided: 1 or less), or <see langword="null"/> for the generic default.</summary>
    public float? DefaultGuidance { get; init; }

    /// <summary>The original configuration file's text, kept as an attachment, or <see langword="null"/>.</summary>
    public string? SourceJson { get; init; }

    /// <summary>Writes the keys under <c>{prefix}scheduler.</c>.</summary>
    /// <param name="metadata">The canonical metadata.</param>
    /// <param name="prefix">The architecture prefix (<c>latent_diffusion.</c>).</param>
    public void WriteTo(IDictionary<string, object> metadata, string prefix)
    {
        string p = prefix + "scheduler.";
        metadata[p + "train_steps"] = TrainSteps;
        metadata[p + "beta_start"] = BetaStart;
        metadata[p + "beta_end"] = BetaEnd;
        metadata[p + "beta_schedule"] = BetaSchedule;
        metadata[p + "prediction_type"] = PredictionType;
        if (TimestepSpacing is not null)
        {
            metadata[p + "timestep_spacing"] = TimestepSpacing;
        }

        metadata[p + "steps_offset"] = StepsOffset;
        if (SetAlphaToOne is { } alphaToOne)
        {
            metadata[p + "set_alpha_to_one"] = alphaToOne;
        }

        metadata[p + "zero_terminal_snr"] = ZeroTerminalSnr;
        if (ClipSample is { } clip)
        {
            metadata[p + "clip_sample"] = clip;
        }

        metadata[p + "sampler"] = Sampler;
        if (DefaultSteps is { } steps)
        {
            metadata[p + "default_steps"] = steps;
        }

        if (DefaultGuidance is { } guidance)
        {
            metadata[p + "default_guidance"] = guidance;
        }
        if (SourceJson is not null)
        {
            metadata[p + "source_config"] = SourceJson;
        }
    }

    /// <summary>
    /// The sampling defaults of the adversarially distilled "Turbo" models (SD-Turbo, SDXL-Turbo): their published scheduler
    /// configurations are Euler (ancestral) on trailing timesteps, and the model cards run them unguided in 1 to 4 steps. A folder
    /// is taken for one when its name (or the pipeline's recorded origin) says "turbo" and the scheduler is such an Euler on trailing
    /// timesteps; anything else keeps the generic defaults.
    /// </summary>
    /// <param name="names">The folder name and the pipeline's <c>_name_or_path</c> (null entries are ignored).</param>
    public SchedulerSettings WithDistilledDefaults(params string?[] names)
    {
        bool turbo = names.Any(name => name?.Contains("turbo", StringComparison.OrdinalIgnoreCase) == true);
        if (!turbo || TimestepSpacing != "trailing" || !Sampler.StartsWith("euler", StringComparison.Ordinal) || DefaultSteps is not null)
        {
            return this;
        }

        return this with { DefaultSteps = 4, DefaultGuidance = 0f };
    }

    /// <summary>Reads a diffusers <c>scheduler_config.json</c>.</summary>
    /// <param name="json">The file's text.</param>
    public static SchedulerSettings FromDiffusers(string json)
    {
        using var document = JsonDocument.Parse(json);
        var config = document.RootElement;
        string type = config.String("_class_name", "PNDMScheduler");
        bool karras = config.Bool("use_karras_sigmas", false);
        string sampler = type switch
        {
            "DDIMScheduler" => "ddim",
            "EulerDiscreteScheduler" => "euler",
            "EulerAncestralDiscreteScheduler" => "euler-ancestral",
            "DPMSolverMultistepScheduler" => karras ? "dpm++2m-karras" : "dpm++2m",
            "LCMScheduler" => "lcm",
            _ => "pndm",
        };
        return new SchedulerSettings
        {
            TrainSteps = config.Int("num_train_timesteps", 1000),
            BetaStart = config.Float("beta_start", 0.00085f),
            BetaEnd = config.Float("beta_end", 0.012f),
            BetaSchedule = config.String("beta_schedule", "scaled_linear"),
            PredictionType = config.String("prediction_type", "epsilon"),
            TimestepSpacing = config.TryGetProperty("timestep_spacing", out var spacing) && spacing.ValueKind == JsonValueKind.String ? spacing.GetString() : null,
            StepsOffset = config.Int("steps_offset", 0),
            SetAlphaToOne = config.TryGetProperty("set_alpha_to_one", out var alphaToOne) && alphaToOne.ValueKind is JsonValueKind.True or JsonValueKind.False
                ? alphaToOne.GetBoolean()
                : null,
            ZeroTerminalSnr = config.Bool("rescale_betas_zero_snr", false),
            ClipSample = config.TryGetProperty("clip_sample", out var clip) && clip.ValueKind is JsonValueKind.True or JsonValueKind.False ? clip.GetBoolean() : null,
            Sampler = sampler,
            SourceJson = json,
        };
    }
}
