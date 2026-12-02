namespace Sharplight.Runtime.Experts;

/// <summary>
/// When decode-sized passes skip the next-layer predictions (<see cref="ExpertStore.PredictsPass"/>, <see cref="PredictionGateState"/>).
/// </summary>
/// <param name="Enabled">Whether passes may skip (<c>SHARPLIGHT_EXPERT_PREDICT_GATE=0</c>: every pass predicts, as before #583).</param>
/// <param name="MaxRows">Rows of the largest pass that may skip (<c>SHARPLIGHT_EXPERT_PREDICT_GATE_ROWS</c>); larger passes always predict.</param>
/// <param name="Reads">
/// Experts read per pass (decayed mean) at most for a pass to skip without a trial (<c>SHARPLIGHT_EXPERT_PREDICT_GATE_READS</c>): the cache holds
/// what decode selects.
/// </param>
/// <param name="Decay">Weight of the mean so far against the last pass (<c>SHARPLIGHT_EXPERT_PREDICT_GATE_DECAY</c>, 0 to 1).</param>
/// <param name="TrialPasses">
/// Passes of each mode in a trial (<c>SHARPLIGHT_EXPERT_PREDICT_GATE_TRIAL</c>): while decode reads, passes alternate between predicting and
/// not (ABBA order) until each mode has this many, and the mode with the shorter median time between passes runs the next <paramref name="RunPasses"/>
/// passes. 0: no trials (every pass that reads predicts).
/// </param>
/// <param name="RunPasses">Passes the trial's winner runs before the next trial (<c>SHARPLIGHT_EXPERT_PREDICT_GATE_RUN</c>).</param>
/// <param name="Margin">
/// Share by which predicting must be faster to win a trial (<c>SHARPLIGHT_EXPERT_PREDICT_GATE_MARGIN</c>): the copied routers cost work and their
/// reads drive bandwidth, so a tie goes to skipping (decode right after a prompt measured tied on a fast drive, docs/benchmarks.md section 315).
/// </param>
internal readonly record struct PredictionGate(bool Enabled, int MaxRows, double Reads, double Decay, int TrialPasses = 0, int RunPasses = 0, double Margin = 0)
{
    /// <summary>The default gate.</summary>
    public static readonly PredictionGate Default = new(true, 16, 1, 0.75, 32, 128, 0.02);

    /// <summary>A gate under which every pass predicts.</summary>
    public static readonly PredictionGate Always = Default with { Enabled = false };

    /// <summary>The gate with the environment's overrides.</summary>
    public static PredictionGate Current
    {
        get
        {
            var gate = Default;
            if (FeatureToggles.Read("SHARPLIGHT_EXPERT_PREDICT_GATE") is "0" or "off" or "false")
            {
                gate = gate with { Enabled = false };
            }

            if (int.TryParse(FeatureToggles.Read("SHARPLIGHT_EXPERT_PREDICT_GATE_ROWS"), out int rows) && rows >= 0)
            {
                gate = gate with { MaxRows = rows };
            }

            if (double.TryParse(FeatureToggles.Read("SHARPLIGHT_EXPERT_PREDICT_GATE_READS"), System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out double reads) && reads >= 0)
            {
                gate = gate with { Reads = reads };
            }

            if (double.TryParse(FeatureToggles.Read("SHARPLIGHT_EXPERT_PREDICT_GATE_DECAY"), System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out double decay) && decay is >= 0 and < 1)
            {
                gate = gate with { Decay = decay };
            }

            if (int.TryParse(FeatureToggles.Read("SHARPLIGHT_EXPERT_PREDICT_GATE_TRIAL"), out int trial) && trial >= 0)
            {
                gate = gate with { TrialPasses = trial };
            }

            if (int.TryParse(FeatureToggles.Read("SHARPLIGHT_EXPERT_PREDICT_GATE_RUN"), out int run) && run >= 0)
            {
                gate = gate with { RunPasses = run };
            }

            if (double.TryParse(FeatureToggles.Read("SHARPLIGHT_EXPERT_PREDICT_GATE_MARGIN"), System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out double margin) && margin is >= 0 and < 1)
            {
                gate = gate with { Margin = margin };
            }

            return gate;
        }
    }
}
