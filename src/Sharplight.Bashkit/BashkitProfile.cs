namespace Sharplight.Bashkit;

/// <summary>bashkit's execution profiles: the baseline of a shell's resource limits (<see cref="BashkitLimits"/> overrides single values).</summary>
public enum BashkitProfile
{
    /// <summary>The default: limits for agent tool calls (10,000 commands per run).</summary>
    Standard,

    /// <summary>Tighter limits for untrusted scripts (2,500 commands per run).</summary>
    Hardened,

    /// <summary>Loose limits for a person at a terminal (no command count per run, only a work budget).</summary>
    Interactive,
}
