namespace Sharplight.BashAgent;

/// <summary>Command-line settings of <see cref="AgentDemo"/>.</summary>
internal sealed record AgentDemoSettings(string ModelPath, bool UseCpu, int? DeviceIndex, string Prompt);
