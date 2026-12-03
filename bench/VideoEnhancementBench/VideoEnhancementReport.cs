/// <summary>The --json report: medians and every run's per-stage seconds.</summary>
internal sealed record VideoEnhancementReport(
    string Model, string Provider, string Device, double LoadSeconds, int Frames, string Output, List<Dictionary<string, double>> Runs, Dictionary<string, double> Median);
