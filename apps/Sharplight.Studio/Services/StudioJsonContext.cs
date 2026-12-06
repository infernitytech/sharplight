using System.Text.Json.Serialization;
using Sharplight.Studio.Models;

namespace Sharplight.Studio.Services;

/// <summary>Source-generated JSON for the settings file, the stored conversations and the cached Discover highlights.</summary>
[JsonSourceGenerationOptions(WriteIndented = true, UseStringEnumConverter = true, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(AppSettings))]
[JsonSerializable(typeof(Conversation))]
[JsonSerializable(typeof(Hub.HighlightsCacheFile))]
[JsonSerializable(typeof(Pages.ParameterPresetFile))]
[JsonSerializable(typeof(Pages.RunHistoryFile))]
[JsonSerializable(typeof(TranscriptFile))]
[JsonSerializable(typeof(ForecastFile))]
[JsonSerializable(typeof(BioResultFile))]
[JsonSerializable(typeof(RobotActionFile))]
[JsonSerializable(typeof(VisionResultFile))]
[JsonSerializable(typeof(ClassificationResultFile))]
[JsonSerializable(typeof(SearchResultsFile))]
[JsonSerializable(typeof(ImageParametersFile))]
[JsonSerializable(typeof(VideoParametersFile))]
[JsonSerializable(typeof(Smoke.SmokeReport))]
[JsonSerializable(typeof(Maintenance.ModelUsageFile))]
[JsonSerializable(typeof(CodingTools.CodingToolsStateFile))]
internal sealed partial class StudioJsonContext : JsonSerializerContext;
