using System.Text.Json;
using System.Text.Json.Serialization;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Hosting;

/// <summary><see cref="HostedModelKind"/> as the lower-case strings of the hosting JSON (<c>chat</c>, <c>embedding</c>, <c>reranker</c>, <c>task</c>).</summary>
internal sealed class HostedModelKindJsonConverter() : JsonStringEnumConverter<HostedModelKind>(JsonNamingPolicy.CamelCase, allowIntegerValues: false);
