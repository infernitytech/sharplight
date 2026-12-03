using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.AspNetCore;

/// <summary>The wire names of <see cref="HostedModelKind"/> in the HTTP APIs (<c>chat</c>, <c>embedding</c>, <c>reranker</c>, <c>task</c>), as in hosting JSON.</summary>
internal static class HostedModelKindNames
{
    /// <summary>The lower-case name of <paramref name="kind"/>.</summary>
    /// <param name="kind">The kind.</param>
    public static string Of(HostedModelKind kind) => kind switch
    {
        HostedModelKind.TaskModel => "task",
        _ => kind.ToString().ToLowerInvariant(),
    };
}
