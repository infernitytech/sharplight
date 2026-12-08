namespace Sharplight.Tasks;

/// <summary>The shared body of <see cref="ITaskClient.GetService"/> for clients that expose a fixed set of objects (#2155).</summary>
internal static class TaskServices
{
    /// <summary>
    /// The first of <paramref name="candidates"/> that is an instance of <paramref name="serviceType"/>, in the given order, or
    /// <see langword="null"/>; always <see langword="null"/> for a non-null <paramref name="serviceKey"/> (no keyed services).
    /// </summary>
    /// <param name="serviceType">The requested type.</param>
    /// <param name="serviceKey">The requested key.</param>
    /// <param name="candidates">The objects the client exposes, first match wins (e.g. the client, then its model).</param>
    /// <exception cref="ArgumentNullException"><paramref name="serviceType"/> is <see langword="null"/>.</exception>
    public static object? Resolve(Type serviceType, object? serviceKey, params ReadOnlySpan<object?> candidates)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null)
        {
            return null;
        }

        foreach (var candidate in candidates)
        {
            if (serviceType.IsInstanceOfType(candidate))
            {
                return candidate;
            }
        }

        return null;
    }
}
