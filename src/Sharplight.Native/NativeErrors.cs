using System.Reflection;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Native;

/// <summary>Maps exceptions to the API's statuses and messages.</summary>
internal static class NativeErrors
{
    /// <summary>The status and message of <paramref name="error"/>.</summary>
    public static (NativeStatus Status, string Message) Describe(Exception error)
    {
        var cause = error;
        while (cause is AggregateException or TargetInvocationException or TypeInitializationException && cause.InnerException is { } inner)
        {
            cause = inner;
        }

        var status = StatusOf(cause);
        return (status, status == NativeStatus.Internal ? $"{cause.GetType().Name}: {cause.Message}" : cause.Message);
    }

    private static NativeStatus StatusOf(Exception error) => error switch
    {
        NativeApiException api => api.Status,
        OperationCanceledException or ModelLoadCanceledException => NativeStatus.Cancelled,
        DeviceLostException => NativeStatus.DeviceLost,
        ModelDoesNotFitException or OutOfMemoryException => NativeStatus.OutOfMemory,
        UnsupportedArchitectureException or UnsupportedWeightFormatException or InvalidDataException => NativeStatus.ModelUnsupported,
        ModelBusyException => NativeStatus.InvalidState,
        ModelKindMismatchException => NativeStatus.ModelUnsupported,
        // Requests: a prompt or schema the model cannot take, an engine that is full or stopping, a warm-up out of time.
        EngineException { Code: "invalid_request" or "context_length_exceeded" } => NativeStatus.InvalidArgument,
        EngineException { Code: "queue_full" or "shutting_down" } => NativeStatus.InvalidState,
        EngineException { Code: "timeout" } => NativeStatus.Cancelled,
        ModelNotFoundException or ArgumentException => NativeStatus.InvalidArgument,
        IOException or UnauthorizedAccessException => NativeStatus.File,
        // "No registered importer can open ...", an architecture without an adapter, a model kind that cannot be precompiled.
        NotSupportedException => NativeStatus.ModelUnsupported,
        _ => NativeStatus.Internal,
    };
}
