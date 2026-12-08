using Microsoft.AspNetCore.Http;

namespace Sharplight.AspNetCore;

/// <summary>Runs an endpoint body and turns request errors into API error bodies even when the host did not add <c>UseSharplight</c>.</summary>
internal static class ApiRequestGuard
{
    /// <summary>Runs <paramref name="body"/>; an over-long input reports <c>context_length_exceeded</c>, other bad input a plain 400.</summary>
    /// <param name="http">The request.</param>
    /// <param name="body">The endpoint body.</param>
    /// <param name="sequenceInput">
    /// The biological sequence endpoints' rule: a <see cref="FormatException"/> (malformed variant) is bad input too, and every bad-input message
    /// with "at most" (not only an <see cref="ArgumentException"/>'s) reports <c>context_length_exceeded</c>.
    /// </param>
    /// <returns>A task completing when the body or the error response has finished.</returns>
    public static async Task HandleWithContextLimit(HttpContext http, Func<Task> body, bool sequenceInput = false)
    {
        try
        {
            await body();
        }
        catch (ApiException ex)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (Exception ex) when (ex is ArgumentException || (sequenceInput && ex is FormatException or NotSupportedException))
        {
            string? code = ex.Message.Contains("at most", StringComparison.Ordinal) ? "context_length_exceeded" : null;
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message, code);
        }
        catch (NotSupportedException ex)
        {
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message);
        }
    }

    /// <summary>Runs <paramref name="body"/>; bad or unsupported input becomes a 400 <c>invalid_request_error</c>.</summary>
    /// <param name="http">The request.</param>
    /// <param name="body">The endpoint body.</param>
    /// <returns>A task completing when the body or the error response has finished.</returns>
    public static async Task HandleInvalidRequest(HttpContext http, Func<Task> body)
    {
        try
        {
            await body();
        }
        catch (ApiException ex)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException)
        {
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message);
        }
    }
}
