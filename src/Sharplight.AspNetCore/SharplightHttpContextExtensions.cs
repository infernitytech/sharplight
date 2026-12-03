using Microsoft.AspNetCore.Http;

namespace Sharplight.AspNetCore;

/// <summary>Access to the Sharplight request state from handlers and middleware.</summary>
public static class SharplightHttpContextExtensions
{
    extension(HttpContext http)
    {
        /// <summary>The context the <see cref="IModelEndpointResolver"/> resolved for this request, or null outside the Sharplight endpoints.</summary>
        /// <returns>The context, or null.</returns>
        public SharplightRequestContext? GetSharplightRequestContext() => SharplightRequestFeature.Of(http)?.Context;

        /// <summary>
        /// Attaches the audio quota a live speech session reports to while it runs (<see cref="ILiveAudioBudget"/>), e.g. from an <see cref="IRequestAdmission"/>;
        /// ignored outside the Sharplight endpoints.
        /// </summary>
        /// <param name="budget">The budget, or <see langword="null"/> for none.</param>
        public void SetSharplightAudioBudget(ILiveAudioBudget? budget)
        {
            if (SharplightRequestFeature.Of(http) is { } feature)
            {
                feature.AudioBudget = budget;
            }
        }
    }
}
