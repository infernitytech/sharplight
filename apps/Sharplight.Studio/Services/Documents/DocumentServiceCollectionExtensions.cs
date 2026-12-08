using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace Sharplight.Studio.Services.Documents;

/// <summary>Registers chat document extraction.</summary>
internal static class DocumentServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Registers the built-in <see cref="IDocumentFormat"/>s (PDF, DOCX, HTML, Markdown, text), <see cref="DocumentFormats"/> over every
        /// registered format in registration order and <see cref="IDocumentExtractor"/>. A format registered before this call is tried
        /// before the built-ins, one registered after it only for paths no built-in matches.
        /// </summary>
        public IServiceCollection AddStudioDocuments()
        {
            foreach (var format in DocumentFormats.CreateBuiltIn())
            {
                services.TryAddEnumerable(ServiceDescriptor.Singleton(typeof(IDocumentFormat), format));
            }

            services.TryAddSingleton(provider => new DocumentFormats(provider.GetServices<IDocumentFormat>()));
            services.TryAddSingleton<IDocumentExtractor>(provider => new DocumentExtractor(provider.GetRequiredService<DocumentFormats>()));
            return services;
        }
    }
}
