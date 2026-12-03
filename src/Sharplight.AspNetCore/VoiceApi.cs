using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Storage;

namespace Sharplight.AspNetCore;

/// <summary>
/// Saved voices of the host's voice-cloning models (#1163), in the application's <see cref="VoiceLibrary"/> (<see cref="StorageLayout"/>'s <c>voices</c> folder,
/// shared with Studio):
/// <list type="bullet">
/// <item><c>POST /v1/audio/voices</c>, multipart <c>model</c>, <c>name</c>, <c>file</c> (the recording) and optional <c>reference_text</c>: takes the voice from the
/// recording with the model (a voice-cloning speech synthesizer, MiniCPM-o 4.5's token2wav codec, or a chat model with its own voice that takes voices,
/// <see cref="Llm.Serving.Chat.IChatSpeechOutput.CreateVoiceAsync"/>) and saves it; the answer describes it. A voice of the same name is replaced.</item>
/// <item><c>GET /v1/audio/voices</c> (optional <c>architecture</c> query): the saved voices.</item>
/// <item><c>DELETE /v1/audio/voices/{name}</c>.</item>
/// </list>
/// A saved voice is then a <c>voice</c> of <c>/v1/audio/speech</c> and <c>audio.voice</c> of chat completions for models of its architecture. A request whose context
/// has a library of its own (<see cref="SharplightRequestContext.VoiceLibrary"/>, a multi-tenant server's per-tenant library, #1206) uses that one instead; a voice that
/// does not fit its bounds is refused with 409 <c>voice_library_full</c>.
/// </summary>
internal static class VoiceApi
{
    /// <summary>
    /// The request's voice library (<see cref="SharplightRequestContext.VoiceLibrary"/>), else the host's, or <see langword="null"/> when there is neither (no storage
    /// layout is registered) or the request has saved voices off (<see cref="SharplightRequestContext.SavedVoicesDisabled"/>, #1225).
    /// </summary>
    public static VoiceLibrary? Library(HttpContext http)
        => SavedVoicesDisabled(http) ? null
            : RequestLibrary(http) ?? http.RequestServices.GetService<VoiceLibrary>()
                ?? (http.RequestServices.GetService<StorageLayout>() is { } storage ? new VoiceLibrary(storage) : null);

    private static bool SavedVoicesDisabled(HttpContext http) => SharplightRequestFeature.Of(http)?.Context.SavedVoicesDisabled == true;

    /// <summary>
    /// The request's own voice library (<see cref="SharplightRequestContext.VoiceLibrary"/>, a tenant's), or <see langword="null"/>: what a chat model's own voice
    /// gets per call (<see cref="Llm.Serving.Chat.IChatSpeechOutput"/>, #1222); without one it uses the model's library (<see cref="Llm.Serving.Hosting.ChatModelOptions.VoiceLibrary"/>).
    /// </summary>
    public static VoiceLibrary? RequestLibrary(HttpContext http) => SharplightRequestFeature.Of(http)?.Context.VoiceLibrary;

    /// <summary>
    /// The library a chat model's own voice speaks saved voices from (<see cref="Llm.Serving.Chat.IChatSpeechOutput.BeginAnswerAsync"/>): the request's own
    /// (<see cref="RequestLibrary"/>), an empty one when the request has saved voices off (built-in voices only, #1225), else <see langword="null"/> (the model's).
    /// </summary>
    public static VoiceLibrary? OwnVoiceLibrary(HttpContext http) => SavedVoicesDisabled(http) ? s_noSavedVoices : RequestLibrary(http);

    // Never created: lists no voice and holds none (nothing saves to it; the routes are 404 with saved voices off).
    private static readonly VoiceLibrary s_noSavedVoices = new(Path.Combine(Path.GetTempPath(), "sharplight-no-saved-voices-" + Guid.NewGuid().ToString("N")));

    /// <summary>
    /// <paramref name="voice"/> as a saved voice profile when <paramref name="synthesizer"/> clones voices, has no voice of that name and the library holds one of its
    /// architecture; else the name as it is.
    /// </summary>
    public static SpeechVoice? Resolve(HttpContext http, ISpeechSynthesizer synthesizer, string? voice)
    {
        if (voice is null || synthesizer.Voices.Contains(voice) || synthesizer.GetService(typeof(IVoiceCloner)) is not IVoiceCloner cloner
            || Library(http) is not { } library || library.ArchitectureOf(voice) != cloner.VoiceArchitecture)
        {
            return voice;
        }

        return SpeechVoice.FromProfile(library.Load(voice));
    }

    /// <summary><c>POST /v1/audio/voices</c>.</summary>
    public static Task HandleCreateAsync(HttpContext http) => Guarded(http, () => CreateAsync(http));

    /// <summary><c>GET /v1/audio/voices</c>.</summary>
    public static Task HandleListAsync(HttpContext http) => Guarded(http, () =>
    {
        var library = RequireLibrary(http);
        string? architecture = http.Request.Query["architecture"].FirstOrDefault() is { Length: > 0 } a ? a : null;
        var data = new JsonArray();
        foreach (string name in library.List(architecture))
        {
            var (saved, family, created, _) = library.Open(name);
            data.Add((JsonNode)Describe(saved, family, created, null));
        }

        return HttpJson.WriteAsync(http, new JsonObject { ["object"] = "list", ["data"] = data });
    });

    /// <summary><c>DELETE /v1/audio/voices/{name}</c>.</summary>
    public static Task HandleDeleteAsync(HttpContext http) => Guarded(http, () =>
    {
        var library = RequireLibrary(http);
        string name = http.Request.RouteValues["name"] as string ?? "";
        if (!library.Contains(name) || !library.Delete(name))
        {
            throw new ApiException(404, "invalid_request_error", $"No saved voice named '{name}'.", "voice_not_found", "name");
        }

        return HttpJson.WriteAsync(http, new JsonObject { ["id"] = name, ["object"] = "voice", ["deleted"] = true });
    });

    private static async Task CreateAsync(HttpContext http)
    {
        var library = RequireLibrary(http);
        var options = http.RequestServices.GetService<AudioApiOptions>() ?? new AudioApiOptions();
        if (http.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
        {
            limit.MaxRequestBodySize = options.MaxRequestBodyBytes;
        }

        if (!http.Request.HasFormContentType)
        {
            throw ApiException.BadRequest("The request must be multipart/form-data with 'model', 'name' and 'file' fields.", "file");
        }

        var form = await http.Request.ReadFormAsync(http.RequestAborted);
        string model = form["model"].FirstOrDefault() is { Length: > 0 } m ? m : throw ApiException.BadRequest("'model' is required.", "model");
        string name = form["name"].FirstOrDefault()?.Trim() is { Length: > 0 } n ? n : throw ApiException.BadRequest("'name' is required.", "name");
        string? referenceText = form["reference_text"].FirstOrDefault() is { Length: > 0 } t ? t : null;
        var file = form.Files.GetFile("file") ?? throw ApiException.BadRequest("Missing the 'file' field (the recording).", "file");
        library.EnsureRoomFor(name);   // before the model pass; the save checks again with the voice's size
        AudioBuffer recording;
        await using (var upload = file.OpenReadStream())
        {
            var buffer = new MemoryStream();
            await upload.CopyToAsync(buffer, http.RequestAborted);
            recording = ServerAudioFiles.Decode(http, buffer);
        }

        VoiceProfile profile;
        if (await HostTaskModels.TryAcquireVoiceClonerAsync(http, model) is { } cloner)
        {
            using (cloner.Lease)
            {
                profile = await cloner.Client.CreateVoiceAsync(name, recording, referenceText, http.RequestAborted);
            }

            // Metered once the model has taken the voice (also when the library then refuses it): a refused request before the model pass costs nothing.
            SharplightRequestFeature.Of(http)?.AddInputAudio(recording.Duration);

            await Task.Run(() => library.Save(profile), CancellationToken.None);
        }
        else
        {
            var ctx = http.RequestServices.GetRequiredService<SharplightServerContext>();
            using var lease = await ctx.AcquireAsync(http, model);
            var chat = SharplightServerContext.ChatOf(lease);
            if (chat.Options.SpeechOutput is not { VoiceArchitecture: not null } speech)
            {
                throw ApiException.BadRequest($"The model '{model}' takes no voices from recordings.", "model");
            }

            // A request library (a tenant's) gets the voice; else the model's own voice saves to its library (ChatModelOptions.VoiceLibrary, the host's).
            var own = RequestLibrary(http);
            try
            {
                profile = await speech.CreateVoiceAsync(name, recording, own, http.RequestAborted);
            }
            catch (VoiceLibraryFullException)
            {
                // The bounds were checked before the model pass (EnsureRoomFor above), so this is the save's refusal: the model has taken the voice.
                SharplightRequestFeature.Of(http)?.AddInputAudio(recording.Duration);
                throw;
            }

            SharplightRequestFeature.Of(http)?.AddInputAudio(recording.Duration);
            if (own is null && !library.Contains(profile.Name))
            {
                await Task.Run(() => library.Save(profile), CancellationToken.None);
            }
        }

        await HttpJson.WriteAsync(http, Describe(profile.Name, profile.Architecture, profile.Created, model));
    }

    private static JsonObject Describe(string name, string architecture, DateTimeOffset created, string? model)
    {
        var voice = new JsonObject
        {
            ["id"] = name,
            ["object"] = "voice",
            ["name"] = name,
            ["architecture"] = architecture,
            ["created_at"] = created.ToUnixTimeSeconds(),
        };
        if (model is not null)
        {
            voice["model"] = model;
        }

        return voice;
    }

    private static VoiceLibrary RequireLibrary(HttpContext http)
        => SavedVoicesDisabled(http) ? throw new ApiException(404, "invalid_request_error", "This endpoint does not offer saved voices.", "not_found")
            : Library(http) ?? throw new ApiException(501, "invalid_request_error", "This server keeps no saved voices (no storage layout is registered: services.AddSharplightStorage()).");

    private static async Task Guarded(HttpContext http, Func<Task> handle)
    {
        try
        {
            await handle();
        }
        catch (ApiException ex)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (VoiceLibraryFullException ex)
        {
            await ApiErrors.WriteAsync(http, 409, "invalid_request_error", ex.Message, code: "voice_library_full");
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or InvalidDataException)
        {
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message);
        }
    }
}
