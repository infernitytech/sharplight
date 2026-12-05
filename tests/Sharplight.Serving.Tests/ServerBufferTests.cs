using System.Net;
using System.Text;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Tests;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The serving layer's per-request buffers (#1517, docs/api/buffers.md): rented from the registered <see cref="BufferPool"/> and back in it once the
/// response is written; WAV answers go straight into the response's body writer and keep their <c>Content-Length</c>; one <c>/v1/audio/speech</c>
/// response allocates far less than its file.
/// </summary>
[Collection(AllocationCollection.Name)]
public sealed class ServerBufferTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static string Chat(string format)
        => """{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0,"modalities":["text","audio"],"audio":{"format":"%"}}""".Replace("%", format, StringComparison.Ordinal);

    [Fact]
    public async Task Request_buffers_go_back_to_the_registered_pool()
    {
        var pool = new CountingBufferPool();
        using var synthesizer = new FakeSpeechSynthesizer();
        await using var h = await ApiHost.Create(services: s =>
        {
            s.AddSingleton<BufferPool>(pool);
            s.AddSharplightSpeechSynthesizer(synthesizer, "tts-1");
            s.AddSharplightSpeechRecognizer(new FakeSpeechRecognizer(), "whisper-1");
        });

        // Spoken chat answers: base64 of pooled PCM, and of a WAV the encoder rents from the registered pool.
        foreach (string format in new[] { "pcm16", "wav" })
        {
            h.Decoder.Script("One two three.");
            var (status, _) = await h.PostJson("/v1/chat/completions", Chat(format));
            Assert.Equal(HttpStatusCode.OK, status);
        }

        // An upload is read into a pooled buffer, decoded, and returned.
        var wav = new MemoryStream();
        WavFile.Write(wav, new AudioBuffer(new float[16000], 16000));
        using var form = new MultipartFormDataContent { { new ByteArrayContent(wav.ToArray()), "file", "talk.wav" }, { new StringContent("whisper-1"), "model" } };
        using (var transcription = await h.Client.PostAsync("/v1/audio/transcriptions", form, Ct))
        {
            Assert.Equal(HttpStatusCode.OK, transcription.StatusCode);
        }

        Assert.True(pool.Rented >= 3, $"only {pool.Rented} buffers were rented from the registered pool");
        Assert.Equal(0, pool.Outstanding);
    }

    [Theory]
    [InlineData("wav")]
    [InlineData("pcm")]
    public async Task Speech_is_written_into_the_body_writer(string format)
    {
        var pool = new CountingBufferPool();
        using var synthesizer = new FakeSpeechSynthesizer();
        await using var h = await ApiHost.Create(services: s =>
        {
            s.AddSingleton<BufferPool>(pool);
            s.AddSharplightSpeechSynthesizer(synthesizer, "tts-1");
        });

        using var response = await h.Client.PostAsync("/v1/audio/speech",
            new StringContent($$"""{"model":"tts-1","input":"one two three","response_format":"{{format}}"}""", Encoding.UTF8, "application/json"), Ct);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        byte[] body = await response.Content.ReadAsByteArrayAsync(Ct);
        if (format == "wav")
        {
            // The built-in encoder's length is known up front: the answer keeps its Content-Length.
            Assert.Equal(44 + (3 * 100 * 2), response.Content.Headers.ContentLength);
            var decoded = WavFile.Read(new MemoryStream(body));
            Assert.Equal((8000, 300), (decoded.SampleRate, decoded.Samples.Length));
            Assert.All(decoded.Samples.ToArray(), sample => Assert.Equal(0.5f, sample, 1e-3f));
        }
        else
        {
            Assert.Equal(3 * 100 * 2, body.Length);
            Assert.Equal((short)MathF.Round(0.5f * short.MaxValue), BitConverter.ToInt16(body, 0));
        }

        // Nothing is rented on the way: the samples are encoded straight into the response.
        Assert.Equal((0, 0), (pool.Rented, pool.Outstanding));
    }

    [Fact]
    public async Task One_speech_response_allocates_far_less_than_its_file()
    {
        // 3 s at 24 kHz: a 144 KB WAV answer, from a synthesizer that allocates nothing per request.
        var audio = new AudioBuffer(Enumerable.Repeat(0.25f, 72_000).ToArray(), 24_000);
        int fileBytes = WavFile.EncodedLength(audio, AudioEncodingFormat.WavPcm16);
        using var synthesizer = new FixedSpeechSynthesizer(audio);
        await using var h = await ApiHost.Create(services: s => s.AddSharplightSpeechSynthesizer(synthesizer, "tts-1"));
        byte[] request = """{"model":"tts-1","input":"hello there","response_format":"wav"}"""u8.ToArray();
        byte[] sink = new byte[64 * 1024];

        async Task<long> SpeakAsync()
        {
            using var message = new HttpRequestMessage(HttpMethod.Post, "/v1/audio/speech") { Content = new ByteArrayContent(request) };
            message.Content.Headers.ContentType = new("application/json");
            // Headers only: the client streams the body into the sink instead of buffering the file.
            using var response = await h.Client.SendAsync(message, HttpCompletionOption.ResponseHeadersRead, Ct);
            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            await using var stream = await response.Content.ReadAsStreamAsync(Ct);
            long read = 0;
            int n;
            while ((n = await stream.ReadAsync(sink, Ct)) > 0)
            {
                read += n;
            }

            return read;
        }

        for (int i = 0; i < 5; i++)
        {
            Assert.Equal(fileBytes, await SpeakAsync());
        }

        const int Runs = 50;
        long before = GC.GetTotalAllocatedBytes(precise: true);
        for (int i = 0; i < Runs; i++)
        {
            await SpeakAsync();
        }

        long perResponse = (GC.GetTotalAllocatedBytes(precise: true) - before) / Runs;
        TestContext.Current.SendDiagnosticMessage(
            $"/v1/audio/speech, {fileBytes} B WAV answer through TestServer (server + client + test host): {perResponse} B allocated per response");
        Assert.True(perResponse < fileBytes / 2, $"one speech response allocated {perResponse} B for a {fileBytes} B file");
    }
}
