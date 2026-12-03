using System.Net;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Audio;
using Sharplight.Cpu;
using Sharplight.Hosting;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// <c>/v1/audio/conversation</c> over the tiny random Moshi of artifact <c>models/moshi-tiny-and-refs-issue-21.tar.gz</c> (<c>~/models/s2s/tiny-moshi</c>, real Mimi codec) on the
/// CPU, hosted with two conversation slots: the recording by POST, and two live conversations over WebSockets at once, which give the POST's words and audio.
/// </summary>
[Collection("RealModel")]
public sealed class SpeechConversationRealTests
{
    private static readonly string s_models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");

    [Fact]
    public async Task TinyMoshi_PostAndTwoConcurrentWebSocketsAgree()
    {
        string model = Path.Combine(s_models, "s2s", "tiny-moshi");
        string jfk = Path.Combine(s_models, "audio", "jfk.wav");
        Assert.SkipUnless(File.Exists(Path.Combine(model, "model.safetensors")) && File.Exists(jfk), "~/models/s2s/tiny-moshi (artifact models/moshi-tiny-and-refs-issue-21.tar.gz) and jfk.wav not found");
        var ct = TestContext.Current.CancellationToken;
        using var services = SharplightDefaults.CreateServiceProvider();
        var cpu = new CpuProvider();
        using var device = cpu.OpenDevice(cpu.GetDevices()[0]);
        using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        var options = new TaskLoadOptions { ModelPath = model, Devices = [new DeviceSlot { Device = device }] };
        host.Register(new ModelRegistration
        {
            Name = "moshi",
            Loader = new TaskModelLoader(ModelKinds.SpeechToSpeech, options, [new ComputeDeviceMemoryDomain(device)], services, clients: 2),
        });

        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightServer(host, o => o.ServeHostModels = true);
        await using var app = builder.Build();
        app.UseSharplightServer();
        app.MapSharplightServer();
        await app.StartAsync(ct);
        using var client = app.GetTestClient();

        // 2 s of jfk.wav at 24 kHz, as 16-bit WAV; the WebSockets get the same samples as float32 (so both paths see identical input).
        var clip = WavFile.Read(jfk).ConvertTo(24000, 1);
        var wav = new MemoryStream();
        WavFile.Write(wav, new AudioBuffer(clip.Samples[..48000], 24000));
        var input = WavFile.Read(new MemoryStream(wav.ToArray())).Samples.ToArray();

        using var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(wav.ToArray()), "file", "jfk.wav" },
            { new StringContent("moshi"), "model" },
            { new StringContent("7"), "seed" },
            { new StringContent("1"), "listen_after" },
        };
        using var response = await client.PostAsync("/v1/audio/conversation", form, ct);
        string body = await response.Content.ReadAsStringAsync(ct);
        Assert.True(response.StatusCode == HttpStatusCode.OK, body);
        using var json = JsonDocument.Parse(body);
        var words = json.RootElement.GetProperty("words").EnumerateArray().Select(w => w.GetProperty("text").GetString()!).ToList();
        var whole = WavFile.Read(new MemoryStream(json.RootElement.GetProperty("audio").GetBytesFromBase64())).Samples.ToArray();
        Assert.Equal((25 + 13) * 1920, whole.Length);   // 25 frames of input and 13 (1 s, rounded up) of listening
        Assert.Contains(whole, s => s != 0);

        var bytes = new byte[input.Length * 4];
        Buffer.BlockCopy(input, 0, bytes, 0, bytes.Length);
        var server = app.GetTestServer();
        async Task<(List<string> Words, float[] Audio)> Converse()
        {
            using var socket = await ConversationSocket.ConnectAsync(server, "?model=moshi&seed=7&listen_after=1&chunk_frames=3&input_audio_format=float32&output_audio_format=float32");
            await socket.ReceiveUntilAsync("session.created");
            for (int start = 0; start < bytes.Length; start += 4000)
            {
                await socket.SendBinaryAsync(bytes[start..Math.Min(bytes.Length, start + 4000)]);
            }

            await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
            await socket.DrainAsync();
            Assert.Empty(socket.OfType("error"));
            Assert.Single(socket.OfType("response.done"));
            var audio = socket.OfType("response.audio.delta").SelectMany(e =>
            {
                var chunk = e.GetProperty("delta").GetBytesFromBase64();
                var floats = new float[chunk.Length / 4];
                Buffer.BlockCopy(chunk, 0, floats, 0, chunk.Length);
                return floats;
            }).ToArray();
            return ([.. socket.OfType("response.audio_transcript.delta").Select(e => e.GetProperty("delta").GetString()!)], audio);
        }

        var streamed = await Task.WhenAll(Converse(), Converse());
        foreach (var (streamedWords, audio) in streamed)
        {
            Assert.Equal(words, streamedWords);
            int length = Math.Min(audio.Length, whole.Length);
            Assert.True(length >= whole.Length - 1920, $"{audio.Length} streamed samples, {whole.Length} whole");
            double error = 0;
            double energy = 0;
            for (int i = 0; i < length; i++)
            {
                error += (audio[i] - whole[i]) * (double)(audio[i] - whole[i]);
                energy += whole[i] * (double)whole[i];
            }

            // The WAV of the POST is 16-bit; the decoder windows of the stream differ from the whole decode (MoshiTests: < 0.05).
            Assert.True(Math.Sqrt(error / energy) < 0.05, $"streamed vs whole audio relative RMS {Math.Sqrt(error / energy):E2}");
        }

        Assert.Equal(streamed[0].Audio, streamed[1].Audio);
        await app.StopAsync(ct);
    }
}
