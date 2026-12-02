using System.Security.Cryptography;

namespace Sharplight.AndroidSample;

/// <summary>
/// The models of the sample in one folder: the app's external files folder (<c>/sdcard/Android/data/dev.sharplight.sample/files</c>), which
/// <c>adb push</c> can write without root. A missing model is downloaded and checked against its SHA-256 (the same files as
/// .github/workflows/android.yml).
/// </summary>
internal sealed class ModelStore(string folder)
{
    /// <summary>The ONNX image classifier: handwritten digits, 1×1×28×28 in, 10 scores out (onnx/models, validated).</summary>
    public static readonly ModelFile Mnist = new(
        "mnist-12.onnx",
        "https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model/mnist-12.onnx",
        "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd",
        "mnist-12 (ONNX, 26 KB)");

    /// <summary>
    /// The small LLM: SmolLM2-135M-Instruct, Q8_0 GGUF from unsloth's repository (pinned). The bartowski file the C API smoke test uses
    /// answers ChatML prompts by repeating the question, in llama.cpp too (no chat template, EOS id 0), so it is no chat model.
    /// </summary>
    public static readonly ModelFile SmolLm = new(
        "SmolLM2-135M-Instruct-Q8_0.gguf",
        "https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/resolve/9e6855bc4be717fca1ef21360a1db4b29d5c559a/SmolLM2-135M-Instruct-Q8_0.gguf",
        "c4a3dd037301b6ecea31d6da37f5cd793ead920dd5ddfe6d589294628d6ce66a",
        "SmolLM2-135M-Instruct Q8_0 (GGUF, 145 MB)");

    /// <summary>Every model of the sample.</summary>
    public static IReadOnlyList<ModelFile> All { get; } = [Mnist, SmolLm];

    /// <summary>The model folder.</summary>
    public string Folder => folder;

    /// <summary>The path of a model in the folder.</summary>
    /// <param name="model">The model.</param>
    /// <returns>The path, whether the file exists or not.</returns>
    public string PathOf(ModelFile model) => Path.Combine(folder, model.FileName);

    /// <summary>Whether a model is in the folder.</summary>
    /// <param name="model">The model.</param>
    /// <returns><see langword="true"/> when the file exists.</returns>
    public bool Has(ModelFile model) => File.Exists(PathOf(model));

    /// <summary>Downloads a model unless it is in the folder already, and checks its SHA-256.</summary>
    /// <param name="model">The model.</param>
    /// <param name="progress">Receives status lines.</param>
    /// <param name="cancellationToken">Stops the download.</param>
    /// <returns>The model's path.</returns>
    public async Task<string> EnsureAsync(ModelFile model, IProgress<string> progress, CancellationToken cancellationToken = default)
    {
        string path = PathOf(model);
        if (File.Exists(path))
        {
            return path;
        }

        Directory.CreateDirectory(folder);
        string partial = path + ".part";
        using (var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) })
        using (var response = await http.GetAsync(model.Url, HttpCompletionOption.ResponseHeadersRead, cancellationToken))
        {
            response.EnsureSuccessStatusCode();
            long? total = response.Content.Headers.ContentLength;
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            await using (var source = await response.Content.ReadAsStreamAsync(cancellationToken))
            await using (var target = File.Create(partial))
            {
                var buffer = new byte[1 << 20];
                long done = 0;
                long reported = 0;
                int read;
                while ((read = await source.ReadAsync(buffer, cancellationToken)) > 0)
                {
                    await target.WriteAsync(buffer.AsMemory(0, read), cancellationToken);
                    hash.AppendData(buffer, 0, read);
                    done += read;
                    if (done - reported >= 8 << 20)
                    {
                        reported = done;
                        progress.Report(total is > 0
                            ? $"{model.FileName}: {done >> 20} / {total.Value >> 20} MB"
                            : $"{model.FileName}: {done >> 20} MB");
                    }
                }
            }

            string actual = Convert.ToHexStringLower(hash.GetHashAndReset());
            if (actual != model.Sha256)
            {
                File.Delete(partial);
                throw new InvalidDataException($"{model.FileName}: SHA-256 {actual}, expected {model.Sha256}");
            }
        }

        File.Move(partial, path, overwrite: true);
        progress.Report($"{model.FileName}: downloaded");
        return path;
    }
}
