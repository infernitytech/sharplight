#!/usr/bin/env python3
"""Quality check of one feed model's Sharplight-quantized variants (#1368, docs/model-feed.md "Quality checks").

For a model of tools/model-feed/feed-models.json it
  1. builds the quantized variants with `feedtool build --keep-source` (the converted BF16 source stays in <work>/store: the reference),
     unless --packages names a folder with the packages (a `feedtool mirror`, or staging folders of an earlier run),
  2. runs PplBench (perplexity over a fixed text, logits of every scored row dumped) on the BF16 package and every quantized one and
     compares the dumps (mean / median / 99 % KL of the next-token distributions, top-1 agreement), as llama-perplexity scores them
     (contexts of --seq tokens, second half scored, BOS first where the tokenizer adds one),
  3. with --llama: the same mixes made by llama.cpp from the same checkpoint (convert_hf_to_gguf.py BF16, llama-quantize, llama-perplexity
     --kl-divergence), which should give the same numbers (the requantizer is byte-identical to llama-quantize); variants with "calibrate"
     are quantized with `llama-quantize --imatrix` from `llama-imatrix` over the same calibration text and chunks as feedtool's (#1378),
  4. with --hf-python: the BF16 package against transformers (hf_logits.py: token ids and logits),
and prints a markdown table plus a JSON summary (<work>/<model>.json).

  python3 tools/model-feed/quality/quality-check.py gemma4-e2b --work $SHARPLIGHT_SCRATCH/1368 --text wikitext2_test.txt \
      [--llama ~/llama.cpp] [--hf-python ~/.venvs/vllm/bin/python] [--provider cuda] [--seq 512 --sequences 16]
      [--packages <folder>] [--models <feed definition>] [--variants q4-k-m,q8-0] [--hf <checkpoint dir>] [--cpu-offload]

The HF checkpoint is downloaded at the catalog's pinned revision into <work>/hf/<repo> (set HF_TOKEN for gated repositories) unless --hf
names it. Dumps are rows x vocab f16 (16 x 512 rows of a 262,144 vocabulary: 4.3 GB each); large files are deleted at the end unless --keep.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def run(command, log=None, cwd=None, env=None):
    print("+", " ".join(command), flush=True)
    result = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log:
        with open(log, "w") as f:
            f.write(result.stdout)
    if result.returncode != 0:
        sys.stderr.write(result.stdout[-4000:])
        raise SystemExit(f"failed ({result.returncode}): {' '.join(command)}")
    return result.stdout


def dotnet_tool(project, assembly, extra=()):
    # Always build (incremental, seconds when current): a stale bin/Release from an older checkout has other options (#1374).
    path = os.path.join(ROOT, project, "bin", "Release", "net11.0", assembly)
    run(["dotnet", "build", os.path.join(ROOT, project), "-c", "Release", *extra])
    return ["dotnet", path]


def ppl_bench():
    """PplBench scores through the prompt path of the multi-sequence decoder, which is Sharplight Server's since the open-core split (#1947):
    the tool lives in the Sharplight Server repository (bench/PplBench; SHARPLIGHT_SERVER_ROOT, default the sibling ../sharplight-server) and is
    built there against this checkout (-p:SharplightSource=local)."""
    server = os.path.abspath(os.environ.get("SHARPLIGHT_SERVER_ROOT") or os.path.join(ROOT, "..", "sharplight-server"))
    if not os.path.isdir(os.path.join(server, "bench", "PplBench")):
        sys.exit(f"PplBench is a Sharplight Server tool (bench/PplBench): set SHARPLIGHT_SERVER_ROOT to its checkout (tried {server}).")
    project = os.path.join(server, "bench", "PplBench")
    run(["dotnet", "build", project, "-c", "Release", "-p:SharplightSource=local", f"-p:SharplightSourceRoot={ROOT}"])
    return ["dotnet", os.path.join(project, "bin", "Release", "net11.0", "PplBench.dll")]


def catalog_source(models_path, model_id):
    definition = json.load(open(models_path))
    model = next(m for m in definition["models"] if m["id"] == model_id)
    catalog = json.load(open(os.path.join(ROOT, "catalog", "verified-models.json")))
    entry = next(e for e in catalog["entries"] if e["id"] == model["entry"])
    variant = next(v for v in entry["variants"] if v["id"] == model["source"])
    return model, variant


def download(variant, folder):
    os.makedirs(folder, exist_ok=True)
    headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
    for file in variant["files"]:
        target = os.path.join(folder, file["path"])
        if os.path.exists(target) and os.path.getsize(target) == file.get("size", os.path.getsize(target)):
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        url = f"https://huggingface.co/{variant['repository']}/resolve/{variant['revision']}/{file['path']}"
        print("download", url, flush=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as response, open(target + ".part", "wb") as out:
            shutil.copyfileobj(response, out, 1 << 24)
        os.replace(target + ".part", target)
    return folder


def ppl_figures(output):
    match = re.search(r"predictions, mean NLL ([0-9.]+), PPL ([0-9.]+)", output)
    return {"ppl": float(match.group(2))}


def compare_figures(output):
    match = re.search(r"(\d+) rows: KL mean ([0-9.E+-]+) median ([0-9.E+-]+) 99% ([0-9.E+-]+) max ([0-9.E+-]+), top-1 agreement \d+/\d+ \(([0-9.]+) %\)", output)
    return {"rows": int(match.group(1)), "kl": float(match.group(2)), "klMedian": float(match.group(3)), "kl99": float(match.group(4)),
            "klMax": float(match.group(5)), "top1": float(match.group(6))}


def llama_figures(output):
    def grab(pattern):
        match = re.search(pattern, output, re.M)
        return float(match.group(1)) if match else None
    return {"ppl": grab(r"^Mean PPL\(Q\)\s*:\s*([0-9.]+)") or grab(r"Final estimate: PPL = ([0-9.]+)"), "kl": grab(r"^Mean\s+KLD:\s*([0-9.]+)"),
            "klMedian": grab(r"^Median\s+KLD:\s*([0-9.]+)"), "kl99": grab(r"^99\.0%\s+KLD:\s*([0-9.]+)"), "top1": grab(r"^Same top p:\s*([0-9.]+)")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="feed model id (tools/model-feed/feed-models.json)")
    parser.add_argument("--work", required=True)
    parser.add_argument("--text", required=True, help="the fixed text (wikitext-2 test, raw)")
    parser.add_argument("--models", default=os.path.join(ROOT, "tools", "model-feed", "feed-models.json"))
    parser.add_argument("--overlay", help="feed overlay for the build (default: the repository's)")
    parser.add_argument("--packages", help="folder with the packages (*.slm, searched recursively) instead of building them")
    parser.add_argument("--reference", help="the BF16 package (default: the converted source in <work>/store, or <model>.bf16 in --packages)")
    parser.add_argument("--variants", help="comma-separated variant ids (default: every variant with \"quantize\")")
    parser.add_argument("--hf", help="the HF checkpoint folder (default: downloaded at the pinned revision)")
    parser.add_argument("--llama", help="llama.cpp checkout with a build (build/bin/llama-quantize, llama-perplexity; convert_hf_to_gguf.py)")
    parser.add_argument("--llama-python", default=sys.executable, help="python with torch / numpy for convert_hf_to_gguf.py")
    parser.add_argument("--no-llama-in-sharplight", action="store_true",
                        help="skip running llama.cpp's GGUFs through PplBench (KL against the same BF16 dump as Sharplight's packages)")
    parser.add_argument("--hf-python", help="python with torch and transformers: compares the BF16 package with transformers")
    parser.add_argument("--hf-device", default=None)
    parser.add_argument("--hf-dtype", default="float32")
    parser.add_argument("--provider", help="PplBench --provider (default: the first GPU provider)")
    parser.add_argument("--cpu-offload", action="store_true",
                        help="PplBench --cpu-offload: what does not fit on the GPU runs on the CPU (BF16 references larger than the GPU, #1393)")
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--sequences", type=int, default=16, help="PPL and KL over this many contexts of --seq tokens (all three tools)")
    parser.add_argument("--prefix", help="PplBench / hf_logits --prefix: every context starts with this chat turn (special tokens parsed) and the text "
                        "is the model's reply (#1375: the large Gemma 4 instruction models are out of distribution on raw text); llama-perplexity "
                        "cannot, so it is skipped and llama.cpp's files are judged in PplBench only")
    parser.add_argument("--calibration-text", default=os.path.join(ROOT, "tools", "model-feed", "calibration", "wikitext-2-train-600k.txt"),
                        help="calibration text of variants with \"calibrate\" (feedtool build --calibration-text and llama-imatrix -f)")
    parser.add_argument("--calibration-chunks", type=int, default=128, help="at most this many 512-token chunks of it (both sides)")
    parser.add_argument("--calibration-device", help="feedtool build --calibration-device (default: its auto)")
    parser.add_argument("--keep", action="store_true", help="keep dumps, GGUFs and packages")
    args = parser.parse_args()

    for name in ("work", "text", "models", "overlay", "packages", "reference", "hf", "llama", "calibration_text"):
        if getattr(args, name):
            setattr(args, name, os.path.abspath(os.path.expanduser(getattr(args, name))))
    work = args.work
    os.makedirs(work, exist_ok=True)
    model, source = catalog_source(args.models, args.model)
    quantized = [v for v in model["variants"] if v.get("quantize") and not v.get("source") and not v.get("entry")]
    if args.variants:
        wanted = args.variants.split(",")
        quantized = [v for v in quantized if v["id"] in wanted]
    score_from = args.seq // 2
    ppl = ppl_bench()
    figures = {"model": args.model, "source": f"{source['repository']}@{source['revision']}", "text": args.text, "prefix": args.prefix, "seq": args.seq,
               "sequences": args.sequences, "sharplight": {}, "llama": {}, "llamaInSharplight": {}, "transformers": None}

    # 1. Packages.
    packages = {}
    if args.packages:
        for path in glob.glob(os.path.join(args.packages, "**", "*.slm"), recursive=True):
            name = os.path.basename(path)
            for variant in model["variants"]:
                if name.startswith(f"{args.model}.{variant['id']}."):
                    packages[variant["id"]] = path
        reference = args.reference or packages.get("bf16")
    else:
        feedtool = dotnet_tool("tools/model-feed/Sharplight.FeedTool", "feedtool.dll")
        for variant in quantized:
            command = feedtool + ["build", "--models", args.models, "--model", f"{args.model}:{variant['id']}", "--work-dir", work, "--keep-source"]
            if args.overlay:
                command += ["--overlay", args.overlay]
            if variant.get("calibrate"):
                command += ["--calibration-text", args.calibration_text, "--calibration-chunks", str(args.calibration_chunks)]
                if args.calibration_device:
                    command += ["--calibration-device", args.calibration_device]
            run(command, log=os.path.join(work, f"build-{variant['id']}.log"), cwd=ROOT)
            packages[variant["id"]] = max(glob.glob(os.path.join(work, "staging", f"{args.model}.{variant['id']}-*", "*.slm")), key=os.path.getmtime)
        stored = glob.glob(os.path.join(work, "store", *source["repository"].split("/"), "*", "model.slm"))
        reference = args.reference or (stored[0] if stored else None)
    if not reference:
        raise SystemExit("no BF16 reference package: pass --reference")

    # 2. Sharplight: PPL and logits of the reference and of every quantized package.
    def bench(package, name, extra=()):
        output = run(ppl + [package, "--text", args.text, "--seq", str(args.seq), "--tokens", str(args.seq * args.sequences), "--score-from", str(score_from),
                            "--bos", "auto", "--dump", os.path.join(work, f"{name}.f16"), "--dump-seqs", str(args.sequences)]
                     + (["--provider", args.provider] if args.provider else []) + (["--cpu-offload"] if args.cpu_offload else []) + (["--prefix", args.prefix] if args.prefix is not None else []) + list(extra), log=os.path.join(work, f"ppl-{name}.log"))
        return ppl_figures(output)

    def compare(a, b, vocab):
        return compare_figures(run(ppl + ["--compare", os.path.join(work, f"{a}.f16"), os.path.join(work, f"{b}.f16"), "--vocab", str(vocab),
                                          "--seq", str(args.seq), "--score-from", str(score_from)]))

    figures["sharplight"]["bf16"] = bench(reference, "bf16", ["--ids", os.path.join(work, "bf16.ids")])
    rows = args.seq * args.sequences
    vocab = os.path.getsize(os.path.join(work, "bf16.f16")) // 2 // rows
    figures["vocab"] = vocab
    for variant in quantized:
        figures["sharplight"][variant["id"]] = bench(packages[variant["id"]], variant["id"]) | compare("bf16", variant["id"], vocab)

    hf = args.hf
    if (args.llama or args.hf_python) and not hf:
        hf = download(source, os.path.join(work, "hf", *source["repository"].split("/")))

    # 3. llama.cpp: the same mixes from the same checkpoint.
    if args.llama:
        bin_dir = os.path.join(args.llama, "build", "bin")
        base_gguf = os.path.join(work, "llama-bf16.gguf")
        env = dict(os.environ, PYTHONPATH=os.path.join(args.llama, "gguf-py"))
        if not os.path.exists(base_gguf):
            run([args.llama_python, os.path.join(args.llama, "convert_hf_to_gguf.py"), hf, "--outtype", "bf16", "--outfile", base_gguf], env=env,
                log=os.path.join(work, "llama-convert.log"))
        chunks = str(args.sequences)
        common = ["-f", args.text, "-c", str(args.seq), "-b", str(args.seq), "--chunks", chunks, "--kl-divergence-base", os.path.join(work, "llama-bf16.kld")]
        llama_ppl = args.prefix is None
        if llama_ppl:
            figures["llama"]["bf16"] = llama_figures(run([os.path.join(bin_dir, "llama-perplexity"), "-m", base_gguf] + common, log=os.path.join(work, "llama-ppl-bf16.log")))
        # llama.cpp's files through PplBench against the same BF16 dump (#1374): isolates the quantizer from the engine, and from
        # llama-perplexity's KL mode (its stored base gave "Mean PPL(base)" 195.1 for Gemma 4 E2B where its own BF16 run gives 221.69).
        if not args.no_llama_in_sharplight:
            figures["llamaInSharplight"]["bf16"] = bench(base_gguf, "llama-bf16") | compare("bf16", "llama-bf16", vocab)
            if not args.keep:
                os.remove(os.path.join(work, "llama-bf16.f16"))
        imatrix = None
        if any(v.get("calibrate") for v in quantized):
            # The same text, chunk size and chunk count as feedtool's calibration (FeedCalibration: 512-token chunks, BOS first where the
            # tokenizer adds one, as llama-imatrix cuts them); written once and used by every calibrated variant.
            imatrix = os.path.join(work, "llama-imatrix.gguf")
            run([os.path.join(bin_dir, "llama-imatrix"), "-m", base_gguf, "-f", args.calibration_text, "-c", "512", "--chunks", str(args.calibration_chunks),
                 "-o", imatrix], log=os.path.join(work, "llama-imatrix.log"))
        for variant in quantized:
            gguf = os.path.join(work, f"llama-{variant['id']}.gguf")
            run([os.path.join(bin_dir, "llama-quantize")] + (["--imatrix", imatrix] if variant.get("calibrate") else []) + [base_gguf, gguf, variant["quantize"]],
                log=os.path.join(work, f"llama-quantize-{variant['id']}.log"))
            if llama_ppl:
                figures["llama"][variant["id"]] = llama_figures(run([os.path.join(bin_dir, "llama-perplexity"), "-m", gguf] + common + ["--kl-divergence"],
                                                                log=os.path.join(work, f"llama-ppl-{variant['id']}.log")))
            if not args.no_llama_in_sharplight:
                figures["llamaInSharplight"][variant["id"]] = bench(gguf, f"llama-{variant['id']}") | compare("bf16", f"llama-{variant['id']}", vocab)
                if not args.keep:
                    os.remove(os.path.join(work, f"llama-{variant['id']}.f16"))
            if not args.keep:
                os.remove(gguf)

    # 4. transformers against the BF16 package.
    if args.hf_python:
        command = [args.hf_python, os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_logits.py"), hf, "--ids", os.path.join(work, "bf16.ids"),
                   "--text", args.text, "--seq", str(args.seq), "--dump-seqs", str(args.sequences), "--score-from", str(score_from),
                   "--out", os.path.join(work, "hf.f16"), "--dtype", args.hf_dtype, "--bos", "auto"] + (["--prefix", args.prefix] if args.prefix is not None else [])
        output = run(command + (["--device", args.hf_device] if args.hf_device else []), log=os.path.join(work, "hf.log"))
        hf_ppl = float(re.search(r"PPL ([0-9.]+); vocab", output).group(1))
        figures["transformers"] = {"ids": "ids: the first" in output and "MISMATCH" not in output, "ppl": hf_ppl, "dtype": args.hf_dtype} | compare("hf", "bf16", vocab)

    with open(os.path.join(work, f"{args.model}.json"), "w") as f:
        json.dump(figures, f, indent=2)

    def number(value, digits=4):
        return "-" if value is None else (f"{value:.{digits}f}" if value >= 1e-3 or value == 0 else f"{value:.2e}")

    print(f"\n{args.model} ({figures['source']}): {args.sequences} contexts of {args.seq} tokens, the second half of each scored\n")
    print("| variant | PPL | KL mean | KL median | KL 99 % | top-1 % | llama.cpp PPL | llama.cpp KL mean | llama.cpp KL 99 % | llama.cpp top-1 % |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, mine in figures["sharplight"].items():
        theirs = figures["llama"].get(name, {})
        print(f"| {name} | {number(mine['ppl'])} | {number(mine.get('kl'))} | {number(mine.get('klMedian'))} | {number(mine.get('kl99'))} | "
              f"{number(mine.get('top1'), 2)} | {number(theirs.get('ppl'))} | {number(theirs.get('kl'))} | {number(theirs.get('kl99'))} | {number(theirs.get('top1'), 2)} |")
    if figures["llamaInSharplight"]:
        print("\nllama.cpp's GGUFs run by PplBench against the same BF16 dump (same engine: the quantizers compared)\n")
        print("| variant | PPL | KL mean | KL median | KL 99 % | top-1 % | Sharplight package PPL | Sharplight package KL mean |")
        print("|---|---|---|---|---|---|---|---|")
        for name, theirs in figures["llamaInSharplight"].items():
            mine = figures["sharplight"].get(name, {})
            print(f"| {name} | {number(theirs['ppl'])} | {number(theirs.get('kl'))} | {number(theirs.get('klMedian'))} | {number(theirs.get('kl99'))} | "
                  f"{number(theirs.get('top1'), 2)} | {number(mine.get('ppl'))} | {number(mine.get('kl'))} |")
    if figures["transformers"]:
        t = figures["transformers"]
        print(f"\ntransformers ({t['dtype']}) vs the BF16 package: ids {'match' if t['ids'] else 'DIFFER'}, PPL {t['ppl']:.4f} vs {figures['sharplight']['bf16']['ppl']:.4f}, "
              f"KL mean {number(t['kl'])} (99 % {number(t['kl99'])}), top-1 {t['top1']:.2f} %")

    if not args.keep:
        for path in glob.glob(os.path.join(work, "*.f16")) + glob.glob(os.path.join(work, "llama-bf16.*")):
            os.remove(path)


if __name__ == "__main__":
    main()
