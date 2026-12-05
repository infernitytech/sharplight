#!/usr/bin/env python3
"""Nightly full test run of main for one machine class, with first-bad-merge search for new failures (#1064, docs/nightly-tests.md).

Per-issue work runs only the affected tests (tools/affected-tests.py, CLAUDE.md "Test policy"); this job runs the complete suites once
a night instead:

  1. updates a worktree of its own to origin/main (never the agent workspaces),
  2. builds the class's test projects and runs every suite through tools/xunit-run.py with a result XML,
  3. compares the failed tests with the previous run's (state.json in the work folder),
  4. for each new failure, runs only that test on the first-parent merges between the last commit it passed on and now (binary
     search, one build of the suite per probe) to find the first bad merge,
  5. writes report.md and new-failures.json (one issue draft per new failure: title, body with the failure, the first bad merge and the
     command that reproduces it; a suite without test results — build failed, no result XML, 0 tests — gets one draft when it breaks
     and a WARNING in the report, #1380) into runs/<date>-<commit>/, and
  6. files the drafts: with SHARPLIGHT_NIGHTLY_FILE_ISSUE set it runs that command once per new failure (title as the argument, body
     on stdin); with --upload it puts them into the artifact store as nightly/new-failures/<date>-<class>-<host>.json, where agent
     sessions pick them up with tools/nightly/file-pending.py and file them with create_issue (#1360, docs/nightly-tests.md).

usage: python3 tools/nightly/run.py --class cpu|cuda|vulkan|metal [--workdir DIR] [--ref origin/main] [--suites A,B]
                                     [--no-bisect] [--max-probes N] [--suite-timeout MIN] [--upload] [--state-store] [--dry-run]

Classes (what CI already covers is noted: ci.yml runs every CPU suite on a hosted ubuntu runner without model assets, and the CUDA
code generation; macos.yml runs the Metal unit tests and the MoltenVK suites on hosted M1 runners weekly and on Metal / MoltenVK / Cpu
pushes):
  cpu     every suite but Cuda.Tests CPU-only (GPUs hidden) with the machine's ~/models: the model-asset cases CI skips, the ONNX
          conformance runner and the Vulkan / Metal code-generation tests (no device needed).
  cuda    the kernel suite (Sharplight.Vulkan.Tests) on SHARPLIGHT_TEST_PROVIDER=cuda, Sharplight.Cuda.Tests and the GPU cases of the
          mixed model suites.
  vulkan  the same on Vulkan (NVIDIA / RADV).
  metal   macOS: Sharplight.Metal.Tests, the kernel suite and the mixed suites on Metal (MoltenVK stays with macos.yml).
Every class runs from a timer on its machine (#1360): tools/nightly/when-idle.py waits for the start window and an idle GPU, then runs
this script with --upload --state-store. SHARPLIGHT_NIGHTLY_STORE_DIR=<folder> replaces the artifact store with a local folder.
The big suites (BIG_SUITES) run in a systemd-run --user scope capped at 24 GB (#430) when a probe scope starts; without a user session
bus (containers) they run uncapped and the report says so (#1380). SERIAL_SUITES run one test class at a time (-maxThreads 1, #1130).
"""

import argparse
import datetime
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store as artifact_store  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

# Suites with GPU cases besides the provider suites (they run the GPU in SHARPLIGHT_TEST_PROVIDER, tests/Shared/TestGpu.cs).
MIXED_GPU_SUITES = [
    "Sharplight.AudioModels.Tests", "Sharplight.Embeddings.Tests", "Sharplight.Families.Tests", "Sharplight.ImageGeneration.Tests",
    "Sharplight.Import.HuggingFace.Tests", "Sharplight.Import.Onnx.Tests", "Sharplight.Serving.Tests", "Sharplight.Speech.Tests",
    "Sharplight.TextToSpeech.Tests", "Sharplight.TimeSeries.Tests", "Sharplight.Vision.Tests",
]
# create_issue fields of a filed draft per class: the GPU classes' issues go to a machine of the same kind (docs/nightly-tests.md).
CLASS_REQUIRES = {"cpu": [], "cuda": ["gpu", "cuda"], "vulkan": ["gpu", "nvidia"], "metal": ["gpu", "macos"]}
CPU_ONLY_ENV = {"VK_DRIVER_FILES": "/nonexistent.json", "CUDA_VISIBLE_DEVICES": ""}
BIG_SUITES = {"Sharplight.Families.Tests", "Sharplight.Vision.Tests", "Sharplight.Speech.Tests", "Sharplight.ImageGeneration.Tests",
              "Sharplight.AudioModels.Tests", "Sharplight.TextToSpeech.Tests"}
# Suites whose test classes each load multi-GB models and keep them for the class: one class at a time, or the parallel classes
# together pass the 24 GB cap (#1130, fedora-ws peak RSS per class: MusicGenTests 20.8 GB with musicgen-small / stereo-small / melody;
# MoshiTests 22.5, Qwen3TtsGgufTests 18.0, MiniCpmoTtsTests 12.2, ChatterboxCloningTests 10.4).
# Speech (#1633): its parallel classes peaked at 24.2 GB RSS on 2026-12-04 (passed, 3:05) and were OOM-killed in the scope on 2026-12-05
# (exit 137 after 1:09, 28.7 GB RSS, GigaAM loads "has no room" at 24.0 GB) once #1539 added more speech checkpoints to ~/models.
# Vision (#1634): its parallel classes peaked at 24.05 GB RSS on 2026-12-04 (passed, 29:45 wall for 29:42 of summed test time, so the
# parallelism bought nothing) and were OOM-killed in the scope on 2026-12-05 (exit 137 after 11:43, 24.02 GB, during MiniCpmVVisionTests).
SERIAL_SUITES = {"Sharplight.AudioModels.Tests", "Sharplight.Speech.Tests", "Sharplight.TextToSpeech.Tests", "Sharplight.Vision.Tests"}
MEMORY_CAP = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=24G", "-p", "MemorySwapMax=0"]


def all_suites(root):
    return sorted(p.name for p in (root / "tests").iterdir() if p.is_dir() and any(p.glob("*.csproj")))


def class_plan(name, root):
    """(suites, environment) of a machine class."""
    if name == "cpu":
        # The GPU suites' code-generation tests run without a device; ci.yml covers Cuda.Tests' already.
        return [s for s in all_suites(root) if s != "Sharplight.Cuda.Tests"], dict(CPU_ONLY_ENV)
    if name == "cuda":
        return ["Sharplight.Vulkan.Tests", "Sharplight.Cuda.Tests"] + MIXED_GPU_SUITES, \
            {"SHARPLIGHT_TEST_PROVIDER": "cuda", "SHARPLIGHT_TEST_CUDA": "1"}
    if name == "vulkan":
        return ["Sharplight.Vulkan.Tests"] + MIXED_GPU_SUITES, {"SHARPLIGHT_TEST_PROVIDER": "vulkan"}
    if name == "metal":
        return ["Sharplight.Metal.Tests", "Sharplight.Vulkan.Tests"] + MIXED_GPU_SUITES, {"SHARPLIGHT_TEST_PROVIDER": "metal"}
    raise SystemExit(f"unknown class {name}")


def vulkan_pinning(env):
    """(SHARPLIGHT_VK_DEVICES value or None, note) for a GPU class: Vulkan ignores CUDA_VISIBLE_DEVICES, and the tests' default device
    is the first discrete GPU (tests/Shared/TestGpu.cs), so a session handed GPU 1 of two would run on GPU 0 (#1288). Maps every
    visible CUDA GPU to its Vulkan enumeration index by UUID (nvidia-smi index/uuid, vulkaninfo --summary deviceUUID)."""
    if os.environ.get("SHARPLIGHT_VK_DEVICES"):
        return None, f"Vulkan devices: SHARPLIGHT_VK_DEVICES={os.environ['SHARPLIGHT_VK_DEVICES']} (set by the caller)"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return None, "Vulkan devices: not pinned (CUDA_VISIBLE_DEVICES unset: the tests take the first discrete GPU)"
    wanted = [v.strip() for v in visible.split(",") if v.strip()]
    if not wanted:
        return None, "Vulkan devices: not pinned (CUDA_VISIBLE_DEVICES is empty: no GPU assigned)"
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True,
                             check=True, timeout=60).stdout
        summary = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=120,
                                 env={k: v for k, v in {**os.environ, **env}.items() if k != "SHARPLIGHT_VK_DEVICES"}).stdout
    except (OSError, subprocess.SubprocessError) as error:
        return None, f"WARNING: Vulkan devices NOT pinned, CUDA_VISIBLE_DEVICES={visible} could not be mapped ({error}); set SHARPLIGHT_VK_DEVICES"
    cuda = {}  # nvidia-smi index and UUID (both forms CUDA_VISIBLE_DEVICES accepts) -> lower-case UUID without the GPU- prefix
    for line in smi.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            uuid = parts[1].lower().removeprefix("gpu-")
            cuda[parts[0]] = uuid
            cuda[parts[1].lower()] = uuid
    vulkan = {}  # deviceUUID -> Vulkan enumeration index (vulkaninfo's GPU<n> is the loader's order, as in VulkanProvider)
    blocks = re.split(r"^GPU(\d+):", summary, flags=re.MULTILINE)
    for index, block in zip(blocks[1::2], blocks[2::2]):
        found = re.search(r"deviceUUID\s*=\s*([0-9a-fA-F-]+)", block)
        if found:
            vulkan[found.group(1).lower()] = int(index)
    indices, pairs = [], []
    for entry in wanted:
        key = entry.lower()
        # A UUID may be abbreviated (CUDA accepts any unique prefix such as GPU-97e4b63b).
        uuid = cuda.get(key) or next((u for k, u in cuda.items() if k.startswith("gpu-") and key.startswith("gpu-") and k.startswith(key)), None)
        index = vulkan.get(uuid) if uuid else None
        if index is None:
            return None, (f"WARNING: Vulkan devices NOT pinned, CUDA GPU {entry} has no Vulkan device with its UUID "
                          f"(nvidia-smi: {smi.strip()!r}); set SHARPLIGHT_VK_DEVICES")
        indices.append(index)
        pairs.append(f"CUDA {entry} -> Vulkan {index} ({uuid})")
    value = ",".join(str(i) for i in indices)
    return value, f"Vulkan devices: SHARPLIGHT_VK_DEVICES={value} from CUDA_VISIBLE_DEVICES={visible}: " + "; ".join(pairs)


def memory_cap(run=subprocess.run, system=platform.system, which=shutil.which):
    """(command prefix, note) for the big suites: a systemd-run --user scope with a 24 GB memory cap (#430) where one can be started.
    Without a user session bus (9031898e6dc8's container: "Failed to connect to bus: No medium found") every wrapped suite exited 1
    in 0 s with no results (#1380), so the cap is probed once with `true` and the suites run uncapped when it fails."""
    if system() != "Linux":
        return [], None
    if not which("systemd-run"):
        return [], "WARNING: no systemd-run: the big suites run without the 24G memory cap"
    try:
        probe = run([*MEMORY_CAP, "true"], capture_output=True, text=True, timeout=60)
        if probe.returncode == 0:
            return list(MEMORY_CAP), None
        reason = (probe.stderr or probe.stdout or "").strip().splitlines()
        reason = reason[-1] if reason else f"exit {probe.returncode}"
    except (OSError, subprocess.SubprocessError) as error:
        reason = str(error)
    return [], f"WARNING: systemd-run --user --scope does not work here ({reason}): the big suites run without the 24G memory cap"


def tmpfs_warning(path):
    """A warning when path lies on a tmpfs (fedora-ws's /tmp is small: the worktree, the builds and the test scratch won't fit)."""
    if not Path("/proc/mounts").exists():
        return None
    resolved = Path(path).resolve()
    best, fstype = "", ""
    for line in Path("/proc/mounts").read_text().splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        mount = fields[1].replace("\\040", " ")
        if (resolved == Path(mount) or Path(mount) in resolved.parents) and len(mount) > len(best):
            best, fstype = mount, fields[2]
    if fstype != "tmpfs":
        return None
    free = shutil.disk_usage(best).free / 2 ** 30
    return (f"WARNING: the work folder {resolved} is on a tmpfs ({best}, {free:.0f} GiB free); the worktree, the builds and the test "
            f"scratch may not fit. Set SHARPLIGHT_SCRATCH to a disk-backed folder (or pass --workdir).")


def sh(command, cwd, env=None, log=None, timeout=None):
    """Runs a command; returns its exit code. Output goes to log (a path) or through."""
    print(f"$ {' '.join(shlex.quote(c) for c in command)}", flush=True)
    merged = {**os.environ, **(env or {})}
    if log:
        with open(log, "a") as out:
            out.write(f"$ {' '.join(command)}\n")
            out.flush()
            return subprocess.run(command, cwd=cwd, env=merged, stdout=out, stderr=subprocess.STDOUT, timeout=timeout).returncode
    return subprocess.run(command, cwd=cwd, env=merged, timeout=timeout).returncode


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def checkout(worktree, commit):
    """Detached checkout of commit in the worktree (created from this repository on first use)."""
    if not (worktree / ".git").exists():
        worktree.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(worktree), commit], check=True)
    else:
        subprocess.run(["git", "-C", str(worktree), "checkout", "--quiet", "--force", "--detach", commit], check=True)
        subprocess.run(["git", "-C", str(worktree), "clean", "-fdq", "-e", "bin/", "-e", "obj/", "-e", "native/*/out/"], check=True)


def build(worktree, suites, log):
    failed = []
    for suite in suites:
        if sh(["nice", "-n", "10", "dotnet", "build", f"tests/{suite}", "-c", "Release"], worktree, log=log) != 0:
            failed.append(suite)
    return failed


def run_suite(worktree, suite, env, result_xml, log, timeout_minutes, filters=(), cap=()):
    """Runs one suite; cap = memory_cap()'s prefix, used for the BIG_SUITES."""
    command = ["dotnet", "run", "--project", f"tests/{suite}", "-c", "Release", "--no-build", "--",
               "-result-xml", str(result_xml), *filters]
    if suite in SERIAL_SUITES:
        command += ["-maxThreads", "1"]
    if suite in BIG_SUITES and cap:
        command = [*cap, *command]
    wrapped = ["python3", str(worktree / "tools/xunit-run.py"), "--timeout", str(timeout_minutes), suite, "nice", "-n", "10", *command]
    started = time.time()
    code = sh(wrapped, worktree, env=env, log=log)
    return code, time.time() - started


def results(result_xml):
    """{test key: failure message} of the failed tests, and the count of all tests; None when there is no result file."""
    if not result_xml.exists():
        return None, 0
    root = ET.parse(result_xml).getroot()
    failed = {}
    total = 0
    for test in root.iter("test"):
        total += 1
        if test.get("result") == "Fail":
            failure = test.find("failure")
            message = "".join(failure.itertext()).strip() if failure is not None else ""
            failed[f"{test.get('type')}.{test.get('method')}"] = (test.get("name"), message)
    return failed, total


def no_results(result):
    """True for a suite result without test results: build failed, no result XML or a result XML with 0 tests."""
    return bool(result.get("status")) or result.get("failed") is None or not result.get("total")


def log_tail(log, suite, lines=15):
    """The last lines of the suite's run in run.log: its own section, from its last `$ ... <suite> ...` command line up to the
    next `$ ` command line (#1418: not the following suites' output), without xUnit's `[SKIP]` lines and their indented reasons."""
    try:
        text = Path(log).read_text(errors="replace").splitlines()
    except OSError:
        return ""
    start = max((i for i, line in enumerate(text) if line.startswith("$ ") and f" {suite} " in line), default=None)
    if start is None:
        return ""
    end = next((i for i in range(start + 1, len(text)) if text[i].startswith("$ ")), len(text))
    kept, skip_indent = [], None
    for line in text[start + 1:end]:
        indent = len(line) - len(line.lstrip())
        if skip_indent is not None and line.strip() and indent > skip_indent:
            continue  # the reason lines of a [SKIP] line
        skip_indent = None
        if "[SKIP]" in line:
            skip_indent = indent
            continue
        kept.append(line)
    return "\n".join(kept[-lines:])


def broken_suite_draft(machine_class, suite, result, head, log, env):
    """The issue draft of a suite that produced no test results (#1380)."""
    why = result.get("status") or f"exit {result.get('exit')} after {result.get('seconds', 0) / 60:.1f} min, " + \
        ("no result XML" if result.get("failed") is None else "0 tests in the result XML")
    reproduce = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items() if k != "SHARPLIGHT_VK_DEVICES") + \
        f" python3 tools/nightly/run.py --class {machine_class} --suites {suite} --no-bisect"
    body = "\n".join([
        f"The nightly `{machine_class}` run ({platform.node()}, main {head[:9]}) got no test results from `{suite}` ({why}), so none "
        "of its failures are known.", "", "End of its output in run.log:", "", "```", log_tail(log, suite) or "(none)", "```", "",
        f"Reproduce: `{reproduce}`", "",
        "Filed by tools/nightly/run.py (#1380) once per breakage; the suite is drafted again only after it produced results in between.",
    ])
    return {"test": suite, "search": f"{suite} no test results", "suite": suite,
            "title": f"Nightly {machine_class}: {suite} produced no test results on {platform.node().split('.')[0]} ({why})",
            "body": body, "first_bad": None, "issues": [], "priority": "high", "labels": ["nightly"],
            "requires": CLASS_REQUIRES[machine_class]}


def first_parent_commits(worktree, good, bad):
    """Commits on main's first-parent line after good up to bad, oldest first."""
    out = git(worktree, "rev-list", "--first-parent", "--reverse", f"{good}..{bad}")
    return out.split() if out else []


def bisect(worktree, suite, env, tests, good, bad, work, log, max_probes, timeout_minutes, cap=()):
    """{test: (first bad commit, last good commit, exact)} for tests failing at bad and passing at good, None for a test that passes
    when probed alone at bad (#1637): it failed only in the full run (memory pressure, an interaction between tests), so no commit is
    to blame. bad is probed first; before #1637 it was assumed to fail, and a bisect whose probes all passed blamed the newest commit."""
    commits = first_parent_commits(worktree, good, bad)
    if not commits or commits[-1] != bad:
        commits.append(bad)
    cache = {}

    def probe(commit):
        """The failed tests at commit, or None when unknown (unbuildable, or the run left no result XML)."""
        if commit not in cache:
            checkout(worktree, commit)
            if build(worktree, [suite], log):
                cache[commit] = None
            else:
                xml = work / f"probe-{commit[:12]}-{suite}.xml"
                filters = [arg for test in tests for arg in ("-method", test)]
                run_suite(worktree, suite, env, xml, log, timeout_minutes, filters, cap)
                failed, _ = results(xml)
                cache[commit] = None if failed is None else set(failed)
        return cache[commit]

    at_bad = probe(bad)  # None (no result): the failure is not disproved, bisect as before
    found = {}
    for test in tests:
        if at_bad is not None and test not in at_bad:
            found[test] = None
            continue
        lo, hi = -1, len(commits) - 1  # commits[hi] fails; lo = last known good index (-1 = good)
        probes = 0
        while hi - lo > 1 and probes < max_probes:
            mid = (lo + hi) // 2
            state = probe(commits[mid])
            probes += 1
            if state is None:  # skip unknown commits towards the bad end
                lo_try = mid + 1
                if lo_try >= hi:
                    break
                state = probe(commits[lo_try])
                mid = lo_try
            if test in (state or set()):
                hi = mid
            else:
                lo = mid
        exact = hi - lo <= 1
        found[test] = (commits[hi], commits[lo] if lo >= 0 else good, exact)
    checkout(worktree, bad)
    return found


MEMORY_MARKERS = ("InsufficientMemoryException", "has no room", "OutOfMemoryException", "out of memory")


def full_run_only_draft(machine_class, suite, failures, head, suite_results, log):
    """One draft for the tests of a suite that failed in the full run but passed when probed alone at head (#1637): an OOM night is one
    issue, not one per test. failures: {test: (display name, message)}."""
    messages = {}
    for _, message in failures.values():
        first = (message.splitlines() or ["(no message)"])[0].strip()
        first = re.sub(r"\d+(\.\d+)?", "N", first)[:200]  # sizes and counts differ per test: group by the shape of the message
        messages[first] = messages.get(first, 0) + 1
    killed = {s: r for s, r in suite_results.items() if r.get("exit") == 137 or no_results(r)}
    memory = any(m in message for _, message in failures.values() for m in MEMORY_MARKERS) or \
        any(r.get("exit") == 137 for r in suite_results.values())
    host = platform.node().split(".")[0]
    n = len(failures)
    lines = [
        f"The nightly `{machine_class}` run ({platform.node()}, main {head[:9]}) had {n} failing tests in `{suite}` that pass when run "
        f"on their own at {head[:9]} (one probe with all of them as `-method` filters), so they are not a regression of a commit and "
        "were not bisected.", "",
    ]
    if memory:
        lines += ["**Memory pressure on the host** is the likely cause: " + (
            "the failures are out-of-memory errors" if any(m in message for _, message in failures.values() for m in MEMORY_MARKERS)
            else "a suite of the same run was killed (exit 137)") + ".", ""]
    lines += ["Failure messages (first line, numbers replaced by N):", "", "| count | message |", "|---|---|"]
    lines += [f"| {count} | `{message.replace('|', '/')}` |" for message, count in sorted(messages.items(), key=lambda kv: -kv[1])]
    lines += ["", "Tests:", ""] + [f"- `{name}`" for name, _ in sorted(failures.values())[:60]]
    if n > 60:
        lines.append(f"- ... and {n - 60} more")
    if killed:
        lines += ["", "Suites of the same run without results:", ""] + [
            f"- {s}: " + (r.get("status") or f"exit {r.get('exit')} after {r.get('seconds', 0) / 60:.1f} min") for s, r in killed.items()]
    lines += ["", "Look at what else ran (memory cap, test parallelism, leaks across classes) rather than at the merges; the run folder "
              f"has run.log and the probe result `probe-{head[:12]}-{suite}.xml`.", "",
              "Filed by tools/nightly/run.py (#1637) once per suite and night."]
    return {"test": suite, "search": f"{suite} failed only in the full run", "suite": suite,
            "title": f"Nightly {machine_class}: {n} tests of {suite} failed only in the full run on {host} "
                     f"(pass in isolation at {head[:9]})" + (", memory pressure" if memory else ""),
            "body": "\n".join(lines), "first_bad": None, "issues": [], "priority": "medium", "labels": ["nightly"],
            "requires": CLASS_REQUIRES[machine_class]}


def merge_issues(worktree, commit):
    """The first-parent commit's subject and the issue numbers of the commits it brought into main (a merge of an issue branch
    that itself merged main brings in other issues' commits too, which the subject alone hides)."""
    subject = git(worktree, "log", "-1", "--format=%s", commit)
    brought = git(worktree, "log", "--no-merges", "--format=%s", f"{commit}^1..{commit}").splitlines() or [subject]
    issues = []
    for line in brought:
        for match in re.finditer(r"issue[- ]#?(\d+)|\(#(\d+)\)", line):
            number = int(match.group(1) or match.group(2))
            if number not in issues:
                issues.append(number)
    return subject, issues


def upload_run(store, run_dir, drafts, machine_class, stamp, host, head):
    """Puts the run folder and, when there are new failures, the issue drafts into the artifact store (#1360). The drafts get a name
    of their own so that tools/nightly/file-pending.py finds them without unpacking run folders."""
    if drafts:
        name = f"nightly/new-failures/{stamp}-{machine_class}-{host}.json"
        store.put(run_dir / "new-failures.json", name,
                  f"nightly {machine_class} issue drafts on {host}, main {head[:9]}: {len(drafts)} new failures")
    store.put(run_dir, f"nightly/{machine_class}-{stamp}-{host}", f"nightly {machine_class} run on {host}, main {head[:9]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--class", dest="machine_class", required=True, choices=("cpu", "cuda", "vulkan", "metal"))
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--ref", default="origin/main")
    parser.add_argument("--suites", help="comma-separated suite names instead of the class's list")
    parser.add_argument("--no-bisect", action="store_true")
    parser.add_argument("--max-probes", type=int, default=8)
    parser.add_argument("--suite-timeout", type=float, default=float(os.environ.get("SHARPLIGHT_NIGHTLY_SUITE_TIMEOUT") or 90),
                        help="minutes per suite (default SHARPLIGHT_NIGHTLY_SUITE_TIMEOUT, else 90; the kernel suite on CUDA takes "
                             "over 90 on 9031898e6dc8's EPYC, #1360)")
    parser.add_argument("--upload", action="store_true",
                        help="upload the run folder (nightly/<class>-<date>-<host>.tar.gz) and the issue drafts "
                             "(nightly/new-failures/<date>-<class>-<host>.json) to the artifact store")
    parser.add_argument("--state-store", action="store_true",
                        help="keep state.json in the artifact store as nightly/state/<class>-<host>.json (the baseline survives a lost "
                             "work folder and a move to another work folder)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    options = parser.parse_args()

    scratch = Path(os.environ.get("SHARPLIGHT_SCRATCH") or "/tmp/sharplight")
    work = options.workdir or scratch / "nightly" / options.machine_class
    worktree = work / "src"
    suites, env = class_plan(options.machine_class, REPO)
    if options.suites:
        suites = options.suites.split(",")
    notes = []
    if options.machine_class in ("cuda", "vulkan"):
        # The cuda class runs Vulkan rows too (the mixed suites' Vulkan cases, Vulkan.Tests' cross-provider checks).
        devices, note = vulkan_pinning(env)
        if devices:
            env["SHARPLIGHT_VK_DEVICES"] = devices
        notes.append(note)
    warning = tmpfs_warning(next(p for p in [work, *work.parents] if p.exists()))
    if warning:
        notes.append(warning)
    cap, cap_note = memory_cap() if any(s in BIG_SUITES for s in suites) else ([], None)
    if cap_note:
        notes.append(cap_note)
    for note in notes:
        print(note, file=sys.stderr if note.startswith("WARNING") else sys.stdout, flush=True)
    if options.dry_run:
        print(f"class {options.machine_class}: {len(suites)} suites, env {env}\n  " + "\n  ".join(suites))
        return 0

    subprocess.run(["git", "-C", str(REPO), "fetch", "--quiet", "origin"], check=True)
    head = git(REPO, "rev-parse", options.ref)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d")
    run_dir = work / "runs" / f"{stamp}-{head[:9]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / "run.log"
    with open(log, "a") as out:
        out.write("".join(note + "\n" for note in notes))
    state_file = work / "state.json"
    host = platform.node().split(".")[0]
    state_artifact = f"nightly/state/{options.machine_class}-{host}.json"
    store = artifact_store.open_store()
    if options.state_store and store.available():
        # The store's copy wins: the last run on this host may have used another work folder. None yet = a first run (baseline).
        fetched = work / "state.fetched.json"
        if store.get(state_artifact, fetched):
            fetched.replace(state_file)
    state = json.loads(state_file.read_text()) if state_file.exists() else {"tests": {}, "suites": {}}

    checkout(worktree, head)
    build_failed = build(worktree, suites, log)
    suite_results = {}
    current = {}  # test -> (display name, message, suite)
    for suite in suites:
        if suite in build_failed:
            suite_results[suite] = {"status": "build failed"}
            continue
        xml = run_dir / f"{suite}.xml"
        code, seconds = run_suite(worktree, suite, env, xml, log, options.suite_timeout, cap=cap)
        failed, total = results(xml)
        suite_results[suite] = {"exit": code, "seconds": round(seconds), "total": total,
                                "failed": None if failed is None else len(failed)}
        for test, (name, message) in (failed or {}).items():
            current[test] = (name, message, suite)

    # New failures: tests that passed (or did not exist) in a previous run whose suite ran.
    known = state["tests"]
    new = {t: v for t, v in current.items() if known.get(t, {}).get("status") != "fail"
           and state["suites"].get(v[2], {}).get("last_commit")}
    first_run = {t: v for t, v in current.items() if not state["suites"].get(v[2], {}).get("last_commit")}
    culprits = {}
    if new and not options.no_bisect:
        by_suite = {}
        for test, (_, _, suite) in new.items():
            by_suite.setdefault(suite, []).append(test)
        for suite, tests in by_suite.items():
            good = state["suites"][suite]["last_commit"]
            culprits.update(bisect(worktree, suite, env, tests, good, head, run_dir, log, options.max_probes, options.suite_timeout,
                                   cap))

    # Tests that passed when probed alone at head (#1637): one draft per suite, not bisected, not recorded as failing.
    isolated = {t for t in new if t in culprits and culprits[t] is None}
    drafts = []
    for suite in sorted({new[t][2] for t in isolated}):
        failures = {t: new[t][:2] for t in sorted(isolated) if new[t][2] == suite}
        drafts.append(full_run_only_draft(options.machine_class, suite, failures, head, suite_results, log))
    for test, (name, message, suite) in sorted(new.items()):
        if test in isolated:
            continue
        bad, good, exact = culprits.get(test, (None, state["suites"][suite]["last_commit"], False))
        subject, issues = merge_issues(worktree, bad) if bad else ("", [])
        issue = issues[0] if len(issues) == 1 else None
        mentioned = ", ".join(f"#{n}" for n in issues)
        where = (f"first bad merge {bad[:9]} \"{subject}\"" + ("" if exact else " (range not narrowed fully)")) if bad \
            else f"between {good[:9]} and {head[:9]} (not bisected)"
        short = test.rsplit(".", 2)[-2:]
        title = f"Nightly {options.machine_class}: {'.'.join(short)} fails on main" + (f" since #{issue}" if issue else f" since {bad[:9]} (merged {len(issues)} issues)" if bad and issues else "")
        # SHARPLIGHT_VK_DEVICES is this session's GPU: another machine (or session) picks its own.
        reproduce = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items() if k != "SHARPLIGHT_VK_DEVICES") + \
            f" dotnet run --project tests/{suite} -c Release --no-build -- -method \"{test}\""
        body = "\n".join([
            f"The nightly `{options.machine_class}` run ({platform.node()}, main {head[:9]}) has a new failure in `{suite}`:",
            "", f"`{name}`", "", "```", "\n".join(message.splitlines()[:30]), "```", "",
            f"It passed on {good[:9]}; {where}." + (f" It brought in the commits of {mentioned}." if issues else ""),
            "", f"Reproduce: `{reproduce}`", "",
            "Filed by tools/nightly/run.py (#1064). Fix the test or the code; if the first bad merge is wrong (flaky test), say so here.",
        ])
        drafts.append({"test": test, "suite": suite, "title": title, "body": body, "first_bad": bad, "issues": issues,
                       "priority": "high", "labels": ["nightly"], "requires": CLASS_REQUIRES[options.machine_class]})

    # Suites without results (build failed, no result XML, 0 tests: a runner that could not start, a timeout) hide every failure in
    # them, so they are drafted like a failure, once per breakage (#1380).
    broken = {suite: result for suite, result in suite_results.items() if no_results(result)}
    for suite, result in broken.items():
        if state["suites"].get(suite, {}).get("broken_since"):
            continue  # filed when it broke
        drafts.append(broken_suite_draft(options.machine_class, suite, result, head, log, env))

    # Update the state: a suite that ran records the commit; each of its tests records its status. A broken suite keeps its last
    # good commit (the baseline of its tests) and records since when it is broken.
    ran = {suite for suite in suite_results if suite not in broken}
    for suite in ran:
        state["suites"][suite] = {"last_commit": head, **suite_results[suite]}
    for suite in broken:
        entry = state["suites"].setdefault(suite, {})
        entry["broken_since"] = entry.get("broken_since") or head
    for test, (_, _, suite) in current.items():
        if test in isolated:
            continue  # keeps its previous status: a later failure is new again and probed again
        known[test] = {"status": "fail", "suite": suite, "since": known.get(test, {}).get("since", head)}
    for test, entry in known.items():
        if entry["status"] == "fail" and test not in current and entry.get("suite") in ran:
            known[test] = {"status": "pass", "suite": entry["suite"], "fixed_at": head}
    state_file.write_text(json.dumps(state, indent=1))
    if options.state_store and store.available():
        store.put(state_file, state_artifact, f"nightly {options.machine_class} state on {host}, main {head[:9]}")

    lines = [f"# Nightly {options.machine_class} run on {platform.node()}, main {head[:9]} ({stamp})", "",
             *notes, *([""] if notes else [])]
    if broken:
        lines += [f"WARNING: {len(broken)} of {len(suite_results)} suites produced no test results; their failures are unknown: "
                  + ", ".join(broken), ""]
    lines += ["| suite | tests | failed | minutes | |", "|---|---|---|---|---|"]
    for suite, result in suite_results.items():
        failed = result.get("failed")
        status = result.get("status", "") or f"exit {result.get('exit')}"
        if suite in broken and not result.get("status"):
            status = f"**no results** ({status})"
        lines.append(f"| {suite} | {result.get('total', '')} | {'' if failed is None else failed} | "
                     f"{result.get('seconds', 0) / 60:.1f} | {status} |")
    test_drafts = [d for d in drafts if d["test"] != d["suite"]]
    isolated_drafts = [d for d in drafts if d["test"] == d["suite"] and d["suite"] not in broken]
    lines += ["", f"New failures: {len(test_drafts)}" + (" (of the suites with results only)" if broken else "")] + \
        [f"- {d['title']}" for d in test_drafts]
    if isolated_drafts:
        lines += ["", f"Failed only in the full run (pass in isolation at {head[:9]}, not bisected): {len(isolated)} tests"] + \
            [f"- {d['title']}" for d in isolated_drafts]
    if broken:
        suite_drafts = [d for d in drafts if d not in test_drafts and d not in isolated_drafts]
        lines += ["", f"Suites without results: {len(broken)} ({len(suite_drafts)} newly broken, filed; the rest filed before)"] + \
            [f"- {suite}: {result.get('status') or 'exit ' + str(result.get('exit'))}" for suite, result in broken.items()]
    if first_run:
        lines += ["", f"Failures on the first run of their suite (no baseline, not filed): {len(first_run)}"] + \
                 [f"- {v[0]}" for v in sorted(first_run.values())[:50]]
    still = [t for t in current if t not in new and t not in first_run]
    if still:
        lines += ["", f"Still failing (filed before): {len(still)}"] + [f"- {t}" for t in sorted(still)[:50]]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    (run_dir / "new-failures.json").write_text(json.dumps(drafts, indent=1))
    print("\n".join(lines))
    print(f"\nrun folder: {run_dir}\ndrafts: {run_dir / 'new-failures.json'} ({len(drafts)})")

    hook = os.environ.get("SHARPLIGHT_NIGHTLY_FILE_ISSUE")
    if hook:
        for draft in drafts:
            subprocess.run([*shlex.split(hook), draft["title"]], input=draft["body"], text=True)
    if options.upload and store.available():
        upload_run(store, run_dir, drafts, options.machine_class, stamp, host, head)
    return 1 if drafts or build_failed or broken else 0


if __name__ == "__main__":
    sys.exit(main())
