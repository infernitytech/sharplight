#!/usr/bin/env python3
"""Nightly full test run of main for one machine class, with first-bad-merge search for new failures (#1064, docs/nightly-tests.md).

Per-issue work runs only the affected tests (tools/affected-tests.py, CLAUDE.md "Test policy"); this job runs the complete suites once
a night instead:

  1. updates a worktree of its own to origin/main (never the agent workspaces),
  2. builds the class's test projects and runs every suite through tools/xunit-run.py with a result XML,
  3. compares the failed tests with the previous run's (state.json in the work folder),
  4. for each new failure, runs only that test on the first-parent merges between the last commit it passed on and now (binary
     search, one build of the suite per probe) to find the first bad merge; only a pass is good, a skip / OOM / other exception is
     inconclusive and leaves the merge unknown rather than blamed (#2168),
  5. writes report.md and new-failures.json (one issue draft per new failure: title, body with the failure, the first bad merge and the
     command that reproduces it; a suite without test results — build failed, no result XML, 0 tests — gets one draft when it breaks
     and a WARNING in the report, #1380) into runs/<date>-<commit>/, and
  6. files the drafts: with SHARPLIGHT_NIGHTLY_FILE_ISSUE set it runs that command once per new failure (title as the argument, body
     on stdin); with --upload it puts them into the artifact store as nightly/new-failures/<date>-<class>-<host>.json, where agent
     sessions pick them up with tools/nightly/file-pending.py and file them with create_issue (#1360, docs/nightly-tests.md).

usage: python3 tools/nightly/run.py --class cpu|cuda|vulkan|metal [--workdir DIR] [--ref origin/main] [--suites A,B]
                                     [--no-bisect] [--max-probes N] [--suite-timeout MIN] [--upload] [--state-store] [--dry-run]
                                     [--foreign-vram-percent P] [--gpu-wait MIN]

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
GPU classes on NVIDIA record the GPU's occupancy (nvidia-smi: used / total memory, compute apps outside this run's process tree) before
and during every suite and bisect probe (#1686, gpu_occupancy.py) and put it into report.md. A new failure with a GPU placement OOM
(InsufficientMemoryException, "has no room") whose probe at the night's commit ran while foreign processes held more than
--foreign-vram-percent of the GPU is not bisected: it joins the suite's memory-pressure draft with the occupancy numbers. Before each
suite and probe the run waits for foreign processes to free the GPU, at most --gpu-wait minutes per night in total.
"""

import argparse
import collections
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
import gpu_occupancy  # noqa: E402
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


class NightGpu:
    """The night's NVIDIA GPU (#1686): occupancy watches for suites and probes, the shared-GPU threshold, and the bounded wait for
    foreign processes to free it (one budget for the whole run). log: (label, gpu_occupancy summary or None) per suite and probe."""

    def __init__(self, visible, percent, wait_minutes, interval=30.0, watch=None, wait=None):
        self.visible = visible
        self.percent = percent
        self.budget = wait_minutes * 60
        self.interval = interval
        self.log = []
        self._watch = watch or (lambda: gpu_occupancy.Watch(self.visible, self.interval))
        self._wait = wait or (lambda budget, note: gpu_occupancy.wait_until_free(self.visible, self.percent, budget, note=note))

    def available(self):
        return gpu_occupancy.sample(self.visible) is not None

    def wait(self, note=print):
        if self.budget > 0:
            self.budget -= self._wait(self.budget, note)

    def watched(self, label, action, note=print):
        """Waits (bounded), runs action() under a watch and logs the occupancy; returns (action's result, summary)."""
        self.wait(note)
        with self._watch() as watch:
            result = action()
        summary = watch.summary()
        self.log.append((label, summary))
        return result, summary

    def shared_oom(self, message, summary):
        """True for a GPU placement OOM taken while foreign processes held more than the threshold of the GPU."""
        return gpu_occupancy.is_placement_oom(message) and gpu_occupancy.shared(summary, self.percent)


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


class Failures(dict):
    """{test key: (display name, message)} of a result XML; cases counts the failed test cases (#2158: a theory's cases share a key);
    outcomes (#2168): {test key: {case name: Outcome}} of every case in the file, passed and skipped ones too."""

    cases = 0
    outcomes = {}


# One test case of a result XML (#2168): result is xUnit's Pass / Fail / Skip / NotRun, exception the failure's exception type ("" when
# it did not fail), message the failure's text or the skip's reason.
Outcome = collections.namedtuple("Outcome", "result exception message")


def exception_type(failure, message):
    """The failure's exception-type attribute, else the "Type : message" prefix of its message, else ""."""
    declared = failure.get("exception-type") if failure is not None else None
    if declared:
        return declared
    match = re.match(r"\s*([\w.`]+(?:Exception|Error))\s*:", message or "")
    return match.group(1) if match else ""


def results(result_xml):
    """{test key: (display name, message)} of the failed tests (a Failures), and the count of all tests; None when there is no result
    file. The key is type.method, the -method filter of the probes and the key of the state, so the failed cases of a theory share
    one entry (#2158; before, the last case overwrote the others): its name lists them all, and its message is the first that is not
    a GPU placement OOM (so a shared-GPU OOM of one case does not excuse another case's real failure), else all messages."""
    if not result_xml.exists():
        return None, 0
    root = ET.parse(result_xml).getroot()
    cases = {}
    outcomes = {}
    total = 0
    for test in root.iter("test"):
        total += 1
        key = f"{test.get('type')}.{test.get('method')}"
        if test.get("result") == "Fail":
            failure = test.find("failure")
            message = "".join(failure.itertext()).strip() if failure is not None else ""
            cases.setdefault(key, []).append((test.get("name"), message))
            outcome = Outcome("Fail", exception_type(failure, message), message)
        else:
            reason = test.find("reason")
            outcome = Outcome(test.get("result") or "", "", "".join(reason.itertext()).strip() if reason is not None else "")
        outcomes.setdefault(key, {})[test.get("name")] = outcome
    failed = Failures()
    failed.outcomes = outcomes
    for key, entries in cases.items():
        names = "; ".join(name for name, _ in entries)
        other = [message for _, message in entries if not gpu_occupancy.is_placement_oom(message)]
        failed[key] = (names, other[0] if other else "\n\n".join(message for _, message in entries))
        failed.cases += len(entries)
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


# Why a probe proves nothing (#2168): the case did not run to its assertion, so neither a pass nor the failure of the night is shown.
DEVICE_UNAVAILABLE_MARKERS = ("No cuda device", "No CUDA device", "No usable cuda device", "No Vulkan device", "No vulkan device", "No Metal device",
                              "No GPU", "DeviceLostException", "CUDA_ERROR_NO_DEVICE", "no CUDA-capable device")
HOST_OOM_MARKERS = ("System.OutOfMemoryException", "OutOfMemoryException :", "exit 137")

# A bisect result (#2168): first_bad / last_good commits (first_bad None when no commit could be blamed), exact when they are
# neighbours; added when last_good is a commit without the test (it fails since it was added, no regression); inconclusive: the
# (commit, reason) of the probes that showed neither a pass nor the night's failure; note: why no first bad merge is known.
Culprit = collections.namedtuple("Culprit", "first_bad last_good exact added inconclusive note", defaults=(False, (), None))


def failure_class(message):
    """"GPU OOM", "device unavailable", "host OOM" or None: failures that say nothing about the code under test (#2168)."""
    if gpu_occupancy.is_placement_oom(message):
        return "GPU OOM"
    if any(marker in (message or "") for marker in DEVICE_UNAVAILABLE_MARKERS):
        return "device unavailable"
    if any(marker in (message or "") for marker in HOST_OOM_MARKERS):
        return "host OOM"
    return None


def first_line(text, width=80):
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    return line if len(line) <= width else line[:width - 1] + "…"


def verdict(outcomes, test, reference):
    """(True, why) when a probe shows the night's failure, (False, why) when it shows the test passing or not existing ("absent"), and
    (None, why) when it is inconclusive (#2168): a skip ("No cuda device"), a case that did not run, a failure of another class (GPU /
    host OOM, device unavailable) or with another exception type than the night's failure at bad. outcomes: {test key: {case: Outcome}}
    of the probe (None: no result XML), reference: {case: Outcome} of the failed cases at bad (None when bad had no result; then any
    failure that is not a resource failure counts)."""
    if outcomes is None:
        return None, "no result (build failed or no result XML)"
    cases = outcomes.get(test)
    if not cases:
        return False, "absent"
    relevant = {name: o for name, o in cases.items() if reference and name in reference} or cases
    unknown = []
    for name, o in relevant.items():
        if o.result == "Pass":
            continue
        if o.result == "Fail":
            ref = reference.get(name) if reference else None
            kinds = {r.exception for r in reference.values()} if reference else set()
            same = (ref.exception == o.exception) if ref is not None else (o.exception in kinds if kinds else None)
            if same is True or (same is None and failure_class(o.message) is None):
                return True, f"fails ({o.exception or 'failure'})"
            unknown.append(failure_class(o.message) or f"fails differently ({o.exception or first_line(o.message)})")
        elif o.result == "Skip":
            unknown.append("skipped" + (f": {first_line(o.message)}" if o.message else ""))
        else:
            unknown.append(f"not run ({o.result or 'no result'})")
    if unknown:
        return None, "; ".join(dict.fromkeys(unknown))
    return False, "passes"


RETRY_REASONS = ("GPU OOM", "device unavailable", "host OOM", "skipped")


def test_defined(worktree, suite, test, commit):
    """True when the test's class and method name occur in tests/<suite> at commit (git grep, no build), False when not, None when git
    fails. Used to tell "fails since it was added" from a regression (#2168)."""
    cls, method = test.split(".")[-2:]
    found = []
    for word in (method, cls):
        done = subprocess.run(["git", "grep", "-l", "-w", "-F", "-e", word, commit, "--", f"tests/{suite}"], cwd=worktree,
                              capture_output=True, text=True)
        if done.returncode not in (0, 1):
            return None
        found.append({line.split(":", 1)[-1] for line in done.stdout.splitlines()})
    return bool(found[0] & found[1])


def bisect(worktree, suite, env, tests, good, bad, work, log, max_probes, timeout_minutes, cap=(), gpu=None):
    """{test: Culprit} for tests failing at bad, None for a test that passes when probed alone at bad (#1637): it failed only in the
    full run (memory pressure, an interaction between tests), so no commit is to blame. bad is probed first; before #1637 it was
    assumed to fail, and a bisect whose probes all passed blamed the newest commit. With gpu (a NightGpu, #1686) every probe records
    the GPU occupancy; a test that fails at bad with a GPU placement OOM while foreign processes held the GPU gets "shared" (not
    bisected).
    A probe counts as good only when the test's cases that failed at bad pass there, or when the test does not exist (#2168: #2162 blamed
    a merge because its "good" probes had failed with a GPU OOM, a placement OOM and been skipped for "No cuda device"). A skip, a
    resource failure (GPU / host OOM, device unavailable) or a failure with another exception type is inconclusive: a skip or a resource
    failure is probed once more (after the GPU wait), then the search moves to the nearest other commit of the range; a range it cannot
    narrow reports the inconclusive probes instead of a merge. The good end, assumed passing from the night that recorded it, is probed
    too when the search ends next to it; a test that does not exist there (git grep) and fails from its first commit on is "added"."""
    commits = first_parent_commits(worktree, good, bad)
    if not commits or commits[-1] != bad:
        commits.append(bad)
    cache = {}

    def probe(commit, attempt=0):
        """(Failures with their outcomes, GPU occupancy summary) at commit, or None when unknown (unbuildable, or the run left no
        result XML). attempt 1 is the retry of an inconclusive probe (#2168)."""
        if (commit, attempt) not in cache:
            checkout(worktree, commit)
            if build(worktree, [suite], log):
                cache[(commit, attempt)] = None
            else:
                xml = work / (f"probe-{commit[:12]}-{suite}.xml" if attempt == 0 else f"probe-{commit[:12]}-{suite}-retry{attempt}.xml")
                filters = [arg for test in tests for arg in ("-method", test)]
                run = lambda: run_suite(worktree, suite, env, xml, log, timeout_minutes, filters, cap)  # noqa: E731
                label = f"probe {commit[:9]}" + (f" retry {attempt}" if attempt else "") + f" {suite}"  # ends with the suite
                summary = gpu.watched(label, run)[1] if gpu else (run(), None)[1]
                failed, _ = results(xml)
                cache[(commit, attempt)] = None if failed is None else (failed, summary)
        return cache[(commit, attempt)]

    at_bad = probe(bad)  # None (no result): the failure is not disproved, bisect as before
    found = {}
    for test in tests:
        if at_bad is not None and test not in at_bad[0]:
            found[test] = None
            continue
        if at_bad is not None and gpu and gpu.shared_oom(at_bad[0][test][1], at_bad[1]):
            found[test] = "shared"
            continue
        reference = None if at_bad is None else \
            {name: o for name, o in at_bad[0].outcomes.get(test, {}).items() if o.result == "Fail"} or None

        def judge_once(commit, attempt):
            state = probe(commit, attempt)
            if state is not None and gpu and test in state[0] and gpu.shared_oom(state[0][test][1], state[1]):
                return None, "GPU OOM on a shared GPU"  # #1686: even when the night's failure is a placement OOM too
            return verdict(None if state is None else state[0].outcomes, test, reference)

        def judge(commit):
            fails, why = judge_once(commit, 0)
            if fails is None and why.startswith(RETRY_REASONS):
                again, why_again = judge_once(commit, 1)
                if again is not None:
                    return again, why_again
                why = why if why == why_again else f"{why}, retry: {why_again}"
            return fails, why

        # Index -1 is good: assumed passing (the night that recorded it), probed only when the search ends next to it.
        defined_at_good = test_defined(worktree, suite, test, good)
        lo, hi = -1, len(commits) - 1  # commits[hi] fails; lo = last known good index
        lo_why = "absent" if defined_at_good is False else "assumed"
        if defined_at_good is False:
            # The test came in within the range: its commits before the first one defining it are good without a probe (git grep only).
            a, b = -1, len(commits) - 1  # not defined at a, defined at b (bad has it: it failed there)
            while b - a > 1:
                m = (a + b) // 2
                if test_defined(worktree, suite, test, commits[m]):
                    b = m
                else:
                    a = m
            lo = a
        unknown = {}  # index -> reason
        probes = 0
        while hi - lo > 1 and probes < max_probes:
            candidates = [i for i in range(lo + 1, hi) if i not in unknown]
            if not candidates:
                break
            target = (lo + hi) / 2
            mid = min(candidates, key=lambda i: (abs(i - target), -i))
            probes += 1
            fails, why = judge(commits[mid])
            if fails is None:
                unknown[mid] = why
            elif fails:
                hi = mid
            else:
                lo, lo_why = mid, why
        if hi - lo <= 1 and lo == -1 and lo_why == "assumed":
            # Confirm the good end: it was a full-run night, where a skipped or never-run case leaves no failure behind either.
            fails, why = judge(good)
            if fails is None:
                unknown[-1] = why
                lo_why = "unknown"
            elif fails:
                lo_why = "fails"
            else:
                lo_why = why
        inconclusive = tuple((good if i == -1 else commits[i], why) for i, why in sorted(unknown.items()) if lo <= i < hi or i == -1)
        last_good = commits[lo] if lo >= 0 else good
        exact = hi - lo <= 1
        if lo_why == "fails":
            found[test] = Culprit(None, good, False, False, inconclusive,
                                  f"it fails at the good end {good[:9]} as well, so the failure is older than this range")
        elif lo_why == "unknown" or (not exact and all(i in unknown for i in range(lo + 1, hi))):
            what = ", ".join(f"{c[:9]}: {why}" for c, why in inconclusive) or "none"
            found[test] = Culprit(None, last_good, False, False, inconclusive,
                                  f"first bad merge unknown: between {last_good[:9]} and {commits[hi][:9]}, inconclusive probes ({what})")
        else:
            found[test] = Culprit(commits[hi], last_good, exact, lo_why == "absent", inconclusive)
    checkout(worktree, bad)
    return found


MEMORY_MARKERS = ("InsufficientMemoryException", "has no room", "OutOfMemoryException", "out of memory")


def full_run_only_draft(machine_class, suite, failures, head, suite_results, log, shared=(), occupancy=()):
    """One draft for the tests of a suite that failed in the full run but passed when probed alone at head (#1637): an OOM night is one
    issue, not one per test. failures: {test: (display name, message)}. shared (#1686): the tests among them that failed with a GPU
    placement OOM on a shared GPU (in the probe at head, or in the full run when nothing was probed), so no commit could be blamed;
    occupancy: (label, gpu_occupancy summary) of the suite's run and its probes."""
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
    shared = [t for t in failures if t in set(shared)]
    peak = max((s["peak_foreign_percent"] for _, s in occupancy if s), default=None)
    if len(shared) < n:
        lines = [
            f"The nightly `{machine_class}` run ({platform.node()}, main {head[:9]}) had {n - len(shared)} failing tests in `{suite}` that "
            f"pass when run on their own at {head[:9]} (one probe with all of them as `-method` filters), so they are not a regression of "
            "a commit and were not bisected.", "",
        ]
    else:
        lines = []
    if shared:
        lines += [
            f"{'Another ' if lines else ''}{len(shared)} {'test' if len(shared) == 1 else 'tests'} of `{suite}` in the nightly `{machine_class}` "
            f"run ({platform.node()}, main {head[:9]}) failed with a GPU placement out-of-memory error while **other processes held "
            f"{peak or 0:.0f} % of the GPU** (#1686): the placement planner sizes against free VRAM, so the failure says nothing about the "
            "merges and they were not bisected. They are not recorded as failing, so the next night checks them again; no GPU session "
            "is needed unless the occupancy below shows the GPU idle (reproduce: "
            f"`dotnet run --project tests/{suite} -c Release --no-build -- -method <test>` on an idle GPU).", "",
        ]
    if memory:
        lines += ["**Memory pressure on the host** is the likely cause: " + (
            "the failures are out-of-memory errors" if any(m in message for _, message in failures.values() for m in MEMORY_MARKERS)
            else "a suite of the same run was killed (exit 137)") + ".", ""]
    lines += ["Failure messages (first line, numbers replaced by N):", "", "| count | message |", "|---|---|"]
    lines += [f"| {count} | `{message.replace('|', '/')}` |" for message, count in sorted(messages.items(), key=lambda kv: -kv[1])]
    lines += ["", "Tests:", ""] + [f"- `{name}`" + (" (GPU placement OOM on a shared GPU)" if test in shared else "")
                                   for test, (name, _) in sorted(failures.items(), key=lambda kv: kv[1][0])[:60]]
    if n > 60:
        lines.append(f"- ... and {n - 60} more")
    if killed:
        lines += ["", "Suites of the same run without results:", ""] + [
            f"- {s}: " + (r.get("status") or f"exit {r.get('exit')} after {r.get('seconds', 0) / 60:.1f} min") for s, r in killed.items()]
    if occupancy:
        lines += ["", "GPU occupancy (nvidia-smi; foreign = compute apps outside the run's process tree):", ""] + [
            f"- {label}: {gpu_occupancy.describe(summary)}" for label, summary in occupancy]
    lines += ["", "Look at what else ran (memory cap, test parallelism, leaks across classes) rather than at the merges; the run folder "
              f"has run.log and the probe result `probe-{head[:12]}-{suite}.xml`.", "",
              "Filed by tools/nightly/run.py (#1637, #1686) once per suite and night."]
    if shared and len(shared) == n:
        title = (f"Nightly {machine_class}: {n} tests of {suite} failed with GPU placement OOMs on a shared GPU on {host} "
                 f"(other processes held {peak or 0:.0f} % of VRAM), memory pressure")
    else:
        title = (f"Nightly {machine_class}: {n} tests of {suite} failed only in the full run on {host} "
                 f"(pass in isolation at {head[:9]})" + (", memory pressure" if memory else ""))
    search = f"{suite} on a shared GPU" if shared and len(shared) == n else f"{suite} failed only in the full run"
    return {"test": suite, "search": search, "suite": suite, "title": title,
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


def describe_culprit(culprit, head, merge_info):
    """(title suffix, sentence for the draft body, issue numbers) of a bisect result (a Culprit); merge_info(commit) -> (subject, issues).
    #2168: a test failing since it was added is no regression, and a range whose probes were inconclusive names no merge."""
    bad, good = culprit.first_bad, culprit.last_good
    inconclusive = "; ".join(f"{commit[:9]}: {why}" for commit, why in culprit.inconclusive)
    if not bad:
        if culprit.note:
            return "", f"No first bad merge: {culprit.note}.", []
        return "", f"It passed on {good[:9]}; between {good[:9]} and {head[:9]} (not bisected).", []
    subject, issues = merge_info(bad)
    issue = issues[0] if len(issues) == 1 else None
    mentioned = ", ".join(f"#{n}" for n in issues)
    brought = f" It brought in the commits of {mentioned}." if issues else ""
    skipped = f" Inconclusive probes (not counted as good): {inconclusive}." if inconclusive else ""
    if culprit.added and culprit.exact:
        since = f" since it was added in #{issue}" if issue else f" since it was added in {bad[:9]}"
        return since, (f"It fails since it was added: {good[:9]} does not have the test, {bad[:9]} \"{subject}\" brought it in and it "
                       f"fails there already, so there is no regression to bisect.{brought}{skipped}"), issues
    since = f" since #{issue}" if issue else f" since {bad[:9]} (merged {len(issues)} issues)" if issues else ""
    where = f"first bad merge {bad[:9]} \"{subject}\"" + ("" if culprit.exact else " (range not narrowed fully)")
    passed = f"{good[:9]} does not have the test" if culprit.added else f"It passed on {good[:9]}"
    return since, f"{passed}; {where}.{brought}{skipped}", issues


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
    parser.add_argument("--foreign-vram-percent", type=float,
                        default=float(os.environ.get("SHARPLIGHT_NIGHTLY_FOREIGN_VRAM_PERCENT") or gpu_occupancy.DEFAULT_FOREIGN_PERCENT),
                        help="GPU classes (#1686): a GPU placement OOM taken while other processes held more than this share of the "
                             "GPU's memory is not bisected (default SHARPLIGHT_NIGHTLY_FOREIGN_VRAM_PERCENT, else 10)")
    parser.add_argument("--gpu-wait", type=float, default=float(os.environ.get("SHARPLIGHT_NIGHTLY_GPU_WAIT") or 30),
                        help="minutes per run, in total, to wait before suites and probes for other processes to free the GPU "
                             "(default SHARPLIGHT_NIGHTLY_GPU_WAIT, else 30; 0 = never wait)")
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
    gpu = None
    if options.machine_class in ("cuda", "vulkan"):
        gpu = NightGpu(os.environ.get("CUDA_VISIBLE_DEVICES"), options.foreign_vram_percent, options.gpu_wait)
        if not gpu.available():
            notes.append("GPU occupancy: not recorded (nvidia-smi shows no GPU of this run)")
            gpu = None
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
        run = lambda: run_suite(worktree, suite, env, xml, log, options.suite_timeout, cap=cap)  # noqa: E731
        (code, seconds), occupancy = gpu.watched(suite, run) if gpu else (run(), None)
        failed, total = results(xml)
        suite_results[suite] = {"exit": code, "seconds": round(seconds), "total": total,
                                "failed": None if failed is None else getattr(failed, "cases", len(failed))}
        if occupancy:
            suite_results[suite]["gpu"] = occupancy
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
                                   cap, gpu))
    if new and gpu:
        # Nothing probed (#1686), or the probe at head passed (#2159: 6 TextToSpeech tests failed with placement OOMs while an agent's
        # BatchBench held 87 % of the GPU, and passed alone once it had gone): a GPU placement OOM of the full run on a shared GPU is
        # the shared-GPU case, not a leak or an interaction between tests. A test the probe reproduced keeps its bisect result.
        for test, (_, message, suite) in new.items():
            if (options.no_bisect or culprits.get(test, "probed") is None) and \
                    gpu.shared_oom(message, suite_results[suite].get("gpu")):
                culprits[test] = "shared"

    # Tests that passed when probed alone at head (#1637) or failed with a GPU placement OOM on a shared GPU (#1686): one draft per
    # suite, not bisected, not recorded as failing.
    isolated = {t for t in new if t in culprits and culprits[t] in (None, "shared")}
    shared = {t for t in isolated if culprits[t] == "shared"}
    drafts = []
    for suite in sorted({new[t][2] for t in isolated}):
        failures = {t: new[t][:2] for t in sorted(isolated) if new[t][2] == suite}
        occupancy = [(label, summary) for label, summary in (gpu.log if gpu else []) if label.endswith(suite)]
        drafts.append(full_run_only_draft(options.machine_class, suite, failures, head, suite_results, log, shared, occupancy))
    for test, (name, message, suite) in sorted(new.items()):
        if test in isolated:
            continue
        culprit = culprits.get(test) or Culprit(None, state["suites"][suite]["last_commit"], False)
        bad = culprit.first_bad
        since, origin, issues = describe_culprit(culprit, head, lambda commit: merge_issues(worktree, commit))
        short = test.rsplit(".", 2)[-2:]
        title = f"Nightly {options.machine_class}: {'.'.join(short)} fails on main{since}"
        # SHARPLIGHT_VK_DEVICES is this session's GPU: another machine (or session) picks its own.
        reproduce = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items() if k != "SHARPLIGHT_VK_DEVICES") + \
            f" dotnet run --project tests/{suite} -c Release --no-build -- -method \"{test}\""
        body = "\n".join([
            f"The nightly `{options.machine_class}` run ({platform.node()}, main {head[:9]}) has a new failure in `{suite}`:",
            "", f"`{name}`", "", "```", "\n".join(message.splitlines()[:30]), "```", "",
            origin,
            "", f"Reproduce: `{reproduce}`", "",
            *([f"GPU during the suite (#1686): {gpu_occupancy.describe(suite_results[suite]['gpu'])}", ""]
              if suite_results[suite].get("gpu") else []),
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
    lines += ["| suite | tests | failed | minutes | |" + (" GPU: used before / total, foreign peak |" if gpu else ""),
              "|---|---|---|---|---|" + ("---|" if gpu else "")]
    for suite, result in suite_results.items():
        failed = result.get("failed")
        status = result.get("status", "") or f"exit {result.get('exit')}"
        if suite in broken and not result.get("status"):
            status = f"**no results** ({status})"
        occupancy = result.get("gpu")
        column = "" if not gpu else " – |" if not occupancy else \
            (f" {occupancy['used_before_mib'] / 1024:.1f} / {occupancy['total_mib'] / 1024:.1f} GiB, "
             f"{occupancy['peak_foreign_mib'] / 1024:.1f} GiB ({occupancy['peak_foreign_percent']:.0f} %) |")
        lines.append(f"| {suite} | {result.get('total', '')} | {'' if failed is None else failed} | "
                     f"{result.get('seconds', 0) / 60:.1f} | {status} |{column}")
    test_drafts = [d for d in drafts if d["test"] != d["suite"]]
    isolated_drafts = [d for d in drafts if d["test"] == d["suite"] and d["suite"] not in broken]
    lines += ["", f"New failures: {len(test_drafts)}" + (" (of the suites with results only)" if broken else "")] + \
        [f"- {d['title']}" for d in test_drafts]
    if isolated_drafts:
        parts = ([f"Failed only in the full run (pass in isolation at {head[:9]}, not bisected): {len(isolated - shared)} tests"]
                 if isolated - shared else []) + \
            ([f"GPU placement OOMs on a shared GPU (not bisected, #1686): {len(shared)} tests"] if shared else [])
        lines += ["", "; ".join(parts)] + \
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
    if gpu and gpu.log:
        lines += ["", f"GPU occupancy per suite and probe (foreign = compute apps outside this run; shared above "
                      f"{gpu.percent:g} %):"] + [f"- {label}: {gpu_occupancy.describe(summary)}" for label, summary in gpu.log]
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
