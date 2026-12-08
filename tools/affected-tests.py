#!/usr/bin/env python3
"""Prints the minimal build and test commands for the change on this branch (#1064, CLAUDE.md "Test policy").

From the files changed since the merge base with origin/main (committed, uncommitted and untracked), it derives the changed
projects, walks the ProjectReference graph to the test projects that reference them, and picks the test classes that exercise
the change:
  - docs / CHANGELOG / Markdown / workflow-only changes need no tests;
  - a changed test file runs its changed test methods (-method) or its class (-class), nothing else of the suite;
  - a changed source file runs the test classes named after its type (FooTests for Foo.cs) and, when there are few, the test
    classes that use the type; a suite runs whole only when nothing narrower exists for the changed project's own suite;
  - a shared layer (Core IR / graph optimization, Core runtime, the shader compiler and lowering) runs the CPU suites
    (Core, Cpu) in full plus one GPU smoke filter on one provider, never every provider suite;
  - GPU provider code (Vulkan, CUDA, Metal) runs the kernel suite on that provider only; everything else runs CPU-only;
  - a GPU suite never runs whole (#1356), and the GPU runs of one plan are capped at ~10 min (--gpu-cap): the classes beyond the
    cap are printed as left to the nightly runs (docs/nightly-tests.md).
It prints the commands, the reason for each, and an estimate of the time (full-suite times measured on fedora-ws, scaled by the
share of the suite's test classes a filter selects).

usage: python3 tools/affected-tests.py [--base REF] [--head REF] [--committed] [--provider vulkan|cuda|metal] [--max-classes N]
                                      [--gpu-cap MINUTES] [--run]
  --base REF      compare with REF (default origin/main; the merge base with the head is used)
  --head REF      the change's last commit (default HEAD); another ref implies --committed (e.g. a reviewer's origin/issue-N)
  --committed     only committed changes (what a reviewer sees), not the working tree
  --provider P    GPU provider for the smoke / kernel runs when the change does not name one (default vulkan; cuda when only
                  CUDA code changed, metal on macOS)
  --max-classes N most test classes one changed type may select in a suite before it falls back to its named test class (12)
  --gpu-cap M     most estimated minutes of GPU test runs in one plan (10); the rest is left to the nightly runs
  --run           run the printed commands one after another, stopping at the first failure; on macOS the GPU runs hold the
                  machine-wide GPU lock (#1898, tools/gpu_lock.py), so they wait while another slot's GPU tests or benchmark run
"""

import argparse
import contextlib
import os
import platform
import re
import shlex
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import gpu_lock  # tools/gpu_lock.py

# Minutes of a whole-suite run, measured CPU-only on fedora-ws (Ryzen 9 7950X, Release, ~/models provisioned, other agents busy beside it;
# main 5222599a, 2026-12-03, #1064). GPU cases skipped there; a run on a GPU provider counts GPU_FACTOR times these, the kernel suite
# its own GPU figure. Unknown suites count DEFAULT_SUITE_MINUTES.
SUITE_MINUTES = {
    "Sharplight.Audio.Tests": 0.1,
    "Sharplight.AudioModels.Tests": 0.1,
    "Sharplight.Core.Tests": 0.2,
    "Sharplight.Cpu.Tests": 0.3,
    "Sharplight.Cuda.Tests": 7.6,  # NVRTC code generation of every kernel family (CPU)
    "Sharplight.Embeddings.Tests": 3.5,
    "Sharplight.Extensions.AI.Tests": 0.3,
    "Sharplight.Families.Tests": 5.9,
    "Sharplight.Hip.Tests": 0.1,  # hiprtc cases skip without ROCm (~4 min with it, #2065)
    "Sharplight.Hosting.Tests": 0.1,
    "Sharplight.Hub.Tests": 0.1,
    "Sharplight.ImageCodecs.Tests": 0.1,
    "Sharplight.ImageGeneration.Tests": 0.4,
    "Sharplight.Import.Gguf.Tests": 0.1,
    "Sharplight.Import.HuggingFace.Tests": 0.8,
    "Sharplight.Import.Onnx.Tests": 0.5,
    "Sharplight.Import.PyTorch.Tests": 0.1,
    "Sharplight.Metal.Tests": 1.5,
    "Sharplight.ModelFeed.Tests": 0.1,
    "Sharplight.Native.Tests": 0.1,
    "Sharplight.Package.Tests": 0.2,
    "Sharplight.Serving.Tests": 1.2,
    "Sharplight.Speech.Tests": 2.8,
    "Sharplight.Studio.Tests": 7.3,
    "Sharplight.TextToSpeech.Tests": 0.1,
    "Sharplight.TimeSeries.Tests": 1.3,
    "Sharplight.Video.Tests": 0.1,
    "Sharplight.Vision.Tests": 25,  # 24.9 measured
    "Sharplight.Vulkan.Tests": 25,  # estimate on an RTX 4090 (serial collection); CPU-only (code tests, the rest skips) 7.4
}
GPU_FACTOR = 2
DEFAULT_SUITE_MINUTES = 3
STARTUP_MINUTES = 0.3  # process start + discovery of a filtered run
BUILD_MINUTES_FIRST = 0.5  # first test project after a change in Core (measured: 20 s incremental on fedora-ws)
BUILD_MINUTES_MORE = 0.3  # every further test project (shared outputs are built once)
BUILD_MINUTES_SLNX = 6.0  # Sharplight.slnx after a Directory.Build.* / package change (104 s with nothing to compile; a full rebuild takes minutes)

# Suites that peak above ~16 GB RSS in a whole run: run them in a memory-capped scope (CLAUDE.md "Build and test", #430).
BIG_SUITES = {"Sharplight.Families.Tests", "Sharplight.Vision.Tests", "Sharplight.Speech.Tests", "Sharplight.ImageGeneration.Tests"}

# The shared layers: a change here runs CPU_SUITES whole plus the GPU smoke filter.
SHARED_LAYERS = (
    "src/Sharplight.Core/Graph/",
    "src/Sharplight.Core/Runtime/",
    "src/Sharplight.Core/Tensors/",
    "src/Sharplight.Shaders/",
)
# Kernel sources are not a shared layer: each runs on its provider (below).
SHARED_LAYER_EXCLUDES = ("src/Sharplight.Shaders/Kernels/",)
CPU_SUITES = ("Sharplight.Core.Tests", "Sharplight.Cpu.Tests")
# A changed type no test names or uses runs its project's own suite whole only when that is cheap; otherwise the nightly run covers it.
FALLBACK_SUITE_MAX_MINUTES = 5
# Most suites one change runs; beyond it only the changed projects' own suites, the suites of changed test files and the shared-layer /
# kernel suites stay (a change that touches types used everywhere is what the nightly full run is for).
MAX_SUITES = 6
# Most estimated minutes of GPU runs (SHARPLIGHT_TEST_PROVIDER set) one plan prints (#1356); --gpu-cap overrides it.
GPU_CAP_MINUTES = 10

# The provider-neutral kernel suite (graphs against the CPU oracle on SHARPLIGHT_TEST_PROVIDER) and its smoke classes.
KERNEL_SUITE = "Sharplight.Vulkan.Tests"
GPU_SMOKE_CLASSES = ("MatMulTests", "NormTests", "RopeTests", "ElementwiseTests", "FullAttentionTests")

# Source projects of the GPU providers; their own suites besides the kernel suite.
PROVIDER_PROJECTS = {
    "Sharplight.Vulkan": "vulkan",
    "Sharplight.Vulkan.MoltenVK": "vulkan",
    "Sharplight.Cuda": "cuda",
    "Sharplight.Cuda.Blas": "cuda",
    "Sharplight.Cuda.Runtime": "cuda",
    "Sharplight.Metal": "metal",
}
PROVIDER_SUITES = {"vulkan": (), "cuda": ("Sharplight.Cuda.Tests",), "metal": ("Sharplight.Metal.Tests",)}

# Environment of CPU-only runs: the GPU cases of mixed suites skip (the Vulkan loader sees every GPU whatever CUDA_VISIBLE_DEVICES says).
CPU_ONLY_ENV = {"VK_DRIVER_FILES": "/nonexistent.json", "CUDA_VISIBLE_DEVICES": ""}

NO_TEST_SUFFIXES = (".md", ".txt", ".png", ".jpg", ".jpeg", ".svg", ".gif")
NO_TEST_PREFIXES = ("docs/", ".github/", "bench/results/", "third_party/")
NO_TEST_FILES = {"LICENSE", "CHANGELOG.md", ".gitignore", ".gitattributes", "CLAUDE.md", "AGENTS.md", "README.md"}
GLOBAL_BUILD_FILES = {"Directory.Build.props", "Directory.Build.targets", "Directory.Packages.props",
                      "global.json", "nuget.config", "version.json", "trimming.globalconfig"}
# Paths outside .NET projects that CI checks with a command of their own (from ci.yml).
PATH_CHECKS = (
    ("catalog/", "dotnet run --project tools/catalog/Sharplight.CatalogTool -c Release -- validate"),
    ("catalog/", "dotnet run --project tools/catalog/Sharplight.CatalogTool -c Release --no-build -- docs --check"),
    ("design/", "dotnet run --project tools/design-tokens/Sharplight.DesignTool -c Release -- generate --check"),
    ("api/", "python3 tools/api-compat/check.py"),
    ("docs/migration.md", "python3 tools/api-compat/check.py"),
    ("docs/migration.d/", "python3 tools/api-compat/check.py"),
) + tuple((prefix, command) for prefix in ("CHANGELOG.md", "changelog.d/", "docs/migration", "docs/benchmarks", "docs/model-support",
                                           "tools/changelog/")
          for command in ("python3 tools/changelog/assemble.py check", "python3 tools/changelog/check-shared-docs.py"))
STYLE_CHECKS = ("python3 tools/check-one-type-per-file.py", "python3 tools/check-single-line-scopes.py",
                "python3 tools/check-feature-toggles.py")

TEST_ATTRIBUTE = re.compile(r"^\s*\[(Fact|Theory)\b")
METHOD_DECL = re.compile(r"^\s*(?:public|internal|private|protected)?\s*(?:static\s+)?(?:async\s+)?[\w<>\[\],.? ]+?\s+(\w+)\s*[(<]")
NAMESPACE_DECL = re.compile(r"^\s*namespace\s+([\w.]+)", re.M)
CLASS_DECL = re.compile(r"^(?:public |internal |sealed |static |abstract |partial |file )*(?:class|record|struct)\s+(\w+)", re.M)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


ROOT = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip())


class Project:
    def __init__(self, path):
        self.path = path  # repository-relative path of the .csproj
        self.dir = path.parent
        self.name = path.stem
        self.refs = set()  # repository-relative .csproj paths
        self.linked = set()  # repository-relative paths of linked sources (tests/Shared/*.cs, bench/Shared/*.cs)
        self.is_test = path.parts[0] == "tests"


def load_projects():
    projects = {}
    for top in ("src", "tests", "apps", "tools", "samples", "bench"):
        for csproj in (ROOT / top).rglob("*.csproj"):
            if "bin" in csproj.parts or "obj" in csproj.parts:
                continue
            project = Project(csproj.relative_to(ROOT))
            try:
                tree = ET.parse(csproj)
            except ET.ParseError:
                continue
            for element in tree.iter():
                include = element.get("Include")
                if not include or "$(" in include:
                    continue
                target = os.path.normpath(csproj.parent / include.replace("\\", "/"))
                rel = Path(os.path.relpath(target, ROOT))
                if element.tag == "ProjectReference":
                    project.refs.add(rel)
                elif element.tag in ("Compile", "None", "Content") and not rel.parts[0].startswith(".."):
                    if rel.parts[: len(project.dir.parts)] != project.dir.parts:
                        project.linked.add(rel)
            projects[project.path] = project
    return projects


def dependents(projects):
    """Maps each project to the test projects that reference it (transitively)."""
    closure = {}

    def refs_of(path, seen):
        if path in closure:
            return closure[path]
        result = set()
        for ref in projects[path].refs if path in projects else ():
            if ref not in seen:
                result |= {ref} | refs_of(ref, seen | {ref})
        closure[path] = result
        return result

    users = {}
    for path, project in projects.items():
        if project.is_test:
            for ref in refs_of(path, {path}) | {path}:
                users.setdefault(ref, set()).add(path)
    return users


def owner(path, projects_by_dir):
    for parent in path.parents:
        if parent in projects_by_dir:
            return projects_by_dir[parent]
    return None


def changed_files(base, head, committed):
    merge_base = git("merge-base", base, head).strip()
    args = ["diff", "--name-only", merge_base] + ([head] if committed else [])
    files = set(git(*args).split())
    if not committed:
        files |= set(git("ls-files", "--others", "--exclude-standard").split())
    return merge_base, sorted(Path(f) for f in files)


COMMENT_LINE = re.compile(r"^\s*(//.*)?$")  # line comments only: a leading "*" may be a multiplication continued from the line before


def comment_only(merge_base, head, path, committed):
    """True when every added and removed line of a C# / Slang / CUDA file is a comment or blank (no behaviour change)."""
    if path.suffix not in (".cs", ".slang", ".cu", ".metal"):
        return False
    args = ["diff", "-U0", merge_base] + ([head] if committed else []) + ["--", str(path)]
    diff = git(*args)
    if not diff or "new file mode" in diff or "deleted file mode" in diff:
        return False
    body = [line[1:] for line in diff.splitlines() if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    return all(COMMENT_LINE.match(line) for line in body)


def changed_lines(merge_base, head, path, committed):
    """New-side line numbers the diff touches in path (None when the file is new or untracked)."""
    args = ["diff", "-U0", merge_base] + ([head] if committed else []) + ["--", str(path)]
    diff = git(*args)
    if not diff or "new file mode" in diff:
        return None
    lines = set()
    for match in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", diff, re.M):
        start, count = int(match.group(1)), int(match.group(2) or 1)
        lines |= set(range(start, start + max(count, 1)))
    return lines


class TestFile:
    def __init__(self, path):
        self.path = path
        try:
            self.text = (ROOT / path).read_text(errors="ignore")
        except OSError:
            self.text = ""
        namespace = NAMESPACE_DECL.search(self.text)
        cls = CLASS_DECL.search(self.text)
        self.cls = f"{namespace.group(1)}.{cls.group(1)}" if namespace and cls else None
        self.has_tests = bool(re.search(r"^\s*\[(Fact|Theory)\b", self.text, re.M))

    def methods_at(self, lines):
        """Test methods whose span covers every given line, or None when a line is outside every test method."""
        source = self.text.splitlines()
        spans, start, name = [], None, None
        for index, line in enumerate(source, 1):
            if TEST_ATTRIBUTE.match(line):
                if start is not None and name:
                    spans.append((start, index - 1, name))
                start, name = index, None
            elif start is not None and name is None:
                decl = METHOD_DECL.match(line)
                if decl and not line.lstrip().startswith("["):
                    name = decl.group(1)
        if start is not None and name:
            spans.append((start, len(source), name))
        selected = set()
        for line in lines:
            hit = [s for s in spans if s[0] <= line <= s[1]]
            if not hit:
                return None
            selected.add(hit[0][2])
        return selected


class Plan:
    def __init__(self):
        self.build = set()  # test / tool project paths to build
        self.build_slnx = False
        self.runs = {}  # suite name -> {"classes": set, "methods": set, "whole": bool, "provider": str|None}
        self.checks = []
        self.notes = []
        self.reasons = []
        self.priority = set()  # suites kept when the plan is wider than MAX_SUITES
        self.reached = set()  # every test project the change reaches (for the comparison with whole-suite runs)
        self.deferred = []  # (suite, provider, [classes / methods]) the GPU cap left to the nightly runs

    def run(self, suite, provider=None, classes=(), methods=(), whole=False):
        entry = self.runs.setdefault(suite, {"classes": set(), "methods": set(), "whole": False, "provider": None})
        entry["classes"] |= set(classes)
        entry["methods"] |= set(methods)
        entry["whole"] |= whole
        entry["provider"] = entry["provider"] or provider

    def check(self, command):
        script = next((part for part in command.split() if part.endswith(".py")), None)
        if script and not (ROOT / script).exists():  # the other repository (sharplight-server) has its own set
            return
        if command not in self.checks:
            self.checks.append(command)

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)


def type_name(path):
    return path.name.split(".")[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--committed", action="store_true")
    parser.add_argument("--provider", choices=("vulkan", "cuda", "metal"))
    parser.add_argument("--max-classes", type=int, default=12)
    parser.add_argument("--gpu-cap", type=float, default=GPU_CAP_MINUTES)
    parser.add_argument("--run", action="store_true")
    options = parser.parse_args()
    options.committed |= options.head != "HEAD"

    projects = load_projects()
    by_dir = {p.dir: p for p in projects.values()}
    users = dependents(projects)
    linked_by = {}
    for project in projects.values():
        for linked in project.linked:
            linked_by.setdefault(linked, set()).add(project.path)
    test_files = {}  # suite name -> [TestFile]
    for project in projects.values():
        if project.is_test:
            files = [p for p in (ROOT / project.dir).rglob("*.cs") if "bin" not in p.parts and "obj" not in p.parts]
            test_files[project.name] = [TestFile(p.relative_to(ROOT)) for p in files]
    test_classes = {name: sorted({f.cls for f in files if f.has_tests and f.cls}) for name, files in test_files.items()}

    merge_base, files = changed_files(options.base, options.head, options.committed)
    plan = Plan()
    default_provider = options.provider or ("metal" if platform.system() == "Darwin" else "vulkan")
    providers = set()  # GPU providers whose code changed
    shared = []
    any_cs = False

    def select_for_type(name, suites, own_suite, gpu_provider):
        """Adds the test classes of suites that exercise type `name`; returns False when none were found."""
        found = False
        word = re.compile(r"\b" + re.escape(name) + r"\b")
        for suite in sorted(suites):
            named = [f.cls for f in test_files.get(suite, ()) if f.has_tests and f.cls
                     and f.path.stem.startswith(name) and f.path.stem.endswith("Tests")]
            users_of = [f.cls for f in test_files.get(suite, ()) if f.has_tests and f.cls and word.search(f.text)]
            chosen = set(named)
            if len(set(users_of) | chosen) <= options.max_classes:
                chosen |= set(users_of)
            elif users_of:
                plan.note(f"{len(set(users_of))} test classes of {suite} use {name}: "
                          f"{'only its named test class runs' if named else 'none runs'} here, the nightly full run covers the rest")
            if chosen:
                plan.run(suite, provider=gpu_provider, classes=chosen)
                plan.build.add(suite)
                found = True
        if not found and own_suite and own_suite in test_files and not gpu_provider \
                and SUITE_MINUTES.get(own_suite, DEFAULT_SUITE_MINUTES) <= FALLBACK_SUITE_MAX_MINUTES:
            plan.run(own_suite, provider=gpu_provider, whole=True)
            plan.build.add(own_suite)
            plan.note(f"no test class names or uses {name}: running its project's suite {own_suite} whole")
            found = True
        if not found:
            plan.note(f"no test class names or uses {name}; the nightly full run covers it (add a test if the change is behavioural)"
                      + (f"; GPU suites never run whole per issue (#1356)" if gpu_provider and own_suite else ""))
        return found

    for path in files:
        text = str(path)
        if path.suffix == ".cs" and (ROOT / path).exists():
            any_cs = True
        for prefix, command in PATH_CHECKS:
            if text.startswith(prefix):
                plan.check(command)
        if text in GLOBAL_BUILD_FILES or (path.suffix == ".slnx" and len(path.parts) == 1):
            plan.build_slnx = True
            plan.reasons.append(f"{text}: build settings of every project -> build the solution (tests: the nightly run)")
            continue
        if text in NO_TEST_FILES or path.suffix in NO_TEST_SUFFIXES or text.startswith(NO_TEST_PREFIXES):
            continue
        if (ROOT / path).exists() and comment_only(merge_base, options.head, path, options.committed):
            project = owner(path, by_dir)
            if project is not None:
                plan.build.add(project.name if project.is_test else str(project.path))
            plan.reasons.append(f"{text}: comments only -> build, no tests")
            continue
        if path in linked_by:  # tests/Shared/*.cs, bench/Shared/*.cs
            linking = [projects[p] for p in linked_by[path]]
            suites = {p.name for p in linking if p.is_test}
            others = sorted(str(p.path) for p in linking if not p.is_test)  # bench tools, samples: no suite of their own (#2406)
            plan.reached |= suites
            if suites and not select_for_type(type_name(path), suites, None, None):
                plan.note(f"{text}: linked into {', '.join(sorted(suites))}; no test class uses {type_name(path)}")
            plan.build |= suites
            if others:
                plan.reasons.append(f"{text}: linked into {', '.join(Path(o).stem for o in others)} (no test project) -> build "
                                    f"{'it' if len(others) == 1 else 'them'}")
                plan.build |= set(others)
            continue
        project = owner(path, by_dir)
        if project is None:
            if text.startswith("tools/") or text.startswith("bench/"):
                plan.note(f"{text}: not part of a .NET project; run it directly if it changed behaviour")
            elif text.startswith("native/"):
                plan.note(f"{text}: native library; build it with its script (native.yml builds it in CI)")
            continue

        if project.is_test:
            suite = project.name
            plan.priority.add(suite)
            plan.reached.add(suite)
            if path.suffix in (".py", ".sh", ".c", ".ipynb"):
                plan.note(f"{text}: a reference / fixture script; run it directly if it changed behaviour")
                continue
            plan.build.add(suite)
            if path.suffix != ".cs":
                if path.suffix == ".csproj":
                    plan.reasons.append(f"{text}: test project file -> build it")
                    continue
                users_of = [f.cls for f in test_files.get(suite, ()) if f.has_tests and f.cls and path.name in f.text]
                if users_of:
                    plan.run(suite, classes=users_of)
                elif SUITE_MINUTES.get(suite, DEFAULT_SUITE_MINUTES) <= FALLBACK_SUITE_MAX_MINUTES:
                    plan.run(suite, whole=True)
                    plan.note(f"{text}: no test class names this file; running {suite} whole")
                else:
                    plan.note(f"{text}: no test class names this file; run the tests that read it")
                continue
            test_file = TestFile(path)
            if not (ROOT / path).exists():
                continue
            if test_file.has_tests and test_file.cls:
                lines = changed_lines(merge_base, options.head, path, options.committed)
                methods = test_file.methods_at(lines) if lines else None
                if methods:
                    plan.run(suite, methods={f"{test_file.cls}.{m}" for m in methods})
                else:
                    plan.run(suite, classes={test_file.cls})
            else:  # a helper: the classes that use it
                select_for_type(type_name(path), {suite}, suite, None)
            continue

        # Source, app, tool, sample or bench project.
        provider = PROVIDER_PROJECTS.get(project.name)
        is_kernel = path.suffix in (".slang", ".cu", ".metal")
        if is_kernel:
            provider = provider or ("cuda" if path.suffix == ".cu" else "metal" if path.suffix == ".metal" else None)
        if provider:
            providers.add(provider)
        suites = {projects[p].name for p in users.get(project.path, ())}
        plan.reached |= suites
        if not suites:
            if not project.is_test:
                reason = f"{project.name} has no test project -> build it"
                if str(project.path) not in plan.build:
                    plan.reasons.append(f"{project.dir}/: {reason}")
                plan.build.add(str(project.path))
            continue
        if path.suffix == ".csproj" or path.suffix in (".props", ".targets"):
            plan.build |= suites
            plan.reasons.append(f"{text}: project file -> build the test projects that reference {project.name}")
            continue
        if any(text.startswith(layer) for layer in SHARED_LAYERS) and not text.startswith(SHARED_LAYER_EXCLUDES):
            shared.append(text)
        own_suite = f"{project.name}.Tests"
        plan.priority.add(own_suite)
        if provider:
            plan.priority.add(KERNEL_SUITE)
        if is_kernel:
            # Kernel sources are found by name in the kernel suite (kernel names appear as strings) on their provider.
            selected = select_for_type(path.stem, {KERNEL_SUITE} | set(PROVIDER_SUITES.get(provider or default_provider, ())),
                                       None, provider or default_provider)
            if not selected:
                plan.run(KERNEL_SUITE, provider=provider or default_provider, classes=GPU_SMOKE_CLASSES)
                plan.build.add(KERNEL_SUITE)
            continue
        gpu = provider
        if gpu:
            suites = {s for s in suites if s == KERNEL_SUITE or s in PROVIDER_SUITES[gpu]} | {
                s for s in suites if any(re.search(r"\b" + re.escape(type_name(path)) + r"\b", f.text)
                                         for f in test_files.get(s, ()) if f.has_tests)}
        select_for_type(type_name(path), suites, own_suite if own_suite in suites else None, gpu)

    # Shared layers: CPU suites whole, plus the GPU smoke filter on one provider.
    if shared:
        plan.reasons.append(f"shared layer changed ({', '.join(shared[:3])}{', ...' if len(shared) > 3 else ''}) -> "
                            f"{' + '.join(CPU_SUITES)} whole + the GPU smoke filter on one provider")
        plan.priority |= set(CPU_SUITES) | {KERNEL_SUITE}
        for suite in CPU_SUITES:
            plan.run(suite, whole=True)
            plan.build.add(suite)
        smoke_provider = next(iter(sorted(providers)), default_provider)
        plan.run(KERNEL_SUITE, provider=smoke_provider, classes=GPU_SMOKE_CLASSES)
        plan.build.add(KERNEL_SUITE)
    if providers:
        plan.reasons.append(f"GPU provider code changed ({', '.join(sorted(providers))}) -> GPU runs on that provider only")
    if any_cs:
        for command in STYLE_CHECKS:
            plan.check(command)

    # Too wide: keep the closest suites.
    if len(plan.runs) > MAX_SUITES:
        dropped = sorted(s for s in plan.runs if s not in plan.priority)
        for suite in dropped:
            del plan.runs[suite]
            plan.build.discard(suite)
        if dropped:
            plan.note(f"the change reaches {len(plan.runs) + len(dropped)} suites; not run here (the nightly full run covers them): "
                      + ", ".join(d.removeprefix("Sharplight.").removesuffix(".Tests") for d in dropped))

    # A library a built test project references is built with it.
    built_suites = {projects_path for projects_path, project in projects.items() if project.is_test and project.name in plan.build}
    for target in [t for t in plan.build if t.endswith(".csproj")]:
        if users.get(Path(target), set()) & built_suites:
            plan.build.discard(target)

    # Qualify short smoke class names with the kernel suite's namespace.
    for suite, entry in plan.runs.items():
        entry["classes"] = {c if "." in c else f"{suite}.{c}" for c in entry["classes"]}
        if entry["whole"]:
            entry["classes"], entry["methods"] = set(), set()
        else:  # a method filter inside a class that runs whole is redundant
            entry["methods"] = {m for m in entry["methods"] if m.rsplit(".", 1)[0] not in entry["classes"]}

    cap_gpu_runs(plan, test_classes, options.gpu_cap)
    report(options, merge_base, files, plan, test_classes)


def suite_path(name):
    return f"tests/{name}"


def full_minutes(suite, entry):
    """Minutes of a whole run of suite as entry runs it (GPU runs of a mixed suite take GPU_FACTOR times the CPU-only figure)."""
    return SUITE_MINUTES.get(suite, DEFAULT_SUITE_MINUTES) * (GPU_FACTOR if entry["provider"] and suite != KERNEL_SUITE else 1)


def class_share_minutes(suite, entry, test_classes, count):
    """Estimated minutes of a run of `count` classes of suite (startup excluded)."""
    total = max(len(test_classes.get(suite, ())), 1)
    return full_minutes(suite, entry) * min(1.0, count / total * 1.5)


def method_run_minutes(suite, entry, test_classes):
    total = max(len(test_classes.get(suite, ())), 1)
    return STARTUP_MINUTES + full_minutes(suite, entry) * min(1.0, 0.3 / total * 1.5)


def cap_gpu_runs(plan, test_classes, cap):
    """Trims the GPU runs to about `cap` estimated minutes (#1356): changed test methods first, then the closest suites' classes in
    order; what does not fit goes to plan.deferred (the nightly runs cover it). The first GPU run always stays, so a GPU change keeps
    some evidence. A whole run (a cheap CPU fallback that GPU classes joined) runs CPU-only instead."""
    gpu = [s for s in plan.runs if plan.runs[s]["provider"]]
    gpu.sort(key=lambda s: (s not in plan.priority, s != KERNEL_SUITE, s))
    budget, kept_any = cap, False
    for suite in gpu:
        entry = plan.runs[suite]
        if entry["whole"]:
            # A whole run comes from a CPU fallback (a cheap suite, never a GPU suite: select_for_type) that a GPU type's classes
            # joined: run it whole CPU-only and leave its GPU cases to the nightly runs.
            plan.note(f"{suite} runs whole CPU-only here; its GPU cases on {entry['provider']}: the nightly runs")
            entry["provider"] = None
            continue
        left = []
        if entry["methods"]:
            cost = method_run_minutes(suite, entry, test_classes)
            if cost <= budget or not kept_any:
                budget -= cost
                kept_any = True
            else:
                left += sorted(entry["methods"])
                entry["methods"] = set()
        kept = []
        for cls in sorted(entry["classes"]):
            cost = class_share_minutes(suite, entry, test_classes, 1) + (0 if kept else STARTUP_MINUTES)
            if cost <= budget or not kept_any:
                budget -= cost
                kept.append(cls)
                kept_any = True
            else:
                left.append(cls)
        entry["classes"] = set(kept)
        if left:
            plan.deferred.append((suite, entry["provider"], left))
        if not entry["classes"] and not entry["methods"]:
            del plan.runs[suite]  # its build stays: the project still has to compile


def commands(plan, test_classes):
    """(command, environment, minutes) of the build and the test runs."""
    builds = []
    if plan.build_slnx:
        solution = next(iter(sorted(p.name for p in ROOT.glob("*.slnx"))), "Sharplight.slnx")
        builds.append((f"dotnet build {solution} -c Release", {}, BUILD_MINUTES_SLNX))
    else:
        # A suite name without a project under tests/ is no build target (#2406).
        targets = [t for t in sorted(plan.build) if t.endswith(".csproj") or (ROOT / suite_path(t)).is_dir()]
        for index, target in enumerate(targets):
            path = target if target.endswith(".csproj") else suite_path(target)
            builds.append((f"dotnet build {path} -c Release", {}, BUILD_MINUTES_FIRST if index == 0 else BUILD_MINUTES_MORE))
    runs = []
    linux = platform.system() == "Linux"
    for suite in sorted(plan.runs):
        entry = plan.runs[suite]
        full = full_minutes(suite, entry)
        filters = [f'-class "{c}"' for c in sorted(entry["classes"])]
        # xunit ORs filters of one kind but ANDs -class with -method: run methods in a command of their own.
        method_filters = [f'-method "{m}"' for m in sorted(entry["methods"])]
        env = {"SHARPLIGHT_TEST_PROVIDER": entry["provider"]} if entry["provider"] else dict(CPU_ONLY_ENV)
        prefix = "systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 " if entry["whole"] and suite in BIG_SUITES and linux else ""
        base = f"{prefix}dotnet run --project {suite_path(suite)} -c Release --no-build"
        total = max(len(test_classes.get(suite, ())), 1)
        if entry["whole"]:
            runs.append((base, env, full))
        for group, share in ((filters, len(entry["classes"]) / total), (method_filters, 0.3 / total)):
            if group:
                runs.append((f"{base} -- {' '.join(group)}", env, STARTUP_MINUTES + full * min(1.0, share * 1.5)))
    return builds, runs


def uses_gpu(command, env):
    """True for a test run that uses the GPU: a run on a GPU provider, or the Metal suite (Metal-only, whatever the provider switch says)."""
    return bool(env.get("SHARPLIGHT_TEST_PROVIDER")) or "Sharplight.Metal.Tests" in command


def format_command(command, env):
    return " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()) + (" " if env else "") + command


def report(options, merge_base, files, plan, test_classes):
    builds, runs = commands(plan, test_classes)
    print(f"Change: {len(files)} file(s) since {options.base} (merge base {merge_base[:9]})"
          f"{'' if options.committed else ', working tree included'}")
    for reason in plan.reasons:
        print(f"  {reason}")
    if not builds and not runs and not plan.checks:
        print("No .NET build or tests needed.")
        for note in plan.notes:
            print(f"  - {note}")
        return 0
    build_minutes = sum(m for _, _, m in builds)
    test_minutes = sum(m for _, _, m in runs)
    sections = [("Build", builds, build_minutes), ("Tests", runs, test_minutes)]
    for title, items, minutes in sections:
        if items:
            print(f"\n{title} (~{minutes:.0f} min):" if minutes >= 1 else f"\n{title} (<1 min):")
            for command, env, _ in items:
                print(f"  {format_command(command, env)}")
    if plan.checks:
        print("\nChecks (seconds each):")
        for command in plan.checks:
            print(f"  {command}")
    if plan.deferred:
        print(f"\nLeft to the nightly GPU runs (GPU plan capped at ~{options.gpu_cap:g} min, #1356; docs/nightly-tests.md):")
        for suite, provider, items in plan.deferred:
            names = [i.removeprefix(f"{suite}.") for i in items]
            shown = ", ".join(names[:12]) + (f", +{len(names) - 12} more" if len(names) > 12 else "")
            print(f"  {suite} on {provider}: {shown}")
    if plan.notes:
        print("\nNotes:")
        for note in plan.notes:
            print(f"  - {note}")
    gpu_minutes = sum(m for _, env, m in runs if env.get("SHARPLIGHT_TEST_PROVIDER"))
    print(f"\nEstimated time: ~{build_minutes + test_minutes:.0f} min (build {build_minutes:.0f}, tests {test_minutes:.0f}"
          f"{f' of which GPU {gpu_minutes:.0f}' if gpu_minutes else ''}; "
          "fedora-ws full-suite times scaled by the selected share of test classes)")
    if plan.reached:
        whole = sum(SUITE_MINUTES.get(s, DEFAULT_SUITE_MINUTES) for s in plan.reached)
        print(f"(The whole suites of all {len(plan.reached)} test projects the change reaches: ~{whole:.0f} min CPU-only, plus Sharplight.slnx.)")
    if any(env.get("SHARPLIGHT_TEST_PROVIDER") for _, env, _ in runs):
        print("GPU runs need a GPU session (an issue with requires gpu); without one they skip, which is no evidence.")
    if platform.system() == "Darwin" and any(uses_gpu(command, env) for command, env, _ in runs):
        print("macOS: GPU runs wait for the machine-wide GPU lock (#1898, tools/gpu_lock.py) while another slot's tests or benchmark use the GPU.")
    if not options.run:
        return 0
    gpu_runs = {id(run) for run in runs if uses_gpu(run[0], run[1])}
    for item in builds + runs + [(c, {}, 0) for c in plan.checks]:
        command, env, _ = item
        print(f"\n$ {format_command(command, env)}", flush=True)
        started = time.time()
        # One GPU for every slot of the Mac mini: GPU runs wait for the machine-wide lock (#1898, tools/gpu_lock.py).
        with (gpu_lock.hold(command) if id(item) in gpu_runs else contextlib.nullcontext({})) as lock_env:
            code = subprocess.run(command, shell=True, cwd=ROOT, env={**os.environ, **env, **lock_env}).returncode
        print(f"(exit {code}, {(time.time() - started) / 60:.1f} min)", flush=True)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
