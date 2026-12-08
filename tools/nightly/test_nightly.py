#!/usr/bin/env python3
"""Tests of the nightly scripts without a GPU, a .NET build or the real artifact store (#1360): python3 tools/nightly/test_nightly.py"""

import datetime
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store as artifact_store  # noqa: E402


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


when_idle = load("when_idle", "when-idle.py")
file_pending = load("file_pending", "file-pending.py")
run = load("nightly_run", "run.py")


class FakeClock:
    def __init__(self, start):
        self.now = start

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += datetime.timedelta(seconds=seconds)


class StoreTests(unittest.TestCase):
    def test_parse_ls(self):
        text = ("nightly/new-failures/2026-12-04-cuda-a.json   2 KB  2026-12-04 05:10  a  — drafts\n"
                "nightly/new-failures/2026-12-04-cuda-a.json.filed   1 KB  2026-12-04 07:10  b/1  — filed\n"
                "nightly/state/cuda-a.json   5 KB  2026-12-04 05:10  a  — state\n"
                "3 artifact(s), 8 KB\n")
        self.assertEqual(artifact_store.parse_ls(text, "nightly/new-failures/"),
                         ["nightly/new-failures/2026-12-04-cuda-a.json", "nightly/new-failures/2026-12-04-cuda-a.json.filed"])
        self.assertEqual(artifact_store.parse_ls("0 artifact(s), 0 B\n"), [])

    def test_folder_store_packs_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            store = artifact_store.FolderStore(root / "store")
            run_dir = root / "run"
            run_dir.mkdir()
            (run_dir / "report.md").write_text("x")
            store.put(run_dir, "nightly/cuda-2026-12-04-a", "m")
            self.assertEqual(store.ls("nightly/"), ["nightly/cuda-2026-12-04-a.tar.gz"])


class WindowTests(unittest.TestCase):
    def test_bounds(self):
        start, end = when_idle.parse_window("01:00-07:00")
        at = datetime.datetime(2026, 12, 4, 0, 30)
        self.assertEqual(when_idle.window_bounds(at, start, end),
                         (datetime.datetime(2026, 12, 4, 1, 0), datetime.datetime(2026, 12, 4, 7, 0)))
        at = datetime.datetime(2026, 12, 4, 8, 0)  # after the window: the next one
        self.assertEqual(when_idle.window_bounds(at, start, end)[0], datetime.datetime(2026, 12, 5, 1, 0))

    def test_bounds_across_midnight(self):
        start, end = when_idle.parse_window("22:00-06:00")
        at = datetime.datetime(2026, 12, 5, 3, 0)
        self.assertEqual(when_idle.window_bounds(at, start, end),
                         (datetime.datetime(2026, 12, 4, 22, 0), datetime.datetime(2026, 12, 5, 6, 0)))

    def test_loop_pause(self):
        start, end = when_idle.parse_window("01:00-07:00")
        # A run that ended after the window: no pause, night_once sleeps until the next window opens.
        self.assertEqual(when_idle.loop_pause(datetime.datetime(2026, 12, 4, 9, 0), start, end), 0)
        # A skipped night (06:59 at the end of the wait) or a short run: sleep past this window's end.
        self.assertEqual(when_idle.loop_pause(datetime.datetime(2026, 12, 4, 6, 0), start, end), 3600 + 60)

    def test_classes(self):
        self.assertEqual(when_idle.parse_classes(["cuda:vulkan"]), ["cuda", "vulkan"])
        self.assertEqual(when_idle.parse_classes(["cuda,vulkan", "cuda"]), ["cuda", "vulkan"])
        with self.assertRaises(SystemExit):
            when_idle.parse_classes(["rocm"])


class IdleTests(unittest.TestCase):
    def wait(self, states, minutes_to_deadline=60):
        clock = FakeClock(datetime.datetime(2026, 12, 4, 1, 0))
        deadline = clock.now + datetime.timedelta(minutes=minutes_to_deadline)
        sequence = iter(states)
        last = [states[-1]]

        def probe():
            last[0] = next(sequence, last[0])
            return last[0], "fake"

        ok = when_idle.wait_for_idle(probe, deadline, 300, 30, clock=clock, sleep=clock.sleep, note=lambda m: None)
        return ok, clock.now

    def test_starts_after_five_idle_minutes(self):
        ok, at = self.wait([True] * 4 + [False])  # busy for 2 min, then idle
        self.assertTrue(ok)
        self.assertEqual(at, datetime.datetime(2026, 12, 4, 1, 7))

    def test_busy_probe_resets_the_idle_time(self):
        ok, at = self.wait([False] * 6 + [True] + [False])  # idle 3 min, busy once, idle again
        self.assertTrue(ok)
        self.assertEqual(at, datetime.datetime(2026, 12, 4, 1, 8, 30))

    def test_skips_when_never_idle(self):
        ok, at = self.wait([True], minutes_to_deadline=30)
        self.assertFalse(ok)
        self.assertEqual(at, datetime.datetime(2026, 12, 4, 1, 30))

    def test_nvidia_probe_counts_only_the_nightly_gpu(self):
        gpus = "0, GPU-aaaa-1\n1, GPU-bbbb-2\n"
        apps = "GPU-bbbb-2, 4242, dotnet, 900 MiB\n"

        def query(command, timeout=60):
            return gpus if "--query-gpu=index,uuid" in command else apps

        self.assertFalse(when_idle.nvidia_probe("0", query)[0])
        self.assertTrue(when_idle.nvidia_probe("1", query)[0])
        self.assertTrue(when_idle.nvidia_probe("GPU-bbbb", query)[0])
        self.assertTrue(when_idle.nvidia_probe(None, query)[0])  # unset: every GPU
        self.assertFalse(when_idle.nvidia_probe(None, lambda c, timeout=60: gpus if "--query-gpu=index,uuid" in c else "")[0])

    def test_nvidia_probe_ignores_matching_desktop_apps(self):
        gpus = "0, GPU-aaaa-1\n"
        apps = ("GPU-aaaa-1, 2968, /usr/bin/kwin_wayland, 116 MiB\n"
                "GPU-aaaa-1, 615404, /opt/google/chrome/chrome --type=gpu-process --a=b,c, 762 MiB\n")

        def query(command, timeout=60):
            return gpus if "--query-gpu=index,uuid" in command else apps

        ignore = r"^/usr/bin/kwin_wayland$|chrome.*--type=gpu-process"
        self.assertTrue(when_idle.nvidia_probe("0", query)[0])
        self.assertFalse(when_idle.nvidia_probe("0", query, ignore=ignore)[0])
        apps += "GPU-aaaa-1, 4242, dotnet, 900 MiB\n"
        busy, reason = when_idle.nvidia_probe("0", query, ignore=ignore)
        self.assertTrue(busy)
        self.assertIn("dotnet", reason)
        self.assertNotIn("kwin", reason)

    def test_nvidia_probe_failure_counts_as_busy(self):
        def query(command, timeout=60):
            raise OSError("no nvidia-smi")

        self.assertTrue(when_idle.nvidia_probe("0", query)[0])

    def test_metal_probe(self):
        ioreg = '"PerformanceStatistics" = {"Device Utilization %"=%d,"Renderer Utilization %"=0}'

        def probe(utilization, processes=""):
            return when_idle.metal_probe(lambda c, timeout=60: ioreg.replace("%d", str(utilization)), own_pid=1,
                                         pgrep=lambda: processes)

        self.assertFalse(probe(2)[0])
        self.assertTrue(probe(40)[0])
        self.assertTrue(probe(0, "777 /x/bin/Release/net11.0/Sharplight.Metal.Tests -result-xml a.xml\n")[0])
        self.assertFalse(probe(0, "1 python3 when-idle.py Tests\n")[0])  # its own pid

    def test_metal_probe_reads_the_m6_ioreg_line(self):
        # ioreg -r -d 1 -w 0 -c AGXAccelerator on the Mac mini's M6 (macOS 27.2), idle and under a compute loop (#1366)
        line = ('"PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=272777216,"Tiler Utilization %"=0,'
                '"recoveryCount"=0,"lastRecoveryTime"=0,"Renderer Utilization %"=0,"TiledSceneBytes"=0,"Device Utilization %"=%d,'
                '"SplitSceneCount"=0,"Allocated PB Size"=20447232,"In use system memory"=52674560}')
        for utilization, busy in ((0, False), (5, False), (38, True)):
            self.assertEqual(when_idle.metal_probe(lambda c, timeout=60: line.replace("%d", str(utilization)), own_pid=1,
                                                   pgrep=lambda: "")[0], busy)

    def test_test_processes(self):
        dotnet = "/Users/x/Library/Application Support/dotnetup/dotnet/dotnet"
        for command in ("/w/tests/Sharplight.Metal.Tests/bin/Release/net11.0/Sharplight.Metal.Tests -result-xml a.xml",
                        "Sharplight.Hub.Tests",
                        "dotnet run --project tests/Sharplight.Metal.Tests -c Release --no-build -- -result-xml a.xml",
                        f"{dotnet} run --project tests/Sharplight.Metal.Tests -c Release",
                        "dotnet exec /w/bin/Sharplight.Metal.Tests.dll -method X",
                        "dotnet test tests/Sharplight.Core.Tests",
                        "/usr/local/share/dotnet/dotnet exec /s/testhost.dll --port 1"):
            self.assertTrue(when_idle.is_test_process(command), command)
        # An agent session: pgrep -fl matches its prompt (test names on any line), which is no test process (#1366).
        for command in ("/Users/x/.local/bin/claude -p --append-system-prompt fix tests/Sharplight.Metal.Tests NormSplitCopyTests",
                        "codex exec run tests/Sharplight.Metal.Tests",
                        "python3 tools/nightly/when-idle.py --class metal Tests",
                        f"{dotnet} build-server shutdown",
                        ""):
            self.assertFalse(when_idle.is_test_process(command), command)
        prompt = "36428 /Users/x/.local/bin/claude -p --append-system-prompt You are an agent\n- MatMulTests.Concurrent fails\n"
        self.assertFalse(when_idle.metal_probe(lambda c, timeout=60: '"Device Utilization %"=0', own_pid=1, pgrep=lambda: prompt)[0])


class NightTests(unittest.TestCase):
    def options(self, **overrides):
        values = dict(window="01:00-07:00", idle_minutes=5, poll=30, now=False, loop=False, dry_run=True, no_pull=True,
                      repo=HERE.parents[1], extra=[], memory_max_gb=0)
        values.update(overrides)
        return SimpleNamespace(**values)

    def night(self, states, start, **overrides):
        clock = FakeClock(start)
        sequence = iter(states)
        last = [states[-1]]

        def fake_probe(kind):
            def probe():
                last[0] = next(sequence, last[0])
                return last[0], "fake"
            return probe

        saved = when_idle.probe_for
        when_idle.probe_for = fake_probe
        try:
            with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as out:
                os.environ["SHARPLIGHT_NIGHTLY_STORE_DIR"] = str(Path(folder) / "store")
                result = when_idle.night_once(self.options(**overrides), ["cuda", "vulkan"], "nvidia", Path(folder) / "work", "h",
                                              clock=clock, sleep=clock.sleep)
                skipped = (Path(folder) / "store/nightly/skipped/2026-12-04-cuda-vulkan-h.txt").exists()
        finally:
            when_idle.probe_for = saved
            os.environ.pop("SHARPLIGHT_NIGHTLY_STORE_DIR", None)
        return result, out.getvalue(), skipped

    def test_runs_both_classes_in_turn(self):
        result, out, _ = self.night([False], datetime.datetime(2026, 12, 4, 1, 0))
        self.assertEqual(result, "ran")
        self.assertIn("--class cuda --upload --state-store", out)
        self.assertLess(out.index("--class cuda"), out.index("--class vulkan"))

    def test_outside_the_window(self):
        result, _, _ = self.night([False], datetime.datetime(2026, 12, 4, 12, 0))
        self.assertEqual(result, "outside")

    def test_skipped_night_is_noted_in_the_store(self):
        result, out, skipped = self.night([True], datetime.datetime(2026, 12, 4, 6, 0), dry_run=False)
        self.assertEqual(result, "skipped")
        self.assertIn("SKIPPED", out)
        self.assertTrue(skipped)


class FilePendingTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        os.environ["SHARPLIGHT_NIGHTLY_STORE_DIR"] = str(self.root / "store")
        self.store = artifact_store.FolderStore(self.root / "store")
        drafts = [{"test": "Sharplight.Vulkan.Tests.PagedAttentionTests.ManySequencesLongContextsDecode", "suite": "Sharplight.Vulkan.Tests",
                   "title": "Nightly cuda: PagedAttentionTests.ManySequencesLongContextsDecode fails on main since #1", "body": "b",
                   "priority": "high", "labels": ["nightly"], "requires": ["gpu", "cuda"]}]
        source = self.root / "d.json"
        source.write_text(json.dumps(drafts))
        self.name = "nightly/new-failures/2026-12-04-cuda-h.json"
        self.store.put(source, self.name, "m")

    def tearDown(self):
        os.environ.pop("SHARPLIGHT_NIGHTLY_STORE_DIR", None)
        self.folder.cleanup()

    def call(self, *args):
        with redirect_stdout(io.StringIO()) as out:
            code = file_pending.main(list(args))
        return code, out.getvalue()

    def test_prints_claims_and_marks(self):
        code, out = self.call()
        self.assertEqual(code, 0)
        self.assertIn("list_issues query: 'PagedAttentionTests.ManySequencesLongContextsDecode'", out)
        self.assertIn('requires: ["gpu", "cuda"]', out)
        self.assertIn(self.name + ".claimed", self.store.ls("nightly/"))
        # Claimed: another session sees nothing for 30 min, --list still shows it.
        self.assertIn("none", self.call()[1])
        self.assertIn(self.name, self.call("--list")[1])
        self.assertEqual(self.call("--mark", self.name, "--issues", "#1401")[0], 0)
        marker = json.loads((self.root / "store" / (self.name + ".filed")).read_text())
        self.assertEqual(marker["issues"], [1401])
        self.assertIn("none", self.call("--list")[1])

    def test_stale_claim_is_printed_again(self):
        stale = self.root / "c.json"
        stale.write_text(json.dumps({"claimed_at": 0, "by": "x"}))
        self.store.put(stale, self.name + ".claimed", "m")
        self.assertIn("claimed by x", self.call()[1])

    def test_json_output(self):
        code, out = self.call("--json", "--no-claim")
        data = json.loads(out)
        self.assertEqual(data[0]["drafts"][0]["query"], "PagedAttentionTests.ManySequencesLongContextsDecode")
        self.assertNotIn(self.name + ".claimed", self.store.ls("nightly/"))

    def test_mark_needs_issues_or_note(self):
        with self.assertRaises(SystemExit):
            self.call("--mark", self.name)


class LogTailTests(unittest.TestCase):
    def test_a_suite_without_results_quotes_only_its_own_section(self):
        # #1418: ImageGeneration was OOM-killed; the following Vision run's output must not be quoted as its output.
        log_text = "\n".join([
            "$ dotnet build Sharplight.sln -c Release",
            "build output",
            "$ python3 /w/tools/xunit-run.py --timeout 90 Sharplight.ImageGeneration.Tests nice -n 10 dotnet run",
            "  Starting: Sharplight.ImageGeneration.Tests",
            "    Sharplight.ImageGeneration.Tests.FluxTests.Big [SKIP]",
            "      Needs 40 GiB of VRAM",
            "      (second reason line)",
            "    [SKIP] Sharplight.ImageGeneration.Tests.SdxlTests.Big",
            "      Needs the SDXL checkpoint",
            "Killed",
            "::error title=xunit-exit Sharplight.ImageGeneration.Tests::exit 137",
            "$ python3 /w/tools/xunit-run.py --timeout 90 Sharplight.Vision.Tests nice -n 10 dotnet run",
            "    Sharplight.Vision.Tests.InternVL3Tests.Cpu [FAIL]",
            "::notice title=xunit-trace Sharplight.Vision.Tests::trace",
        ]) + "\n"
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "run.log"
            log.write_text(log_text)
            tail = run.log_tail(log, "Sharplight.ImageGeneration.Tests")
            self.assertEqual(tail, "\n".join([
                "  Starting: Sharplight.ImageGeneration.Tests",
                "Killed",
                "::error title=xunit-exit Sharplight.ImageGeneration.Tests::exit 137",
            ]))
            self.assertNotIn("Vision", tail)
            self.assertEqual(run.log_tail(log, "Sharplight.Vision.Tests"), "\n".join([
                "    Sharplight.Vision.Tests.InternVL3Tests.Cpu [FAIL]",
                "::notice title=xunit-trace Sharplight.Vision.Tests::trace",
            ]))
            self.assertEqual(run.log_tail(log, "Sharplight.ImageGeneration.Tests", lines=1),
                             "::error title=xunit-exit Sharplight.ImageGeneration.Tests::exit 137")
            self.assertEqual(run.log_tail(log, "Sharplight.Audio.Tests"), "")


class RunUploadTests(unittest.TestCase):
    def test_drafts_get_their_own_name(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir = root / "runs" / "2026-12-04-abc"
            run_dir.mkdir(parents=True)
            (run_dir / "new-failures.json").write_text("[{}]")
            store = artifact_store.FolderStore(root / "store")
            run.upload_run(store, run_dir, [{}], "cuda", "2026-12-04", "h", "abcdef123456")
            self.assertEqual(store.ls("nightly/"), ["nightly/cuda-2026-12-04-h.tar.gz", "nightly/new-failures/2026-12-04-cuda-h.json"])
            empty = artifact_store.FolderStore(root / "store2")
            run.upload_run(empty, run_dir, [], "cpu", "2026-12-04", "h", "abcdef123456")
            self.assertEqual(empty.ls("nightly/"), ["nightly/cpu-2026-12-04-h.tar.gz"])


class MemoryCapTests(unittest.TestCase):
    def test_working_scope_is_used(self):
        calls = []

        def ok(command, **kwargs):
            calls.append(command)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        cap, note = run.memory_cap(ok, lambda: "Linux", lambda name: "/usr/bin/" + name)
        self.assertEqual(cap, run.MEMORY_CAP)
        self.assertIsNone(note)
        self.assertEqual(calls, [[*run.MEMORY_CAP, "true"]])

    def test_no_user_bus_runs_uncapped_with_a_warning(self):
        def no_bus(command, **kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="Failed to connect to bus: No medium found\n")
        cap, note = run.memory_cap(no_bus, lambda: "Linux", lambda name: "/usr/bin/" + name)
        self.assertEqual(cap, [])
        self.assertIn("Failed to connect to bus: No medium found", note)
        self.assertTrue(note.startswith("WARNING"))

    def test_other_systems(self):
        self.assertEqual(run.memory_cap(None, lambda: "Darwin", None), ([], None))
        cap, note = run.memory_cap(None, lambda: "Linux", lambda name: None)
        self.assertEqual(cap, [])
        self.assertIn("no systemd-run", note)


class RunMainTests(unittest.TestCase):
    """main() with the build, the suites and git stubbed: suites without results are reported and drafted once (#1380)."""

    def night(self, work, outcomes, cap=([], "WARNING: systemd-run --user --scope does not work here (bus): uncapped"), bisect=None):
        seen = []

        def run_suite(worktree, suite, env, xml, log, timeout, filters=(), cap=()):
            seen.append((suite, list(cap)))
            outcome = outcomes[suite]
            if outcome is not None:
                cases = "".join(f'<test type="T" method="m{i}" name="T.m{i}" result="{r}"/>' for i, r in enumerate(outcome))
                Path(xml).write_text(f"<assemblies><assembly>{cases}</assembly></assemblies>")
            with open(log, "a") as out:
                out.write(f"$ python3 xunit-run.py {suite} dotnet\nFailed to connect to bus\n")
            return (0 if outcome is not None else 1), 1.0

        patches = {"checkout": lambda *a: None, "build": lambda *a: [], "run_suite": run_suite,
                   "git": lambda cwd, *args: "0123456789abcdef", "memory_cap": lambda: cap}
        if bisect:
            patches["bisect"] = bisect
        saved = {k: getattr(run, k) for k in patches}
        saved_run, saved_argv = run.subprocess.run, sys.argv
        try:
            for k, v in patches.items():
                setattr(run, k, v)
            run.subprocess.run = lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr="")
            sys.argv = ["run.py", "--class", "cuda", "--workdir", str(work), *([] if bisect else ["--no-bisect"]),
                        "--suites", ",".join(outcomes)]
            with redirect_stdout(io.StringIO()):
                code = run.main()
        finally:
            for k, v in saved.items():
                setattr(run, k, v)
            run.subprocess.run, sys.argv = saved_run, saved_argv
        run_dir = next((work / "runs").iterdir())
        return code, seen, (run_dir / "report.md").read_text(), json.loads((run_dir / "new-failures.json").read_text())

    def test_suites_without_results_are_reported_and_drafted_once(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            outcomes = {"Sharplight.Families.Tests": None, "Sharplight.Cuda.Tests": ["Pass", "Pass"]}
            code, seen, report, drafts = self.night(work, outcomes)
            self.assertEqual(code, 1)
            self.assertEqual(seen, [("Sharplight.Families.Tests", []), ("Sharplight.Cuda.Tests", [])])
            self.assertIn("WARNING: systemd-run --user --scope does not work here", report)
            self.assertIn("WARNING: 1 of 2 suites produced no test results", report)
            self.assertIn("**no results** (exit 1)", report)
            self.assertIn("Suites without results: 1 (1 newly broken", report)
            self.assertEqual([d["suite"] for d in drafts], ["Sharplight.Families.Tests"])
            self.assertIn("produced no test results", drafts[0]["title"])
            self.assertIn("Failed to connect to bus", drafts[0]["body"])
            self.assertEqual(file_pending.search_query(drafts[0]), "Sharplight.Families.Tests no test results")
            state = json.loads((work / "state.json").read_text())
            self.assertEqual(state["suites"]["Sharplight.Families.Tests"], {"broken_since": "0123456789abcdef"})

            # Still broken the next night: reported, not drafted again.
            for d in (work / "runs").iterdir():
                for f in d.iterdir():
                    f.unlink()
                d.rmdir()
            code, _, report, drafts = self.night(work, outcomes)
            self.assertEqual(code, 1)
            self.assertEqual(drafts, [])
            self.assertIn("Suites without results: 1 (0 newly broken", report)

            # Back with results: the breakage is cleared, the suite gets a baseline.
            for d in (work / "runs").iterdir():
                for f in d.iterdir():
                    f.unlink()
                d.rmdir()
            code, _, report, drafts = self.night(work, {"Sharplight.Families.Tests": ["Pass"], "Sharplight.Cuda.Tests": ["Pass"]})
            self.assertEqual(code, 0)
            self.assertNotIn("no test results", report)
            state = json.loads((work / "state.json").read_text())
            self.assertNotIn("broken_since", state["suites"]["Sharplight.Families.Tests"])

    def test_failures_that_pass_alone_at_head_are_one_draft(self):
        # #1637: an OOM night failed 54 tests that all passed when probed; they were filed one by one "since <newest merge>".
        def bisect(worktree, suite, env, tests, *rest):
            return {t: None for t in tests}

        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            self.night(work, {"Sharplight.TextToSpeech.Tests": ["Pass"] * 4})  # the baseline
            for d in (work / "runs").iterdir():
                for f in d.iterdir():
                    f.unlink()
                d.rmdir()
            code, _, report, drafts = self.night(work, {"Sharplight.TextToSpeech.Tests": ["Fail", "Fail", "Pass", "Fail"]},
                                                 bisect=bisect)
            self.assertEqual(code, 1)
            self.assertEqual(len(drafts), 1)
            self.assertIn("3 tests of Sharplight.TextToSpeech.Tests failed only in the full run", drafts[0]["title"])
            self.assertEqual(drafts[0]["priority"], "medium")
            self.assertIn("Failed only in the full run (pass in isolation at 012345678, not bisected): 3 tests", report)
            self.assertIn("New failures: 0", report)
            state = json.loads((work / "state.json").read_text())
            self.assertFalse(any(e["status"] == "fail" for e in state["tests"].values()))

    def test_cap_wraps_only_the_big_suites(self):
        commands = []
        saved = run.sh
        try:
            run.sh = lambda command, cwd, env=None, log=None, timeout=None: commands.append(command) or 0
            for suite in ("Sharplight.Vision.Tests", "Sharplight.Cuda.Tests"):
                run.run_suite(Path("/w"), suite, {}, Path("/w/x.xml"), None, 90, cap=run.MEMORY_CAP)
            run.run_suite(Path("/w"), "Sharplight.Vision.Tests", {}, Path("/w/x.xml"), None, 90, cap=[])
        finally:
            run.sh = saved
        self.assertIn("systemd-run", commands[0])
        self.assertNotIn("systemd-run", commands[1])
        self.assertNotIn("systemd-run", commands[2])
        self.assertEqual(commands[2][commands[2].index("10") + 1], "dotnet")

    def test_serial_suites_run_one_class_at_a_time(self):
        commands = []
        saved = run.sh
        try:
            run.sh = lambda command, cwd, env=None, log=None, timeout=None: commands.append(command) or 0
            run.run_suite(Path("/w"), "Sharplight.AudioModels.Tests", {}, Path("/w/x.xml"), None, 90, ["-method", "T.M"], cap=run.MEMORY_CAP)
            run.run_suite(Path("/w"), "Sharplight.Families.Tests", {}, Path("/w/x.xml"), None, 90, cap=run.MEMORY_CAP)
        finally:
            run.sh = saved
        self.assertIn("systemd-run", commands[0])
        self.assertEqual(commands[0][-4:], ["-method", "T.M", "-maxThreads", "1"])
        self.assertNotIn("-maxThreads", commands[1])

    def test_speech_suite_runs_serially_in_the_memory_cap(self):
        # #1633: the parallel Speech classes passed the 24 GB scope (exit 137, no result XML).
        self.assertIn("Sharplight.Speech.Tests", run.SERIAL_SUITES)
        self.assertIn("Sharplight.Speech.Tests", run.BIG_SUITES)

    def test_vision_suite_runs_serially_in_the_memory_cap(self):
        # #1634: the parallel Vision classes passed the 24 GB scope (exit 137 after 11:43, no result XML).
        self.assertIn("Sharplight.Vision.Tests", run.SERIAL_SUITES)
        self.assertIn("Sharplight.Vision.Tests", run.BIG_SUITES)


def outcome(failed):
    return "Fail" if failed else "Pass"


ASSERT = ("Xunit.Sdk.TrueException", "3 recycles: Cα RMSD 1.1804 Å")
DEVICE_OOM = ("Sharplight.Runtime.DeviceOutOfMemoryException",
              "Sharplight.Runtime.DeviceOutOfMemoryException : NVIDIA GeForce RTX 5090: out of memory allocating 4.0 MiB")
PLACEMENT = ("System.InsufficientMemoryException",
             "System.InsufficientMemoryException : Model does not fit: needs 2.56 GiB, group 'fold0' (0.05 GiB) has no room")
NO_DEVICE = "Skip:No cuda device."


def case_xml(test, state, name=None):
    """One <test> of a result XML: state "Pass", "Skip:<reason>", "NotRun" or an (exception type, message) failure."""
    head = f'<test type="{test.rsplit(".", 1)[0]}" method="{test.rsplit(".", 1)[1]}" name="{name or test}"'
    if isinstance(state, tuple):
        return f'{head} result="Fail"><failure exception-type="{state[0]}"><message>{state[1]}</message></failure></test>'
    if state.startswith("Skip:"):
        return f'{head} result="Skip"><reason>{state[5:]}</reason></test>'
    return f'{head} result="{state}"/>'


class BisectTests(unittest.TestCase):
    """bisect() probes bad first (#1637): a test that passes alone there is no regression, and an all-pass history blames no commit.
    #2168: only a pass is good; skips, resource failures and other exceptions are inconclusive."""

    def bisect(self, failing_at, tests=("T.a",), commits=("c1", "c2", "c3", "c4"), defined=None, max_probes=8):
        """failing_at(commit, attempt) -> a set of failing tests (Assert failures, the rest pass) or {test: state} (case_xml's states;
        a test left out does not exist at the commit). defined(commit) -> whether git grep finds the test (None: git fails)."""
        probed = []

        def run_suite(worktree, suite, env, xml, log, timeout, filters=(), cap=()):
            commit = current[0]
            attempt = sum(1 for c in probed if c == commit)
            probed.append(commit)
            states = failing_at(commit, attempt) if failing_at.__code__.co_argcount == 2 else failing_at(commit)
            if isinstance(states, (set, frozenset)):
                states = {t: (ASSERT if t in states else "Pass") for t in tests}
            cases = "".join(case_xml(t.split("(")[0], state, t) for t, state in states.items())
            Path(xml).write_text(f"<assemblies><assembly>{cases}</assembly></assemblies>")
            return 0, 1.0

        current = [None]
        patches = {"checkout": lambda worktree, commit: current.__setitem__(0, commit), "build": lambda *a: [],
                   "run_suite": run_suite, "first_parent_commits": lambda *a: list(commits),
                   "test_defined": lambda worktree, suite, test, commit: defined(commit) if defined else True}
        saved = {k: getattr(run, k) for k in patches}
        try:
            for k, v in patches.items():
                setattr(run, k, v)
            with tempfile.TemporaryDirectory() as folder:
                found = run.bisect(Path(folder), "S", {}, list(tests), "c0", commits[-1], Path(folder), None, max_probes, 90)
        finally:
            for k, v in saved.items():
                setattr(run, k, v)
        return found, probed

    def test_all_pass_probes_yield_no_first_bad_commit(self):
        found, probed = self.bisect(lambda commit: set())
        self.assertEqual(found, {"T.a": None})
        self.assertEqual(probed, ["c4"])  # one probe at bad, no bisect

    def test_a_reproduced_failure_is_bisected(self):
        found, _ = self.bisect(lambda commit: {"T.a"} if commit in ("c3", "c4") else set())
        self.assertEqual(found["T.a"][:4], ("c3", "c2", True, False))
        self.assertIsNone(found["T.a"].note)

    def test_only_the_reproduced_tests_are_bisected(self):
        found, probed = self.bisect(lambda commit: {"T.a"} if commit == "c4" else set(), tests=("T.a", "T.b"))
        self.assertEqual(found["T.a"][:3], ("c4", "c3", True))
        self.assertIsNone(found["T.b"])
        self.assertEqual(probed.count("c4"), 1)  # bad's probe is cached

    def test_the_2162_night_blames_no_merge(self):
        # #2162: the test failed with the same assertion everywhere; the "good" probes had been a device OOM, a placement OOM and a skip.
        states = {"c1": NO_DEVICE, "c2": PLACEMENT, "c3": DEVICE_OOM}
        found, probed = self.bisect(lambda c: {"T.a": states.get(c, ASSERT)}, commits=("c1", "c2", "c3", "c4", "c5", "c6"))
        culprit = found["T.a"]
        self.assertIsNone(culprit.first_bad)
        self.assertIn("first bad merge unknown", culprit.note)
        reasons = dict(culprit.inconclusive)
        self.assertEqual(reasons["c1"], "skipped: No cuda device.")
        self.assertEqual(reasons["c2"], "GPU OOM")
        self.assertEqual(reasons["c3"], "GPU OOM")
        self.assertEqual(probed.count("c2"), 2)  # retried once
        since, origin, issues = run.describe_culprit(culprit, "c6c6c6c6c6c6", lambda c: self.fail("no merge to describe"))
        self.assertEqual((since, issues), ("", []))
        self.assertIn("No first bad merge", origin)
        self.assertIn("c2: GPU OOM", origin)

    def test_an_oom_that_passes_on_retry_is_good(self):
        found, probed = self.bisect(lambda c, attempt: {"T.a": DEVICE_OOM if attempt == 0 else "Pass"} if c in ("c1", "c2")
                                    else {"T.a": ASSERT})
        self.assertEqual(found["T.a"][:3], ("c3", "c2", True))
        self.assertEqual(probed, ["c4", "c2", "c2", "c3"])

    def test_another_exception_is_inconclusive(self):
        null = ("System.NullReferenceException", "System.NullReferenceException : Object reference not set")
        states = {"c1": "Pass", "c2": null, "c3": ASSERT, "c4": ASSERT}
        found, probed = self.bisect(lambda c: {"T.a": states[c]})
        culprit = found["T.a"]
        self.assertIsNone(culprit.first_bad)
        self.assertEqual(culprit.last_good, "c1")
        self.assertEqual(culprit.inconclusive, (("c2", "fails differently (System.NullReferenceException)"),))
        self.assertEqual(probed.count("c2"), 1)  # a different failure is not retried

    def test_the_good_end_is_probed_when_the_search_ends_next_to_it(self):
        found, probed = self.bisect(lambda c: {"T.a": "Pass" if c == "c0" else ASSERT})
        self.assertEqual(found["T.a"][:3], ("c1", "c0", True))
        self.assertEqual(probed[-1], "c0")

    def test_a_test_failing_at_the_good_end_is_no_regression(self):
        found, _ = self.bisect(lambda c: {"T.a"})
        self.assertIsNone(found["T.a"].first_bad)
        self.assertIn("fails at the good end c0 as well", found["T.a"].note)

    def test_a_skip_at_the_good_end_leaves_the_merge_unknown(self):
        found, _ = self.bisect(lambda c: {"T.a": NO_DEVICE if c == "c0" else ASSERT})
        self.assertIsNone(found["T.a"].first_bad)
        self.assertEqual(found["T.a"].inconclusive, (("c0", "skipped: No cuda device."),))

    def test_a_test_failing_since_it_was_added_is_no_regression(self):
        commits = ("c1", "c2", "c3", "c4", "c5", "c6")
        found, probed = self.bisect(lambda c: {"T.a": ASSERT} if c >= "c3" else {}, commits=commits, defined=lambda c: c >= "c3")
        culprit = found["T.a"]
        self.assertEqual(culprit[:4], ("c3", "c2", True, True))
        self.assertNotIn("c1", probed)
        self.assertNotIn("c2", probed)  # git grep, no probe
        since, origin, _ = run.describe_culprit(culprit, "c6", lambda c: ("Merge issue-1851: ESMFold", [1851]))
        self.assertEqual(since, " since it was added in #1851")
        self.assertIn("fails since it was added", origin)

    def test_a_test_absent_at_a_probe_counts_as_added(self):
        found, _ = self.bisect(lambda c: {"T.a": ASSERT} if c >= "c3" else {}, defined=lambda c: None)
        self.assertEqual(found["T.a"][:4], ("c3", "c2", True, True))

    def test_only_the_cases_that_failed_at_bad_count(self):
        # A skipped cpu row of the theory says nothing about its failing vulkan row.
        found, _ = self.bisect(lambda c: {"T.a(vulkan)": ASSERT if c >= "c3" else "Pass",
                                          "T.a(cpu)": "Skip:no model" if c == "c2" else "Pass"})
        self.assertEqual(found["T.a"][:3], ("c3", "c2", True))
        self.assertEqual(found["T.a"].inconclusive, ())

    def test_full_run_only_draft_is_one_medium_issue_per_suite(self):
        failures = {f"T.m{i}": (f"T.m{i}", f"System.InsufficientMemoryException : Model does not fit: needs {i}.5 GiB, has no room")
                    for i in range(3)}
        results = {"S": {"exit": 1, "total": 56, "failed": 3}, "Sharplight.Vision.Tests": {"exit": 137, "seconds": 700, "failed": None}}
        draft = run.full_run_only_draft("cpu", "S", failures, "f87183507abc", results, None)
        self.assertIn("3 tests of S failed only in the full run", draft["title"])
        self.assertIn("pass in isolation at f87183507", draft["title"])
        self.assertEqual(draft["priority"], "medium")
        self.assertIsNone(draft["first_bad"])
        self.assertIn("Memory pressure on the host", draft["body"])
        self.assertIn("| 3 |", draft["body"])  # one message row for the three sizes
        self.assertIn("Sharplight.Vision.Tests: exit 137", draft["body"])
        self.assertNotIn("since", draft["title"])
        self.assertEqual(file_pending.search_query(draft), "S failed only in the full run")


OOM = "System.InsufficientMemoryException : Model does not fit: needs 14.22 GiB, layers.7 has no room"


def occupancy(foreign_percent, foreign_mib=None):
    """A gpu_occupancy summary of a 96 GiB GPU."""
    foreign_mib = foreign_percent * 983.04 if foreign_mib is None else foreign_mib
    return {"used_before_mib": foreign_mib, "total_mib": 98304, "foreign_before_mib": foreign_mib, "peak_foreign_mib": foreign_mib,
            "peak_foreign_percent": foreign_percent, "samples": 3,
            "foreign": [{"pid": 4711, "name": "/home/x/.venvs/vllm/bin/python3", "mib": foreign_mib, "gpu": "0"}] if foreign_mib else []}


class ResultsTests(unittest.TestCase):
    """results() (#2158): the failed cases of a theory share the type.method key; none of them is dropped."""

    OOM = "System.InsufficientMemoryException : Model does not fit: needs 17.74 GiB, group 'layers.23' (0.72 GiB) has no room"

    def parse(self, *cases):
        with tempfile.TemporaryDirectory() as folder:
            xml = Path(folder) / "r.xml"
            tests = "".join(
                f'<test type="T" method="m" name="T.m(family: {family})" result="{"Fail" if message else "Pass"}">'
                + (f"<failure><message>{message}</message></failure>" if message else "") + "</test>" for family, message in cases)
            xml.write_text(f"<assemblies><assembly><collection>{tests}</collection></assembly></assemblies>")
            return run.results(xml)

    def test_every_failed_case_of_a_theory_is_kept(self):
        failed, total = self.parse(("hunyuan", self.OOM.replace("17.74", "0.54")), ("ltx", self.OOM), ("wan", None))
        self.assertEqual(total, 3)
        self.assertEqual(list(failed), ["T.m"])
        self.assertEqual(failed.cases, 2)
        name, message = failed["T.m"]
        self.assertEqual(name, "T.m(family: hunyuan); T.m(family: ltx)")
        self.assertIn("0.54 GiB", message)
        self.assertIn("17.74 GiB", message)

    def test_a_real_failure_wins_over_a_placement_oom_of_another_case(self):
        failed, _ = self.parse(("hunyuan", self.OOM), ("ltx", "Assert.True() Failure: preview tint"))
        self.assertEqual(failed["T.m"][1], "Assert.True() Failure: preview tint")
        self.assertFalse(run.gpu_occupancy.is_placement_oom(failed["T.m"][1]))


class FakeWatch:
    def __init__(self, summary):
        self.value = summary

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def summary(self):
        return self.value


def fake_gpu(summaries, waits=None):
    """A NightGpu whose watches return the next summary of summaries (a list, or a function of the label-less call count)."""
    calls = []

    def watch():
        calls.append(1)
        return FakeWatch(summaries(len(calls)) if callable(summaries) else summaries[len(calls) - 1])

    def wait(budget, note):
        if waits is not None:
            waits.append(budget)
        return 60.0

    return run.NightGpu("0", 10.0, 30, watch=watch, wait=wait)


class GpuOccupancyTests(unittest.TestCase):
    """#1686: occupancy of the night's GPU, foreign = compute apps outside the run's process tree."""

    SMI_GPUS = "0, GPU-aaaa1111, 90000, 98304\n1, GPU-bbbb2222, 500, 24564\n"
    SMI_APPS = ("GPU-aaaa1111, 4711, /home/x/.venvs/vllm/bin/python3, 88000\n"
                "GPU-aaaa1111, 301, /w/tests/Sharplight.Speech.Tests, 1500\n"
                "GPU-bbbb2222, 900, Xorg, 300\n")
    PS = "  1     0\n200     1\n300   200\n301   300\n4711     1\n"

    def query(self, command, timeout=60):
        if command[0] == "ps":
            return self.PS
        return self.SMI_GPUS if "--query-gpu=index,uuid,memory.used,memory.total" in command else self.SMI_APPS

    def test_foreign_processes_are_outside_the_run_tree(self):
        sample = run.gpu_occupancy.sample("0", own_pid=200, query=self.query)
        self.assertEqual([p["pid"] for p in sample["foreign"]], [4711])
        self.assertEqual(sample["foreign_mib"], 88000)
        self.assertEqual(sample["total_mib"], 98304)
        self.assertAlmostEqual(sample["foreign_percent"], 100 * 88000 / 98304)

    def test_all_gpus_without_cuda_visible_devices(self):
        sample = run.gpu_occupancy.sample(None, own_pid=200, query=self.query)
        self.assertEqual(sorted(p["pid"] for p in sample["foreign"]), [900, 4711])
        self.assertEqual(len(sample["gpus"]), 2)
        only_second = run.gpu_occupancy.sample("GPU-bbbb", own_pid=200, query=self.query)
        self.assertEqual([p["pid"] for p in only_second["foreign"]], [900])

    def test_no_nvidia_smi_is_no_sample(self):
        def missing(command, timeout=60):
            raise FileNotFoundError("nvidia-smi")
        self.assertIsNone(run.gpu_occupancy.sample("0", query=missing))

    def test_watch_keeps_the_first_and_the_most_foreign_sample(self):
        values = iter([{"used_mib": 1000, "total_mib": 98304, "foreign_mib": 0, "foreign_percent": 0.0, "foreign": []},
                       {"used_mib": 90000, "total_mib": 98304, "foreign_mib": 88000, "foreign_percent": 89.5,
                        "foreign": [{"pid": 4711, "name": "python3", "mib": 88000, "gpu": "0"}]}])
        watch = run.gpu_occupancy.Watch(interval=0, sampler=lambda: next(values))
        with watch:
            watch._take()  # a sample taken while the suite runs
        summary = watch.summary()
        self.assertEqual(summary["used_before_mib"], 1000)
        self.assertEqual(summary["peak_foreign_mib"], 88000)
        self.assertTrue(run.gpu_occupancy.shared(summary, 10))
        self.assertIn("4711 python3 (85.9 GiB)", run.gpu_occupancy.describe(summary))

    def test_unlisted_memory_before_the_suite_is_foreign(self):
        # A Vulkan client may not be a compute app: before the suite starts, used memory nobody lists is someone else's.
        values = iter([{"used_mib": 60000, "total_mib": 98304, "foreign_mib": 0, "unlisted_mib": 59000, "foreign_percent": 0.0,
                        "foreign": []},
                       {"used_mib": 90000, "total_mib": 98304, "foreign_mib": 0, "unlisted_mib": 89000, "foreign_percent": 0.0,
                        "foreign": []}])
        watch = run.gpu_occupancy.Watch(interval=0, sampler=lambda: next(values))
        with watch:
            watch._take()  # during the suite: unlisted memory may be the suite's own
        summary = watch.summary()
        self.assertEqual(summary["peak_foreign_mib"], 59000)
        self.assertTrue(run.gpu_occupancy.shared(summary, 10))
        self.assertIn("not a compute app (57.6 GiB)", run.gpu_occupancy.describe(summary))

    def test_placement_oom_markers(self):
        self.assertTrue(run.gpu_occupancy.is_placement_oom(OOM))
        self.assertTrue(run.gpu_occupancy.is_placement_oom("group 'input' (0.00 GiB) has no room"))
        self.assertTrue(run.gpu_occupancy.is_placement_oom(
            "Sharplight.Runtime.DeviceOutOfMemoryException : out of memory allocating 512 MiB (ErrorOutOfDeviceMemory)"))
        self.assertTrue(run.gpu_occupancy.is_placement_oom(
            "The child test run could not open the device under test, so it skipped its tests (#2161): "
            "No usable cuda device: CUDA cuDevicePrimaryCtxRetain failed: out of memory (2)"))
        self.assertFalse(run.gpu_occupancy.is_placement_oom("Assert.Equal() Failure: expected 3, actual 4"))

    def test_wait_until_free_is_bounded(self):
        clock = [0.0]
        notes = []
        busy = {"foreign_percent": 90.0}
        waited = run.gpu_occupancy.wait_until_free("0", 10, 600, poll_seconds=30, sampler=lambda: busy, clock=lambda: clock[0],
                                                   sleep=lambda s: clock.__setitem__(0, clock[0] + s), note=notes.append)
        self.assertEqual(waited, 600)
        samples = iter([busy, busy, {"foreign_percent": 2.0}])
        clock[0] = 0.0
        waited = run.gpu_occupancy.wait_until_free("0", 10, 600, poll_seconds=30, sampler=lambda: next(samples),
                                                   clock=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                                                   note=notes.append)
        self.assertEqual(waited, 60)
        self.assertEqual(run.gpu_occupancy.wait_until_free("0", 10, 600, sampler=lambda: None), 0.0)

    def test_night_gpu_spends_one_wait_budget(self):
        waits = []
        gpu = fake_gpu([occupancy(0)] * 3, waits)
        for i in range(3):
            gpu.watched(f"S{i}", lambda: None)
        self.assertEqual(waits, [1800, 1740, 1680])
        self.assertEqual([label for label, _ in gpu.log], ["S0", "S1", "S2"])


class SharedGpuBisectTests(unittest.TestCase):
    """#1686: a GPU placement OOM on a shared GPU is not blamed on a merge."""

    def bisect(self, failing_at, summary_at, commits=("c1", "c2", "c3", "c4")):
        probed = []
        current = [None]

        def run_suite(worktree, suite, env, xml, log, timeout, filters=(), cap=()):
            commit = current[0]
            probed.append(commit)
            message = failing_at(commit)
            case = (f'<test type="T" method="a" name="T.a" result="Fail"><failure><message>{message}</message></failure></test>'
                    if message else '<test type="T" method="a" name="T.a" result="Pass"/>')
            Path(xml).write_text(f"<assemblies><assembly>{case}</assembly></assemblies>")
            return 0, 1.0

        gpu = fake_gpu(lambda n: summary_at(current[0]))
        patches = {"checkout": lambda worktree, commit: current.__setitem__(0, commit), "build": lambda *a: [],
                   "run_suite": run_suite, "first_parent_commits": lambda *a: list(commits)}
        saved = {k: getattr(run, k) for k in patches}
        try:
            for k, v in patches.items():
                setattr(run, k, v)
            with tempfile.TemporaryDirectory() as folder:
                found = run.bisect(Path(folder), "S", {}, ["T.a"], "c0", commits[-1], Path(folder), None, 8, 90, gpu=gpu)
        finally:
            for k, v in saved.items():
                setattr(run, k, v)
        return found, probed, gpu

    def test_oom_at_head_on_a_shared_gpu_is_not_bisected(self):
        found, probed, gpu = self.bisect(lambda c: OOM, lambda c: occupancy(90))
        self.assertEqual(found, {"T.a": "shared"})
        self.assertEqual(probed, ["c4"])
        self.assertEqual([label for label, _ in gpu.log], ["probe c4 S"])

    def test_oom_at_head_on_an_idle_gpu_is_bisected(self):
        found, _, _ = self.bisect(lambda c: OOM if c in ("c3", "c4") else None, lambda c: occupancy(1))
        self.assertEqual(found["T.a"][:3], ("c3", "c2", True))

    def test_a_shared_oom_inside_the_range_is_unknown(self):
        # c4 fails on an idle GPU (a real regression); c2's probe hits a busy GPU: unknown (also on its retry, #2168), so c3 is probed
        # instead.
        found, probed, _ = self.bisect(lambda c: OOM if c in ("c2", "c3", "c4") else None,
                                       lambda c: occupancy(90 if c == "c2" else 0))
        self.assertEqual(probed[:4], ["c4", "c2", "c2", "c3"])
        # c1 passes, so the first bad merge is c2 or c3: unknown (before #2168 c3 was blamed).
        self.assertIsNone(found["T.a"].first_bad)
        self.assertEqual(found["T.a"].last_good, "c1")
        self.assertEqual(found["T.a"].inconclusive, (("c2", "GPU OOM on a shared GPU"),))

    def test_other_failures_on_a_shared_gpu_are_bisected(self):
        found, _, _ = self.bisect(lambda c: "Assert.Equal() Failure" if c == "c4" else None, lambda c: occupancy(90))
        self.assertEqual(found["T.a"][:3], ("c4", "c3", True))

    def test_shared_draft_names_the_occupancy(self):
        failures = {f"T.m{i}": (f"T.m{i}", OOM) for i in range(2)}
        log = [("S", occupancy(91)), ("probe 012345678 S", occupancy(90))]
        draft = run.full_run_only_draft("vulkan", "S", failures, "0123456789ab", {"S": {"exit": 1, "total": 9, "failed": 2}}, None,
                                        shared=set(failures), occupancy=log)
        self.assertIn("2 tests of S failed with GPU placement OOMs on a shared GPU", draft["title"])
        self.assertIn("other processes held 91 % of VRAM", draft["title"])
        self.assertEqual(draft["priority"], "medium")
        self.assertIsNone(draft["first_bad"])
        self.assertIn("4711 python3 (", draft["body"])
        self.assertIn("- probe 012345678 S: GPU", draft["body"])
        self.assertEqual(file_pending.search_query(draft), "S on a shared GPU")

    def test_mixed_draft_keeps_the_full_run_title(self):
        failures = {"T.a": ("T.a", OOM), "T.b": ("T.b", OOM)}
        draft = run.full_run_only_draft("vulkan", "S", failures, "0123456789ab", {}, None, shared={"T.b"},
                                        occupancy=[("S", occupancy(50))])
        self.assertIn("had 1 failing tests in `S` that pass when run on their own", draft["body"])
        self.assertIn("Another 1 test of `S`", draft["body"])
        self.assertIn("failed only in the full run", draft["title"])
        self.assertIn("`T.b` (GPU placement OOM on a shared GPU)", draft["body"])


class SharedGpuNightTests(unittest.TestCase):
    """main() on a shared GPU (#1686): the occupancy is in the report, and a placement OOM is drafted as memory pressure."""

    def test_shared_oom_is_not_filed_as_a_regression(self):
        night = RunMainTests()
        gpu = fake_gpu(lambda n: occupancy(90))
        saved = run.NightGpu
        run.NightGpu = lambda *a, **k: gpu
        gpu.available = lambda: True
        saved_results = run.results

        def results(xml):
            failed, total = saved_results(xml)
            return ({k: (name, OOM) for k, (name, _) in failed.items()} if failed else failed), total
        try:
            run.results = results
            with tempfile.TemporaryDirectory() as folder:
                work = Path(folder)
                night.night(work, {"Sharplight.Speech.Tests": ["Pass", "Pass"]})
                for d in (work / "runs").iterdir():
                    for f in d.iterdir():
                        f.unlink()
                    d.rmdir()
                gpu.log.clear()
                code, _, report, drafts = night.night(work, {"Sharplight.Speech.Tests": ["Fail", "Pass"]})
                state = json.loads((work / "state.json").read_text())
        finally:
            run.NightGpu, run.results = saved, saved_results
        self.assertEqual(code, 1)
        self.assertEqual(len(drafts), 1)
        self.assertIn("on a shared GPU", drafts[0]["title"])
        self.assertIn("New failures: 0", report)
        self.assertIn("GPU placement OOMs on a shared GPU (not bisected, #1686): 1 tests", report)
        self.assertNotIn("Failed only in the full run", report)
        self.assertIn("GPU occupancy per suite and probe", report)
        self.assertIn("| GPU: used before / total, foreign peak |", report)
        self.assertIn("86.4 / 96.0 GiB, 86.4 GiB (90 %)", report)
        self.assertFalse(any(e["status"] == "fail" for e in state["tests"].values()))

    def night_with_probe(self, culprit):
        """The OOM night of #2159: the full run fails one test with a placement OOM on a busy GPU; bisect returns culprit for it."""
        night = RunMainTests()
        gpu = fake_gpu(lambda n: occupancy(87))
        saved = run.NightGpu
        run.NightGpu = lambda *a, **k: gpu
        gpu.available = lambda: True
        saved_results = run.results

        def results(xml):
            failed, total = saved_results(xml)
            return ({k: (name, OOM) for k, (name, _) in failed.items()} if failed else failed), total

        def bisect(worktree, suite, env, tests, *rest):
            return {t: culprit for t in tests}
        try:
            run.results = results
            with tempfile.TemporaryDirectory() as folder:
                work = Path(folder)
                night.night(work, {"Sharplight.TextToSpeech.Tests": ["Pass", "Pass"]})
                for d in (work / "runs").iterdir():
                    for f in d.iterdir():
                        f.unlink()
                    d.rmdir()
                gpu.log.clear()
                _, _, report, drafts = night.night(work, {"Sharplight.TextToSpeech.Tests": ["Fail", "Pass"]}, bisect=bisect)
        finally:
            run.NightGpu, run.results = saved, saved_results
        return report, drafts

    def test_a_shared_oom_that_passes_alone_is_the_shared_gpu_case(self):
        # #2159: BatchBench held 87 % of the GPU during the suite; the probe at head passed once it had gone.
        report, drafts = self.night_with_probe(None)
        self.assertEqual(len(drafts), 1)
        self.assertIn("1 tests of Sharplight.TextToSpeech.Tests failed with GPU placement OOMs on a shared GPU", drafts[0]["title"])
        self.assertIn("other processes held 87 % of VRAM", drafts[0]["title"])
        self.assertEqual(file_pending.search_query(drafts[0]), "Sharplight.TextToSpeech.Tests on a shared GPU")
        self.assertIn("GPU placement OOMs on a shared GPU (not bisected, #1686): 1 tests", report)
        self.assertNotIn("Failed only in the full run", report)

    def test_a_reproduced_failure_keeps_its_bisect_result(self):
        report, drafts = self.night_with_probe(run.Culprit("0123456789abcdef", "fedcba9876543210", True))
        self.assertEqual(len(drafts), 1)
        self.assertIn("fails on main", drafts[0]["title"])
        self.assertNotIn("on a shared GPU", drafts[0]["title"])


if __name__ == "__main__":
    unittest.main()
