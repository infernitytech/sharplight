#!/usr/bin/env python3
"""Compares two Sharplight.AndroidCheck results (#708): an Android run against the desktop run of the same build on the same CPU.

    compare.py ANDROID.json DESKTOP.json [LABEL]

With the same CPU tier (capability `isa`) the greedy ids must be equal and every ONNX output within 1e-4 of the largest value (in
practice they are bit-identical: the same kernels run). With different tiers (an emulator that hides AVX-512, say) the ids are compared
loosely (a divergence is a warning) and the ONNX outputs within 1e-2. The `libm` bit patterns (the platform math library's scalar
results, #1014) are compared too: differences are a notice, and they are named in the error of differing greedy ids. Prints GitHub annotations (`::notice` / `::warning` /
`::error`, title "android-check LABEL") and exits 1 on an error.
"""
import json
import sys


def ordered(bits: int, double: bool) -> int:
    """The bit pattern as an integer whose differences count ulps (negative values mirrored below zero)."""
    width = 64 if double else 32
    bits &= (1 << width) - 1
    sign = 1 << (width - 1)
    return -(bits & (sign - 1)) if bits & sign else bits


def libm_differences(android: dict, desktop: dict) -> list[str]:
    """One line per function whose results differ: how many of the inputs and by how many ulps at most."""
    a_all, d_all = android.get("libm", {}), desktop.get("libm", {})
    lines = []
    for name, a in a_all.items():
        d = d_all.get(name)
        if d is None or len(a) != len(d):
            continue
        double = name.startswith("Math.")
        diffs = [abs(ordered(x, double) - ordered(y, double)) for x, y in zip(a, d) if x != y]
        if diffs:
            lines.append(f"{name} {len(diffs)} of {len(a)} (max {max(diffs)} ulp)")
    return lines


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    with open(sys.argv[1], encoding="utf-8") as f:
        android = json.load(f)
    with open(sys.argv[2], encoding="utf-8") as f:
        desktop = json.load(f)
    title = "android-check " + (sys.argv[3] if len(sys.argv) > 3 else "")
    errors, warnings, notes = [], [], []

    a_isa, d_isa = android["capabilities"].get("isa"), desktop["capabilities"].get("isa")
    same_tier = a_isa == d_isa
    caps = android["capabilities"]
    notes.append(f"Android run: {android.get('rid', '?')}, {android['os']}, {android['device']}, isa {a_isa}, threads {caps.get('threads')}"
                 + (f", performance_cores {caps['performance_cores']}" if "performance_cores" in caps else "")
                 + (f", dotprod {caps['dotprod']}, rdm {caps['rdm']}" if "dotprod" in caps else ""))
    if not same_tier:
        warnings.append(f"CPU tiers differ (Android {a_isa}, desktop {d_isa}): loose comparison")

    libm = libm_differences(android, desktop)
    if "libm" in android and "libm" in desktop:
        notes.append("libm differs: " + ", ".join(libm) if libm else f"libm equal ({len(android['libm'])} functions)")

    if "llm" in android or "llm" in desktop:
        if "llm" not in android or "llm" not in desktop:
            errors.append("only one run has the LLM result")
        else:
            a, d = android["llm"], desktop["llm"]
            first = next((i for i, (x, y) in enumerate(zip(a["ids"], d["ids"])) if x != y), None)
            if first is None and len(a["ids"]) == len(d["ids"]):
                notes.append(f"{a['model']}: {len(a['ids'])} greedy ids equal ({a['seconds']:.1f} s on Android, "
                             f"{d['seconds']:.1f} s on the desktop): {(a['prompt'] + a['text'])!r}")
            else:
                first = min(len(a["ids"]), len(d["ids"])) if first is None else first
                message = (f"{a['model']}: greedy ids differ from step {first} (Android {a['ids'][first:first + 4]}, desktop "
                           f"{d['ids'][first:first + 4]}): Android {a['text']!r}, desktop {d['text']!r}"
                           + (f" (libm differs: {', '.join(libm)})" if libm else ""))
                (errors if same_tier else warnings).append(message)

    tolerance = 1e-4 if same_tier else 1e-2
    desktop_onnx = {o["model"]: o for o in desktop.get("onnx", [])}
    for a in android.get("onnx", []):
        d = desktop_onnx.pop(a["model"], None)
        if d is None:
            errors.append(f"{a['model']}: no desktop result")
            continue
        if len(a["values"]) != len(d["values"]):
            errors.append(f"{a['model']}: {len(a['values'])} values on Android, {len(d['values'])} on the desktop")
            continue
        scale = max(max((abs(v) for v in d["values"]), default=0.0), 1e-30)
        worst = max((abs(x - y) for x, y in zip(a["values"], d["values"])), default=0.0) / scale
        message = (f"{a['model']}: {a['output']} max difference {worst:.2e} of the largest value, argmax {a['argmax']} / {d['argmax']} "
                   f"({a['seconds'] * 1000:.0f} ms on Android)")
        (errors if worst > tolerance or a["argmax"] != d["argmax"] else notes).append(message)
    for name in desktop_onnx:
        errors.append(f"{name}: no Android result")

    for kind, items in (("notice", notes), ("warning", warnings), ("error", errors)):
        for item in items:
            print(f"::{kind} title={title}::{item}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
