# Benchmark sections from #1356 on

One file per issue, `<issue>.md` (a second one `<issue>-2.md`); §1-§405 are in [../benchmarks.md](../benchmarks.md). The first
line is `# #<issue>: <what was measured, the result> (<hardware>, <provider>) (<date>)`, subsections `## #<issue>.1 ...`.
Link a section as `benchmarks/<issue>.md` from docs/ (`../benchmarks.md#...` for the old sections from here). The index at the
end of benchmarks.md is regenerated at release (`python3 tools/changelog/assemble.py benchmarks --write`), not per issue.
