# Model-support sections from #1359 on

One file per issue, `<issue>.md`, for a new model's or family's section; sections 1-45 stay in
[../model-support.md](../model-support.md) and are edited in place. The first line is `# #<issue>: <title> (<date>)`, subsections
`## ...` (no section numbers). The index at the end of model-support.md is regenerated at release
(`python3 tools/changelog/assemble.py model-support --write`), not per issue.
