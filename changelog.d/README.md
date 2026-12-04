# Changelog entries of the version in development

One file per issue, `<issue>.md` (a second one `<issue>-2.md`), instead of editing CHANGELOG.md (#1359): parallel branches that
append to the same file conflict in the mgent server's merge. The release procedure (docs/releasing.md) merges them into
CHANGELOG.md with `python3 tools/changelog/assemble.py changelog --write --delete`; `... assemble.py changelog` previews it.

```markdown
### Added

- **Short title** (#1234, docs/benchmarks/1234.md): what changed for users, with numbers where measured.
  Continuation lines are indented by two spaces. `SHARPLIGHT_X=0` restores the old path.
```

Sections: `### Breaking`, `### Added`, `### Changed`, `### Fixed` (one or more per file, each with one or more `- ` bullets).
`python3 tools/changelog/assemble.py check` validates the files (CI "Style checks").
