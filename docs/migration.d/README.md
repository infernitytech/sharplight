# Breaking changes of the version in development

One file per issue, `<issue>.md`, instead of editing migration.md's newest section (#1359). Use `### <subsection>` headings
named like that section's subsections (`Packages`, `Changed behavior and defaults`, `C API (ABI 2)`, `API (old → new)`) and below
each the same markdown migration.md uses there:

```markdown
### API (old → new)

**Sharplight.Core: <what changed>** (#1234, why)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `Foo.Bar(int)` | `Foo.Bar(long)` | binary |
```

`tools/api-compat/check.py` reads these files together with migration.md. The release procedure (docs/releasing.md) merges
them in with `python3 tools/changelog/assemble.py migration --write --delete`.
