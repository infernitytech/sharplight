# Releasing

## Branches

- `main` is the unstable integration branch (`0.X-alpha`) every working branch (`issue-<n>`) merges into. There is no separate
  `develop` branch any more (it was merged into `main` and retired in #47); the stable line of each minor version lives on its
  release branch.
- Releases are cut from `release/vX.Y` branches with [Nerdbank.GitVersioning](https://github.com/dotnet/Nerdbank.GitVersioning)
  (`version.json` has `release.branchName = release/v{version}`).
- Versions: builds of `release/v*` are public releases (`0.1.7`); builds of `main` and everything else are prereleases with the
  commit id (`0.2.3-alpha.g1a2b3c4`; the published-build smoke test relies on the commit id in the unstable versions). The daily
  nuget.org prerelease of `main` is the exception: `0.2.0-alpha.<height>` ([Prerelease feed](#prerelease-feed)).

## What CI does

| Workflow | Trigger | Does |
|---|---|---|
| `ci.yml` | push to `main`, `release/**`; pull requests | restore, build, run every test suite that works on a hosted runner (not the Vulkan and ONNX conformance suites); check that every listed API break is described in docs/migration.md ([API compatibility](#api-compatibility)) |
| `packages.yml` | push to `release/**`; pull requests | pack the NuGet libraries (artifact); the pack fails on an API break against the last published version that is not listed ([API compatibility](#api-compatibility)). **Publishes to nuget.org only on `release/**` pushes** (stages them for `prerelease.yml`, which pushes them: [nuget.org publishing](#nugetorg-publishing-one-workflow-file)); never from `main` or a pull request. `main` is not packed here (since #891); its nuget.org prereleases come from `prerelease.yml` |
| `prerelease.yml` | after every `CI` run on `main`; after every `C API` / `Packages` run on `main` / `release/**` (nuget.org relay); daily 03:17 UTC (fallback only); manual | after a successful `main` push run: packs that run's commit with the native libraries the run built and publishes it to the GitHub Packages feed; the first such run once nuget.org has no alpha from the last 20 h also publishes it to nuget.org as `0.X.0-alpha.<height>` (trusted publishing, environment `nuget`; #1261). Manually from `main` with *publish-nuget-org*: the newest green `main` commit to nuget.org at once. A manual run without the box is a dry run ([Prerelease feed](#prerelease-feed)); the pack fails on an unlisted API break as in `packages.yml`. The only workflow that logs in to nuget.org: it also pushes what `c-api.yml` and `packages.yml` stage (job `nuget-org-relay`, #1386) |
| `studio.yml` | same (not for documentation-only changes) | Studio packages for 5 runtimes on native runners. `main` push: upload to R2, channels `<rid>-unstable`. `release/**` push: upload to R2, channels `<rid>-stable`, and attach the installers to the GitHub release `v<version>`. Pull requests and other branches: build only. Job `catalog`: validates `catalog/verified-models.json` and, on `main` pushes, uploads it to R2 as `catalog/v2/verified-models.json` and its legacy copy for hosts before #1902 as `catalog/verified-models.json` (docs/verified-catalog.md "Host features") |
| `c-api.yml` | same (not for documentation-only changes); daily 03:47 UTC (fallback); manual | the C API library ([c-api.md](c-api.md#distribution)) for linux-x64, linux-arm64, osx-arm64, win-x64 and win-arm64 on native runners (Linux linked against a glibc 2.27 sysroot), and through its `android` job (a call of `android.yml`, #799) for linux-bionic-arm64 / -x64: NativeAOT publish, release package (`packaging/c-api/package.sh`), C smoke test and Rust sample against that package (Android: C smoke test and CPU check in Android's user space), NuGet package `Sharplight.Native`. `release/**` push: the archives `sharplight-c-<version>-<rid>.*` go to the GitHub release `v<version>` and `Sharplight.Native` to nuget.org (through `prerelease.yml`, [nuget.org publishing](#nugetorg-publishing-one-workflow-file)); `main` push: `Sharplight.Native` to the GitHub Packages prerelease feed. Daily nuget.org alpha (#1265): the first green `main` push run once nuget.org has no `Sharplight.Native` alpha from the last 20 h repacks its archives as `0.X.0-alpha.<height>` for `prerelease.yml` to push; the 03:47 UTC schedule (fallback) and manual runs with *nuget-org-prerelease* build nothing and repack the newest green `main` push run's archives ([Prerelease feed](#prerelease-feed)). Other branches and pull requests: workflow artifacts `c-api-<rid>`, `c-api-nuget`. npm (#2119): every run packs the Node.js packages `sharplight` and `@sharplight/native-<os>-<cpu>` (job `npm`, a dry run); `release/**` pushes publish them (job `npm-publish`, [npm](#npm)). Rust (#2106): every build job runs the crates' `cargo test` against its package, job `rust` checks fmt / clippy / bindgen and packs the crates (`cargo package`); `release/**` pushes publish `sharplight-sys` and `sharplight` (job `crates-publish`, [crates.io](#cratesio)) |
| `studio-published-smoke.yml` | after every successful `Studio` run on `main`, nightly, manual | Tests the packages users get ([Published-build smoke test](#published-build-smoke-test)): downloads the newest unstable package of Linux x64, Windows x64 and macOS ARM64 from the update feed, starts it headless and runs `--smoke` |

## Release procedure

Before step 1, check the version's readiness gates: the 0.6 ones are in [release-readiness-0.6.md](release-readiness-0.6.md) (#972). They are the previous version published, the work in flight merged, all workflows green on one commit, and a release-candidate benchmark on the Mac mini.


1. **Prepare.** On a clean, up-to-date `main` (green CI):
   ```sh
   nbgv prepare-release          # creates release/v0.1 and bumps main's version.json to the next minor (0.2-alpha)
   git push origin release/v0.1 main
   ```
   (Install it with `dotnet tool install -g nbgv`.) With `firstUnstableTag: alpha` the release branch's version.json gets `0.1`
   (the `-alpha` suffix is removed); `main` moves on.
   **Assemble the per-issue fragments** (#1359) on `main` before `nbgv prepare-release`, as one commit:
   ```sh
   python3 tools/changelog/assemble.py changelog --write --delete   # changelog.d/*.md -> CHANGELOG.md "(in development)"
   python3 tools/changelog/assemble.py migration --write --delete   # docs/migration.d/*.md -> migration.md's newest section
   python3 tools/changelog/assemble.py benchmarks --write           # index of docs/benchmarks/ at the end of benchmarks.md
   python3 tools/changelog/assemble.py model-support --write        # index of docs/model-support/
   python3 tools/api-compat/check.py
   ```
   Then rename the "(in development)" heading to the version, drop its "Until the X.Y release ... changelog.d/" line and start a
   new `## X.Y+1 (in development)` section with that line and the two `changelog.d` marker comments.
   (`tools/changelog/check-shared-docs.py` accepts additions to CHANGELOG.md / migration.md in a change that deletes fragments.)
   Write the curated release notes as `docs/release-notes/vX.Y.md` on the release branch (and a line in `CHANGELOG.md`): for a
   stable version, `packaging/release-notes.sh` hands them to Velopack and `studio.yml` uses them for the GitHub release
   (otherwise both fall back to the commit subjects / GitHub's generated notes).
   **Breaking changes**: the release notes get a "Breaking changes since X.Y-1" section that links to the version's section of
   [migration.md](migration.md). Check that section against the API diff before writing it: `python3 tools/api-compat/check.py`
   must pass, and every package, default and behavior change of the version must be in it (see
   [API compatibility](#api-compatibility)). Rename the heading `## X.Y-1 → X.Y` if needed and drop "until 0.X is released".
2. **Stabilize.** Only fixes go onto `release/v0.1` (cherry-pick from `main`). Every push builds and tests,
   publishes the NuGet packages `0.1.N` (N = git height; `--skip-duplicate`) and the Studio packages on the `*-stable` channels.
   Installed stable Studio builds offer the update.
3. **Publish.** The last green push of the release branch is the release: the NuGet packages are on nuget.org (`Sharplight.Native`, the
   C API, from `c-api.yml`), the GitHub release `v0.1.N` has the Studio installers and the C API archives (`sharplight-c-0.1.N-<rid>.*`) (the tag is created by the workflow, never by hand), and R2 has the update feeds. Nothing
   else to do. Check the Actions run, then the GitHub release and `releases.<rid>-stable.json` at the update URL.
   **Check npm** (#2119): `npm view sharplight@X.Y.N` and `npm view @sharplight/native-linux-x64@X.Y.N` (and the other four platforms)
   must exist; a failed `npm-publish` job is re-run from the Actions page (it skips what npm has already).
   **Check crates.io** (#2106, once `CARGO_REGISTRY_TOKEN` is set): `cargo info sharplight@X.Y.N` and `cargo info sharplight-sys@X.Y.N`
   must exist; a failed `crates-publish` job is re-run (it skips what crates.io has already).
   **Check nuget.org** (#1395): `tools/nuget-org-packages.sh verify X.Y.N` must list every package as `ok` — all libraries of
   `src/` (but `Sharplight.Cuda.Blas`), `Sharplight.Native` and `Sharplight.Native.KernelCompiler.Android`. All of them are pushed by
   `prerelease.yml`'s `nuget-org-relay` after the release branch's green `Packages` and `C API` runs (see
   [nuget.org publishing](#nugetorg-publishing-one-workflow-file)); nuget.org indexes a push some minutes later. A missing package:
   look at the `prerelease.yml` run triggered by that `Packages` / `C API` run (the relay re-runs when the source run's failed jobs
   are re-run).
   Then move the API baseline to the version just published, on `main` and on the release branch (a commit on each): in
   `api/ApiCompat.props` set `SharplightApiBaselineVersion` to `X.Y.0` and `SharplightApiBaselinePackages` to the packages that
   version published, delete `api/suppressions/*.xml` (the breaks are released now), and start a `## X.Y → X.Y+1` section at the
   top of migration.md. From then on the release branch's patch versions must not break the API at all.
4. **Merge back.** Merge `release/v0.1` into `main` so fixes made on the branch are not lost (`git merge release/v0.1` on `main`;
   resolve the `version.json` conflict in favor of `main`'s, which stays on the next `-alpha` version).

Hotfixes: fix on `release/vX.Y`, push, merge back as in step 4.

## API compatibility

Customers pin exact versions, so every API break must be visible before they upgrade (#658). On 0.x a minor version may break
the API, but only when the break is listed in [migration.md](migration.md) (old → new, per version, with renamed or removed
packages and changed defaults).

- **Baseline**: `api/ApiCompat.props` names the last version published on nuget.org (`SharplightApiBaselineVersion`, now 0.3.3;
  0.4 and 0.5 were never published) and its packages. For those packages `dotnet pack` runs the SDK's package validation (ApiCompat,
  `Directory.Build.targets`): it downloads the baseline package at restore time and compares the assemblies, parameter names
  included. Packages added since the baseline are not compared. `-p:SharplightApiCompat=false` turns the check off for a local
  pack.
- **Listed breaks**: `api/suppressions/<PackageId>.xml` holds the breaks accepted since the baseline (ApiCompat suppression format).
  A break that is not in it fails `dotnet pack`, so the `pack` job of `packages.yml` fails on every pull request that adds one, and
  `ci.yml`'s step "Package validation" fails the push run of `main` for board branches (merged without a pull request; #1834: an
  unlisted break otherwise first fails `prerelease.yml`'s pack and stops the nuget.org alphas). Workers run `tools/api-compat/suppress.sh`
  (about a minute) whenever they change a public member of a baseline package, a parameter with a default included.
- **Described breaks**: `tools/api-compat/check.py` (CI step "API breaks are documented" in `ci.yml`) fails unless every suppressed
  type or member is named in migration.md and every baseline package is still built from `src/` or named there.

An intended break:

1. Make the change, then run `tools/api-compat/suppress.sh` (needs the .NET SDK and network access to nuget.org; builds and packs
   the solution in Release, rewrites `api/suppressions/*.xml` and runs `check.py`).
2. Add the break for the newest section of migration.md as `docs/migration.d/<issue>.md` (#1359: one file per issue, so parallel
   branches don't conflict; format in `tools/changelog/assemble.py`): old → new, and what callers do instead. Say "binary only"
   when code compiles unchanged (a parameter with a default added): dependent libraries still have to be rebuilt.
3. Commit the suppression files and the fragment with the change. A reviewer sees the break in the diff of `api/suppressions`.

Changed defaults and behavior (an endpoint that answers differently, a different default device or option value) are not visible
to ApiCompat: add them under `### Changed behavior and defaults` in the same `docs/migration.d/<issue>.md`, in the same change.

### Breaking changes until 1.0

Decision of 2026-12-02 (#1062): until 1.0 the API is still being made final, so the right API wins over compatibility.

- Remove legacy overloads, compatibility shims, `[Obsolete]` forwarders, duplicate entry points and old option / JSON / configuration names
  instead of keeping them next to the new ones. Don't add new forwarders "for old callers".
- Every break still goes through the mechanism above (`tools/api-compat/suppress.sh` + an old → new entry in migration.md), so customers
  see it before they upgrade. No silent breaks: a removed configuration key or changed default is listed under "Changed behavior and
  defaults" by hand.
- From 0.6 on, a minor version (0.7, 0.8, ...) may still break, and every break is listed. Patch versions never break. After 1.0 there
  are no breaks outside major versions.
- The open API work before 0.6 is tracked in [api-review-0.6.md](api-review-0.6.md).

## Prerelease feed

`main`'s prerelease packages go to two feeds (#1061):

| Feed | When | Version | Restore |
|---|---|---|---|
| nuget.org | about once a day: the first green CI push run of `main` once nuget.org has no alpha from the last 20 h and not that height's (#1261); on demand with *Run workflow* → *publish-nuget-org* (from `main` only) | `0.6.0-alpha.<height>` | anonymous: `dotnet add package Sharplight --prerelease` |
| GitHub Packages | every green CI push run of `main` | `0.6.<height>-alpha.g<commit>` | needs a login (below) |

`<height>` is Nerdbank.GitVersioning's version height (`main`'s commits since `version.json`'s version changed), so the nuget.org
versions are ordered and unique on `main`: they sort above every 0.3.x and below 0.6.0 and the release branch's later
0.6.N. nbgv's own `0.6.<height>-alpha.g<commit>` would sort above 0.6.N for N < height, so it never goes to nuget.org: the pack
step passes `-p:SharplightPackageVersion=0.6.0-alpha.<height>` (`Directory.Build.targets` sets `PackageVersion` after nbgv's
`GetBuildVersion`; package dependencies on the other Sharplight packages take the same version, assembly versions stay nbgv's).
After `nbgv prepare-release` moves `main` to the next minor, the alphas continue as `0.7.0-alpha.<height>`. nuget.org versions
are permanent and listed, hence the daily rate; old alphas may be unlisted by hand on nuget.org (*Manage package* → *Listing*).
Package validation compares the alphas with the API baseline (`api/ApiCompat.props`, 0.3.3) like any other pack.

`prerelease.yml` (job `pack`) picks the CI run — the triggering one for `workflow_run`, the newest green push run of `main`
(`gh run list`) for the schedule and manual runs —, checks out its head commit, downloads the run's `native-audio-*` /
`native-ffmpeg-*` artifacts (so it needs no macOS runner), lets `tools/prerelease-target.sh` choose feeds and versions, builds, packs
(artifact `packages-<version>`) and pushes GitHub Packages builds with the workflow's `GITHUB_TOKEN` (`packages: write`,
`--skip-duplicate`). When the daily alpha is due, a `workflow_run` packs the same build a second time with the nuget.org version
(artifact `packages-0.6.0-alpha.<height>`).

When the nuget.org alpha is due (#1261), `tools/prerelease-target.sh` decides:

| Trigger | nuget.org alpha |
|---|---|
| `workflow_run` (green CI push run of `main`) | when nuget.org has no listed prerelease of `Sharplight` published in the last 20 h (`NUGET_MIN_AGE_HOURS`; registration index, `published`) and not this height's version (flat-container index). 20 h rather than 24 so the daily time does not drift later every day. A failed nuget.org lookup only warns: GitHub Packages still gets the build, the next green run tries again |
| `schedule` (fallback, 03:17 UTC) | the same rule, for the newest green CI push run |
| `workflow_dispatch` with *publish-nuget-org* | whenever this height's version is new (manual: no day rule) |
| `workflow_dispatch` without it | dry run: packs the nuget.org version as an artifact, publishes nothing |

Job `publish-nuget-org` (environment `nuget`, `id-token: write`) first checks again (`tools/prerelease-target.sh recheck`): another
run may have published since this one's pack job decided, and nuget.org lists a push only minutes later, so it also looks for a
`nuget-org-pushed-sharplight` marker artifact (uploaded after every successful push) of another `prerelease.yml` run in the last
20 h (`tools/nuget-org-recent.sh`, one GitHub API call; not for manual runs). Then it logs in with
trusted publishing and pushes to nuget.org like `packages.yml` (packages above nuget.org's 250 MB, i.e. `Sharplight.Cuda.Blas`,
are skipped with a warning). The job summaries say why a run did or did not publish to nuget.org. Dry-run the decision locally
(`NUGET_INDEX` / `NUGET_REGISTRATION` take `file://` fixtures, `NUGET_INDEX=none` skips the lookups):

```bash
# a green CI run: feed=github, nuget_org=true|false, nuget_version=0.6.0-alpha.323, note=<why>
EVENT_NAME=workflow_run MAJOR_MINOR=0.6 HEIGHT=323 PRERELEASE=-alpha NBGV_VERSION=0.6.323-alpha.g70c95c69fc tools/prerelease-target.sh
# the fallback schedule / a manual publication / a manual dry run
EVENT_NAME=schedule MAJOR_MINOR=0.6 HEIGHT=323 PRERELEASE=-alpha NBGV_VERSION=x tools/prerelease-target.sh
EVENT_NAME=workflow_dispatch PUBLISH_NUGET_ORG=true MAJOR_MINOR=0.6 HEIGHT=323 PRERELEASE=-alpha NBGV_VERSION=x tools/prerelease-target.sh
EVENT_NAME=workflow_dispatch PUBLISH_NUGET_ORG=false MAJOR_MINOR=0.6 HEIGHT=323 PRERELEASE=-alpha NBGV_VERSION=x tools/prerelease-target.sh
# the publish job's recheck (RECENT_PUBLICATION = another run's push job URL, if any)
EVENT_NAME=workflow_run NUGET_VERSION=0.6.0-alpha.323 tools/prerelease-target.sh recheck
```

Forks, pull requests, other branches, failed and cancelled CI runs never publish; release versions are built by `packages.yml` /
`c-api.yml` on `release/*` and pushed by `nuget-org-relay` (see [nuget.org publishing](#nugetorg-publishing-one-workflow-file)). `ci.yml` runs one main commit at a time with one pending run that newer pushes replace (#750), so intermediate
commits are not published to GitHub Packages; every green CI run is. Concurrency is per job: `pack` runs one at a time per group
(`prerelease-pack-github` for `workflow_run`, `prerelease-pack-nuget-org` for the others; a newer one replaces the pending one), and
`publish-nuget-org` has the group `prerelease-feed-nuget-org` shared by every trigger, so a green CI run never cancels a pending
nuget.org publication — only a newer publication replaces it, and its recheck keeps the day at one alpha. As long as no CI push run of
`main` is green, nothing is published to either feed (2026-12-02 17:18 UTC → at least 2026-12-03 09:00 UTC: NativeAOT check, #1264). Before #891 job `prerelease` of `packages.yml` published a
commit only when `packages.yml` and `ci.yml` had both picked it: on 2026-12-02 (07:45-18:00 UTC, 100 main pushes) 4 CI runs were
green and none was published. `workflow_run` and `schedule` take the workflow file of `main`, so a change to `prerelease.yml` takes
effect once merged.

**Why the schedule never fired (#1261, checked 2026-12-03 09:00 UTC).** Nothing is wrong with the file or the repository:
`prerelease.yml` on GitHub's `main` has the `schedule` (`17 3 * * *`, valid YAML, workflow state *active*); the repository (created
2026-11-13, pushed to every few minutes) is neither archived nor disabled, so GitHub's 60-day inactivity rule cannot apply. The
workflow was added on 2026-12-02 18:45 UTC (#1061), so 2026-12-03 03:17 UTC was its first scheduled slot, and GitHub had not
started it by 09:00 UTC. That is GitHub's delay of scheduled runs (best effort, dropped or delayed under load, worst at the full
and quarter hours): `studio-published-smoke.yml` (same cron) started 8-10 h late every day from 2026-11-19 to 11-30, 17.8 h late on
12-01, ran the 12-02 slot at 12-03 02:16 UTC (23 h late) and skipped one day; `c-api.yml` (`47 3 * * *`, since 2026-12-02 00:57 UTC)
has no scheduled run at all; `model-feed.yml` (weekly) ran ~10 h late. Before the workflow existed, no schedule could fire, and all
of its `workflow_run` runs were skipped because no CI push run of `main` was green after 2026-12-02 17:18 UTC (#1264). Hence the
event-driven daily alpha above; the schedule stays only as a fallback. Do not rely on `schedule` for anything time-critical here.

**`Sharplight.Native`** (the C API, #1074) follows the same scheme from `c-api.yml`, whose builds need native runners for seven
runtimes: GitHub Packages gets every green `main` push run's `c-api-nuget` (job `prerelease`, nbgv's version); nuget.org gets the
daily alpha from job `nightly-pack` (pushed by `prerelease.yml`'s `nuget-org-relay`, #1386), event-driven since #1265 (the `47 3 * * *` schedule had no run at all,
see above):

| Trigger | `Sharplight.Native` nuget.org alpha |
|---|---|
| `push` to `main` (this run green: `build`, `android`, `nuget`, `floor`) | `nightly-pack` runs `tools/prerelease-target.sh` as `EVENT_NAME=workflow_run` with `NUGET_INDEX` = `Sharplight.Native`'s flat-container index (the registration index is derived from it): due by the 20 h rule above. Then it repacks this run's seven `c-api-<rid>` archives. A failed lookup only warns; the next green run tries again |
| `schedule` (fallback, 03:47 UTC) | the same rule, for the newest green `c-api.yml` push run of `main` (`gh run list`; its archives, no build) |
| `workflow_dispatch`, *nuget-org-prerelease* `publish` | the newest green push run, whenever this height's version is new (`main` only) |
| `workflow_dispatch`, `dry-run` | packs the nuget.org version as an artifact, publishes nothing (the job summary prints version and note) |
| `workflow_dispatch`, `off` (default) | none: builds everything like a push (no `nightly-*` jobs, since the event is not `push`) |

`nightly-pack` checks out the run's commit (nbgv height), repacks the archives with `packaging/c-api/pack-nuget.sh dist nupkg <version>`
(same file checks as the `nuget` job; artifact `c-api-nuget-<version>`) and writes the decision into the job summary. When the alpha
is due it also stages the packages as artifact `nuget-org-push` (`tools/nuget-org-push.sh stage daily|version`; fails above 250 MB
instead of skipping the only package); the push is `prerelease.yml`'s job `nuget-org-relay` once the `c-api.yml` run has completed
successfully (see [nuget.org publishing](#nugetorg-publishing-one-workflow-file)). Its alpha hand-overs share the concurrency group
`prerelease-nuget-org-relay-alpha` (one publication at a time, a pending one replaced only by a newer hand-over), and right before the
push it checks again: `tools/prerelease-target.sh recheck` plus a `nuget-org-pushed-sharplight.native` marker artifact of another run
in the last 20 h (`tools/nuget-org-recent.sh`; not for manual publications). The schedule / manual `c-api.yml` runs have the
workflow-level group `c-api-refs/heads/main-nuget-org`, so they never replace a pending `main` push run. The height is the c-api run's commit's: `c-api.yml` skips documentation-only pushes,
so `Sharplight.Native`'s alpha may have a lower height than the same day's `Sharplight` alpha (the C API package depends on no managed
package). Dry-run the decision locally with
`EVENT_NAME=workflow_run NUGET_INDEX=https://api.nuget.org/v3-flatcontainer/sharplight.native/index.json MAJOR_MINOR=0.6 HEIGHT=323 PRERELEASE=-alpha NBGV_VERSION=x tools/prerelease-target.sh`
(`nuget_org=true|false`, `nuget_version=0.6.0-alpha.323`, `note=<why>`; `file://` fixtures as above) and the pack with
`CAPI_REQUIRE_ALL_RUNTIMES=false packaging/c-api/pack-nuget.sh <archives> out 0.6.0-alpha.323`.

### nuget.org publishing: one workflow file

nuget.org's trusted publishing policy names one workflow file, and the account has one policy, `sharplight`: repository owner
`infernitytech`, repository `sharplight`, workflow file **`prerelease.yml`**, environment `nuget`, owner = the account in the repository
variable `NUGET_USER`. A `NuGet/login` from any other workflow file fails with "Workflow mismatch for policy 'sharplight': expected
'prerelease.yml', actual '<file>'" (#1386: `c-api.yml`'s daily alpha failed on every `main` run, and `prerelease.yml` itself had failed
while the policy named `packages.yml`). So since #1386 `prerelease.yml` is the only workflow that logs in to nuget.org, for every
package: **do not change the policy's workflow file, and do not add a `NuGet/login` to another workflow.**

| Package | Built and staged by | Pushed by |
|---|---|---|
| `Sharplight.*` daily alpha | `prerelease.yml` `pack` | `prerelease.yml` `publish-nuget-org` |
| `Sharplight.Native` (+ `KernelCompiler.Android`) daily / manual alpha | `c-api.yml` `nightly-pack` | `prerelease.yml` `nuget-org-relay` |
| `Sharplight.Native` release (`release/*` push) | `c-api.yml` `publish` | `prerelease.yml` `nuget-org-relay` |
| `Sharplight.*` release (`release/*` push, or *Run workflow* with *publish* on `release/*`) | `packages.yml` `publish` | `prerelease.yml` `nuget-org-relay` |

The staging jobs run `tools/nuget-org-push.sh stage <rule> <package> <version> <warn|error> <nupkg>...` and upload the folder as
artifact `nuget-org-push`: the packages (with their `.snupkg`; above 250 MB left out with a warning for the libraries, an error for
`Sharplight.Native`) and a manifest `push.env` (`rule` = `daily` / `version` / `release`, `package`, `version`). `prerelease.yml` runs on
`workflow_run` of "C API" and "Packages" (and "CI") for `main` and `release/**`; `nuget-org-relay-find` looks for the artifact in a
successful, non-pull-request run of this repository, and only then `nuget-org-relay` (environment `nuget`) downloads it,
checks it (`tools/nuget-org-push.sh check`: alphas only from `main`, releases only from `release/*`, every file a `Sharplight.*` package
of the manifest's version), rechecks an alpha, logs in and pushes (`--skip-duplicate`). A release has a concurrency group of its own
(never replaced). The source run must be green as a whole: a failed job anywhere in it (e.g. the GitHub release upload of `c-api.yml`'s
`publish`, or a `floor` test) means nothing is pushed — re-run the failed jobs and the completed run triggers the relay again.
`workflow_run` takes `prerelease.yml` and `tools/` from `main`, so a change to the relay takes effect once merged; the environment `nuget`
is entered with ref `main` (its deployment branches must list `main`). No API key is stored anywhere.

**The complete set** (#1395): `tools/nuget-org-packages.sh list` names what every version publishes on nuget.org — each packable
library under `src/` except `Sharplight.Native` (packed by `c-api.yml`) and `Sharplight.Cuda.Blas` (above 250 MB, [cuda.md](cuda.md)),
plus `Sharplight.Native` and `Sharplight.Native.KernelCompiler.Android`. A new project under `src/` joins the set by itself. The
release staging (`packages.yml` `publish`: `libraries`; `c-api.yml` `publish`: `native`) and the daily library alpha
(`prerelease.yml` `publish-nuget-org`, before the login) run `tools/nuget-org-packages.sh check-staged <dir> <version> <set>` and
fail when a package of the set is missing, so no version goes out incomplete. The set comes from `src/*/*.csproj`, so these jobs'
sparse checkouts take `/src/*/*.csproj` next to `/tools/` (#2250: with `tools/` alone every alpha failed at "Complete set"); without
any project file the script stops with "no libraries found". (The daily `Sharplight.Native` alpha is not checked:
runs before #1114 have no Android kernel compiler.) After a publication, `tools/nuget-org-packages.sh verify <version>` asks
nuget.org for every package; the first alpha through `prerelease.yml`, `0.6.0-alpha.639` (2026-12-04), published all 38 libraries,
including the first versions of `Sharplight.ImageCodecs` and `Sharplight.ModelFeed.Publishing` (trusted publishing also creates new
package ids). `Sharplight.Architectures.VideoEnhancement` (0.3.x) is no longer packed (#1338: merged into `Sharplight.Core`).

### GitHub Packages

Feed URL: `https://nuget.pkg.github.com/infernitytech/index.json`. GitHub Packages requires authentication for every restore, also
for packages of a public repository.

**Consuming it from another project.** Add the feed next to nuget.org and map the `Sharplight*` packages to it, so nothing else is
ever resolved from it:

```xml
<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <packageSources>
    <clear />
    <add key="nuget.org" value="https://api.nuget.org/v3/index.json" />
    <add key="sharplight-prerelease" value="https://nuget.pkg.github.com/infernitytech/index.json" />
  </packageSources>
  <packageSourceMapping>
    <packageSource key="sharplight-prerelease">
      <package pattern="Sharplight" />
      <package pattern="Sharplight.*" />
    </packageSource>
    <packageSource key="nuget.org">
      <package pattern="*" />
    </packageSource>
  </packageSourceMapping>
</configuration>
```

Pin exact versions (`0.2.3-alpha.g1a2b3c4`) rather than floating ranges; the list of published versions is on the package pages of
the organization (Packages tab) or `dotnet package search Sharplight --source sharplight-prerelease --prerelease`.

- **GitHub Actions** (a repository of the same organization): give the consuming repository read access once, in each package's
  settings under *Manage Actions access* (or set the packages' default access in the organization settings), add
  `permissions: packages: read` to the workflow and pass the workflow token before restoring:
  ```sh
  dotnet nuget update source sharplight-prerelease --username "$GITHUB_ACTOR" --password "$GITHUB_TOKEN" --store-password-in-clear-text
  ```
- **Local development**: create a personal access token (classic) with only the `read:packages` scope (fine-grained tokens are not
  supported by the NuGet registry), then store it in the user-level NuGet configuration, never in the repository:
  ```sh
  dotnet nuget update source sharplight-prerelease --username <github-user> --password <token> --configfile ~/.nuget/NuGet/NuGet.Config
  ```
  (use `dotnet nuget add source <feed url> --name sharplight-prerelease ...` if the source is not defined in that file yet).
  Alternatively the consuming repository's `nuget.config` can read the credentials from environment variables, which works the
  same locally and in CI:
  ```xml
  <packageSourceCredentials>
    <sharplight-prerelease>
      <add key="Username" value="%SHARPLIGHT_FEED_USER%" />
      <add key="ClearTextPassword" value="%SHARPLIGHT_FEED_TOKEN%" />
    </sharplight-prerelease>
  </packageSourceCredentials>
  ```

### npm

The Node.js bindings (`bindings/node`, docs/node.md "Packages", #2119) go to npmjs.com as six packages: `sharplight` and the platform packages
`@sharplight/native-linux-x64`, `-linux-arm64`, `-darwin-arm64`, `-win32-x64`, `-win32-arm64` (the C API package's `lib/` per runtime).
`c-api.yml`'s build job builds each runtime's platform package next to its archive (`sharplight-native-<os>-<cpu>-<version>.tgz` in
`c-api-<rid>`); job `npm` runs `bindings/node/tools/publish.sh --dry-run` on every run, and job `npm-publish` (environment `npm`,
`release/**` pushes only, never forks) publishes: the platform packages first, then `sharplight` with them as optional dependencies of
exactly that version. A version npm has already is skipped. Release versions get the dist-tag `latest`, prerelease versions (with `-`) `next`;
`main` publishes nothing to npm (no nightly alphas). In Actions the packages carry provenance.

Authentication: the repository secret `NPM_TOKEN` when it is set (a granular access token of the npm account that owns the npm
organization `sharplight`, allowed to publish `sharplight` and `@sharplight/*`; needed for the first publication, which creates the
packages), else npm's trusted publishing over OIDC (npm 11.5.1 or later; on npmjs.com each of the six packages gets a trusted publisher:
repository `infernitytech/sharplight`, workflow `c-api.yml`, environment `npm`). Once all six have one, the secret can be deleted.

### crates.io

The Rust bindings (`bindings/rust`, docs/rust.md "CI and releases", #2106) go to crates.io as `sharplight-sys` (raw bindings) and
`sharplight` (safe API, depends on exactly the same version of `sharplight-sys`). Neither contains the native library: it is loaded at run
time from a C API package. `c-api.yml`'s job `rust` runs `bindings/rust/tools/publish.sh --dry-run` on every run (`cargo package`), and
job `crates-publish` (`release/**` pushes only, never forks, after every runtime's crate tests) publishes `sharplight-sys`, then
`sharplight`, at the release's `NuGetPackageVersion`. A version crates.io has already is skipped; `main` publishes nothing to crates.io.

Authentication: the repository secret `CARGO_REGISTRY_TOKEN`, a crates.io API token (scopes publish-new and publish-update, limited to
`sharplight*`) of the account that is to own the crates. Without the secret `crates-publish` succeeds with a notice and publishes nothing.

## Published-build smoke test

Rule: test the builds users get, not the builds CI made. `studio-published-smoke.yml` runs after every successful `Studio` workflow
on `main` (so the packages are on R2), nightly, and on demand (*Run workflow*, with a channel choice). On `ubuntu-24.04`,
`windows-latest` and `macos-15` it runs `packaging/smoke/studio-published-smoke.sh <rid> <out>`:

1. reads the Velopack feed `releases.<rid>-unstable.json` at `download.sharplight.dev/studio` and takes the newest full release,
   as the in-app updater does;
2. after a `Studio` run, checks that the version is built from the commit that just published (`...-alpha.g<commit>`), or from a
   newer commit on top of it; a different version fails the job;
3. downloads the installer of the OS (Linux: the AppImage; Windows: the portable zip, and the `Setup.exe` is checked to exist;
   macOS: the portable zip with the `.app`, and the `.pkg` is checked to exist);
4. starts it headless: Linux under Xvfb with `libegl1` and the Mesa software Vulkan driver (lavapipe) installed, Windows and macOS
   plainly (the macOS bundle gets an ad-hoc signature when it has none, as Apple Silicon requires). Storage is portable in a
   temporary folder (the `sharplight.portable` marker next to the AppImage or `Update.exe`; on macOS `SHARPLIGHT_HOME` in the
   temporary folder, so the bundle stays untouched); `--print-storage` must say *Portable* where the marker is used;
5. runs `sharplight-studio --smoke --smoke-report report.json` (see [studio.md](studio.md#smoke-mode)) and checks that the
   report passed and states the version of the feed.
6. runs `sharplight-studio --pdf-check` (PDFium loads from next to the executable and renders a page, #720); builds without the
   switch (published before it) get a notice instead.

The job uploads the artifact `studio-smoke-<rid>`: `report.json`, `storage.txt`, `run.txt` and `logs/` (the Studio log folder). The
repository does not use issues for CI, so a failure only fails the run (and the step summary lists the steps). Run the script
locally (`packaging/smoke/studio-published-smoke.sh linux-x64 out`, needs `xvfb-run` and `jq`) to reproduce a Linux failure.
`workflow_run` and `schedule` triggers run the workflow file of the default branch (`main`); manual runs work from any branch.

## Studio update channels and Cloudflare R2

Ten channels: `<rid>-stable` and `<rid>-unstable` for `win-x64`, `win-arm64`, `linux-x64`, `linux-arm64`, `osx-arm64`. The package
job fetches the channel's previous release (`vpk download s3`) so Velopack can build delta packages, packs, then uploads
(`vpk upload s3`; unstable keeps the last 10 releases). All channels share one folder (`<prefix>/` in the bucket), each with its
own `releases.<channel>.json` feed. The apps read `STUDIO_UPDATE_URL`, which points at that folder.

Before the upload, every package job runs `packaging/smoke/studio-pdfium-check.sh <rid> <publish dir> artifacts/studio <version>` (#720):
PDFium (`pdfium.dll` / `libpdfium.so` / `libpdfium.dylib`, from the bblanchon.PDFium package of the OS) must sit next to the
executable in the publish output, the full `.nupkg` (what `Setup.exe`, the `.pkg` and updates install; on Linux it holds the
AppImage), the AppImage (`usr/bin`, run through `APPIMAGE_EXTRACT_AND_RUN=1`), the tar.gz, the Windows portable zip (`current/`) and
the macOS `.app` (`Contents/MacOS`; `codesign --verify --deep --strict` of the bundle is printed, a warning when it fails) and `.pkg`, and
`sharplight-studio --pdf-check` must render a page from the publish output and from the AppImage / portable zip / `.app`. Locally it
needs `vpk` (with `DOTNET_ROLL_FORWARD=Major` on a .NET 11-only machine) and, for the AppImage, `mksquashfs`.

One-time setup on GitHub:

| Where | Name | Value |
|---|---|---|
| repository variable | `STUDIO_UPDATE_URL` | public URL of the folder, `https://download.sharplight.dev/studio` |
| repository variable | `STUDIO_UPDATE_PREFIX` | key prefix in the bucket, `studio` (default when unset) |
| repository variable | `NUGET_USER` | nuget.org user for trusted publishing (already used) |
| environment `studio-release` (restrict it to `main` and `release/*`) | secret `R2_ACCOUNT_ID` | Cloudflare account id (endpoint `https://<id>.r2.cloudflarestorage.com`, region `auto`) |
| same environment | secrets `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | R2 API token with Object Read and Write on the bucket |
| same environment | secret `R2_BUCKET` | bucket name |
| environment `nuget` | (already exists) | trusted publishing of `prerelease.yml`, the only workflow that pushes to nuget.org (nuget.org policy `sharplight` names `prerelease.yml`, see [nuget.org publishing](#nugetorg-publishing-one-workflow-file)) |

Only the uploading pushes (main, release/*) enter the `studio-release` environment; pull requests and other branches build
without any secret.
The environment's *Deployment branches and tags* must list `main` and `release/*` (custom branch policies). Without the
`main` rule every `package (*)` and `catalog` job of a main push fails with "Branch "main" is not allowed to deploy to
studio-release" (#334: the policies were `develop` and `release/*`). Check with the anonymous
`GET /repos/infernitytech/sharplight/environments/studio-release/deployment-branch-policies`; add a rule with
`gh api -X POST repos/infernitytech/sharplight/environments/studio-release/deployment-branch-policies -f name=main -f type=branch`.

**R2 and cache settings.** Serve the bucket on the custom domain (public access through the domain, not the `r2.dev` URL). Cache
rules on that domain:

- `releases.*.json`, `RELEASES-*` and `assets.*.json` (the feeds, rewritten on every upload): no cache or a very short one
  (for example Edge TTL 1 minute, Browser TTL "respect origin" with `Cache-Control: no-cache`), otherwise clients see updates late.
- `*.nupkg`, installers and archives (file names contain the version and are never rewritten): immutable, long edge and browser
  TTL (`Cache-Control: public, max-age=31536000, immutable`).

## Code signing (not set up yet)

Unsigned packages work but trigger SmartScreen (Windows) and Gatekeeper (macOS) warnings. The hooks exist and stay unused until the
secrets exist:

- Windows Authenticode: secret `WINDOWS_SIGN_TEMPLATE`, a `vpk --signTemplate` command (Azure Trusted Signing or signtool).
- macOS Developer ID and notarization: secrets `MACOS_SIGN_APP_IDENTITY`, `MACOS_SIGN_INSTALL_IDENTITY`, `MACOS_NOTARY_PROFILE` (while
  `MACOS_SIGN_APP_IDENTITY` is unset the `.app` is sealed ad hoc, #838); add a
  workflow step that imports the certificate into a temporary keychain and stores the notarytool profile first. Confirm the flag
  names with `vpk [osx] pack -H` on the runner; they are passed by `packaging/pack-studio.sh`.

## Building a package locally

```sh
dotnet tool install vpk --tool-path ~/tools --version 1.2.161       # needs the .NET 10 runtime, or DOTNET_ROLL_FORWARD=Major
VPK=~/tools/vpk packaging/pack-studio.sh linux-x64 linux-x64-unstable 0.1.99-alpha.gdeadbee out
```

The Linux AppImage needs `squashfs-tools` (`mksquashfs`) on the machine that packs. Set `STUDIO_UPDATE_URL` to bake an update feed
into the build.
