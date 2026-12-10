# Testing & CI/CD Guidelines

Read this when editing `tests/**` or `.github/workflows/**` files.

## 1. Round-Trip Tests

The round-trip tests in `tests/test_roundtrip.py` are **not optional** — they
are how this project guarantees that the committed `cli/*.py` and the committed
`cabs/*.yml` agree. They check both directions, against the committed files:

```
cli/<cmd>.py  ──(generate-cabs)──►      == cabs/<cmd>.yml   (as a parsed document)
cabs/<cmd>.yml ──(generate-function)──► == cli/<cmd>.py     (byte for byte)
```

- A **forward** failure means the committed cab is stale: regenerate it (the
  pre-commit hook does this on commit).
- A **reverse** failure means `cli/<cmd>.py` is not in the shape hip-cargo emits.
  Do not hand-fix it: edit the cab and regenerate the module, or report a
  hip-cargo bug if the regeneration itself is wrong. **Fix the source, not the
  test.**

Commands are discovered, not listed: a new module under `cli/` is covered with
no change to the test file, and a `@stimela_cab` command without a committed cab
fails `test_every_decorated_command_has_a_committed_cab`. Modules whose name
starts with `_` are skipped. It reads `CONTAINER_IMAGE` from
`_container_image.py` with `ast` rather than importing the package, so it needs
no `[full]` install.

The same file checks two contracts the round trip cannot see:

- `test_the_core_function_accepts_what_the_wrapper_passes`: the wrapper calls
  `<cmd>_core(**params)`, so every CLI parameter name must be a parameter of the
  core function, and every core parameter without a default must come from the
  CLI. It parses `core/` with `ast`, so heavy imports are not needed. A
  generated import whose module or function no longer exists fails the test;
  it skips only a hand-written wrapper, a core function from another package,
  or one that `core/<cmd>.py` re-exports, aliases or defines conditionally
  (e.g. in a `try`/`except ImportError`) rather than with a single `def`.
- `test_every_cab_command_is_registered_on_the_cli`: a cab command missing from
  `cli/__init__.py` round-trips fine but is invisible on the CLI. This one
  imports the CLI app, which the lightweight install provides.

`tests/test_roundtrip.py` and `tests/test_extras.py` set
`pytestmark = pytest.mark.unit`, so `pytest -m unit` keeps them. Mark new test files too: `--strict-markers` rejects unknown
markers, but an unmarked file is silently deselected by `-m`.

After upgrading hip-cargo, a reverse failure across every command usually means
the emitter changed in that release: regenerate `cli/*.py` from the cabs.

## 2. Test Infrastructure

- Use `tempfile.TemporaryDirectory()` for isolated temp files. No test artifacts
  should ever be written to the repo directory; tests must clean up after
  themselves.
- For remote-URI behaviour, prefer fsspec's built-in `memory://` protocol — it
  needs no credentials and is fast.
- Any test hitting a real S3/GCS/Azure endpoint must be opt-in (gated on an env
  var) and excluded from required CI checks.

## 3. Mandatory Dev Workflow

After every code change run:

```bash
uv run ruff format . && uv run ruff check . --fix
```

This is non-negotiable — the pre-commit hook and CI both enforce it, and
generated code is formatted with the same configuration, so divergence breaks
the round-trip.

**The pre-commit ruff is the locked ruff.** The ruff hooks in
`.pre-commit-config.yaml` are `local` hooks running `uv run --no-sync ruff`, so
they use the same ruff as CI and `generate-function`. Never switch them to
`astral-sh/ruff-pre-commit`: its pinned `rev` drifts from `uv.lock` every time
ruff moves, and the hook and CI then format differently.

**Dependabot runs version updates.** Unlike the hip-cargo 0.5.0 template
(security updates only), spimple keeps weekly `uv` and `github-actions` version
updates, and a monthly `docker` entry that bumps the image's uv stage. The
python base image is the floating `3.11-slim` tag, held at 3.11 by an ignore rule.

**A dev tool the 3.10 job doesn't run gets a 3.11 marker.** `uv.lock` resolves
the `dev` group for Python 3.10 too, so a dev tool whose newer release needs
3.11, or whose dependencies' fixes need 3.11, makes the 3.10 split unsolvable
and Dependabot's `uv` job fails. `Code Quality` syncs `dev` on 3.10 but runs
only ruff, so mark any other tool that hits this with
`; python_version >= '3.11'`, as `pre-commit` is (pre-commit 4.7.0 needs
3.11, and its virtualenv → filelock chain kept filelock below 4.3.0).
Dependabot never bumps an indirect dependency such as filelock. Upgrade it by
hand with `uv lock --upgrade-package <name>`, adding any parent that caps it
(virtualenv capped filelock). See `landmanbester/hip-cargo#157`.

**Keep the image's uv current.** The `Dockerfile` takes uv from a named stage
(`FROM ghcr.io/astral-sh/uv:<x.y.z> AS uv`); never turn it back into
`COPY --from=<image>`, which hides the version. Dependabot's `docker` entry
bumps it; the image's uv must not lag the uv that writes `uv.lock`, since the
build's `--locked` re-checks the lock with it. When a bump moves uv past the `uv_build` cap in `[build-system]`,
raise the cap to the next minor in the same change.

## 4. CI

- **CI matrix is bracketed:** the full test suite runs on the oldest and newest
  Python the full install supports (`Tests (3.11)`, `Tests (3.13)`, as
  `requires-python` stops at `<3.14`). Each job sets `UV_PYTHON` from the
  matrix; without it uv follows `.python-version` and every leg silently runs
  3.11. The jobs install `--no-default-groups --group test`, not `dev`. There is
  no arm64 job: python-casacore (via codex-africanus) has no aarch64
  wheels on PyPI.
- **Python 3.10 is lightweight-only:** every `[full]` requirement is marked
  `python_version >= '3.11'` (`tests/test_extras.py` checks), so on 3.10
  `[full]` installs nothing and the wrappers' pre-flight sends every command to
  the container. `Lightweight install (3.10)` installs the package without
  extras and runs `spimple --help`, which imports every `cli/` module. Its
  Python must equal the `requires-python` floor. Do not add a 3.10 leg to the
  full test matrix.
- Changing job names renames required checks, so update the branch ruleset in
  the same change.
- **CI runs on pull requests only** (into `main` or a long-lived `dev-*`
  integration branch), plus `workflow_dispatch`. A merge is not re-tested,
  since its PR already passed; a PR into any other branch (e.g. a stacked PR)
  runs only when the maintainer opts in with `gh workflow run ci.yml --ref
  <branch>`. Do not add a `push` trigger back. A PR is tested against its base
  as of the run, so the ruleset should require branches to be up to date
  (strict required checks). tbump's release commit and the `update-cabs` App's
  commit are pushed straight to `main`, so both must be bypass actors in any
  ruleset that requires checks or pull requests. The tbump release commit never goes through a PR,
  so `publish.yml` runs the test suite before uploading to PyPI. Its `test`
  job's Python (`UV_PYTHON` and `setup-python`) must equal the newest Python in
  the `ci.yml` matrix; change them together.
- **Container images are amd64-only** (same reason as the test matrix).
  `publish-container.yml` builds on `v*` tags, pushes to `main` and
  `workflow_dispatch`, never on PR pushes. Each architecture is pushed by
  digest and a `merge` job publishes one manifest under the real tags; a `meta`
  job computes tags, labels and annotations once. To add arm64 later, restore
  the commented matrix entry once the wheels exist.

## 5. Commits

- Use [Conventional Commits](https://www.conventionalcommits.org/):
  `<type>: <description>` (`feat`, `fix`, `refactor`, `perf`, `docs`, `test`,
  `ci`, `deps`, `chore`). Imperative mood, first line under 72 chars.
- The `update-cabs` bot tags its commit `[skip checks]` so its own push does
  not re-trigger it; **do not** add that tag to human commits.

---

## 6. spimple specifics

### Fixtures

`tests/conftest.py` builds synthetic FITS cubes under `tmp_path` — no downloads, no
`tests/data/`, nothing written into the repo tree. Available fixtures:

| Fixture | What it is |
|---|---|
| `image_cube` | 4-channel power-law cube, spectral index `-0.7`, frequency on **CTYPE4** |
| `image_cube_ctype3` | the same data with frequency on **CTYPE3** |
| `residual_cube` | noise-only residual on the same grid, carrying `WSCVWSUM` |
| `beam_params` | `(emaj, emin, pa)` in degrees, coarser than every channel's native beam |
| `true_alpha` | the injected spectral index |

Both frequency-axis conventions are fixtured because astropy maps numpy axes to FITS axes
in reverse, and the code is not uniform: `mosaic_info` reads `axis=3` and `NAXIS3`, while
`imconv` and `spifit` detect the axis. A test that picks the wrong fixture fails in
confusing ways.

### Assert what the code does, not what you assume it does

Several tests here were first written against plausible but wrong assumptions. Probe the
real output before writing an assertion:

* Convolving to a **coarser** beam **increases** the summed pixel value, because the data
  are Jy/beam and the sum scales with beam area. `test_convolution_scales_flux_by_the_beam_area_ratio`
  pins that ratio, which is the meaningful regression check.
* `spifit` writes **NaN** for pixels below the fitting threshold, not zero. Mask with
  `np.isfinite(...)`; a bare `!= 0` lets NaN through and the assertion measures nothing.
* FITS data comes back big-endian (`>f8`). Compare `dtype.kind` and `dtype.itemsize`, not
  the dtype object.

### Help text and the round trip

§1's reverse check compares `cli/*.py` byte for byte with what `generate-function` emits,
so `help=` strings must match hip-cargo's canonical formatting. See `python-standards.md`
§6 for the constraints that imposes.

### Known-skipped tests

Two end-to-end tests are `@pytest.mark.skip` with reasons in the skip message, both for
pre-existing breakage rather than anything the port introduced: the FITS primary-beam path
(`test_binterp.py`) and full `mosaic` (`test_mosaic.py`). Read
`docs/wiki/design-decisions.md` before attempting either — the diagnosis is already
written down.

### The generate-cabs pre-commit hook

The hook shells out via `uv run --no-sync`, because it executes with the ambient PATH and
there is no venv on it during `git commit`; `--no-sync` uses the locked hip-cargo as
installed. The release step in `tbump.toml` does the same. If cabs drift, the hook rewrites them and pre-commit
"fails" the commit — re-run `git add -u && git commit`.

### update-cabs needs a GitHub App

`.github/workflows/update-cabs.yml` authenticates with `secrets.APP_CLIENT_ID` /
`secrets.APP_PRIVATE_KEY`. Until that App is installed on this repo the workflow fails on
every merge to `main`. See `docs/wiki/design-decisions.md` for the setup steps.
