---
title: Python Bindings Setup
description: Build the PyO3 extension, install it into a virtual environment, and prove it imports.
status: authored
last_authored: '2026-12-06'
audience:
  - quant-dev
  - platform-engineering
sidebar:
  order: 3
---

The Python package is a pure-Python layer (`python/openquant/`) over a compiled
PyO3 extension (`crates/pyopenquant/`, built as `openquant._core`). This guide
builds both from one checkout. The distribution name is `pyopenquant`; the import
name is `openquant`. Do not `pip install openquant`: that name belongs to an
unrelated project, so the command can succeed and install the wrong package.
For packaged releases, check [release status](/project/governance/#versioning-and-releases).

Before you start: [Prerequisites](/setup/prerequisites/). You need a Rust
toolchain, a linker, and `uv`.

The commands use macOS/Linux paths, including in WSL2, the documented Windows
setup. If you already have a native Windows toolchain configured, use
`./.venv/Scripts/python.exe` for `.venv/bin/python` and
`./.venv-wheel-check/Scripts/python.exe` for `.venv-wheel-check/bin/python`.
Join shell commands wrapped with `\` onto one line, removing the continuation
backslash. The dependency-floor rehearsal explicitly requires Linux; that
section is not a Windows recipe.

## Setup

Run from the repository root. Python 3.13 matches `just py-setup`; CI tests
the bindings in a configured Python 3.11/3.13 matrix; that configuration alone is not
evidence of a successful run on your platform.

```bash
uv venv --python 3.13 .venv
uv sync --locked --group dev --no-install-project
uv run --no-sync --python .venv/bin/python maturin develop --release --manifest-path crates/pyopenquant/Cargo.toml
uv run --no-sync --python .venv/bin/python python -c "import openquant; print('openquant bindings import ok')"
uv run --no-sync --python .venv/bin/python pytest python/tests -q
```

The first build compiles the Rust extension and its dependencies, including
`polars` and `nalgebra`; build time depends on the machine and cache. The locked sync
installs runtime and development dependencies without building the project. The explicit
maturin command then builds and installs the extension; `--no-sync` prevents later `uv run`
commands from automatically synchronizing and rebuilding the project first. The import check prints `openquant bindings import ok` and
pytest should report no failures. The test count and runtime change with the
checkout and machine, so they are not a fixed acceptance value.

Re-run `maturin develop` after any Rust change before testing Python, then restart
any interpreter or notebook kernel that already imported OpenQuant. Rebuilding
the file does not replace the native library already loaded into a running process.
Otherwise, you can test an older extension against newer Python source.

### Record what the interpreter loaded

Run this in a **fresh process**, with the same Python used for tests, from the
repository root. Do not rebuild the extension concurrently. It reads the commit,
working-tree status and imported file locations without rebuilding or synchronizing
the environment:

```python
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import openquant
import openquant._core

root = Path.cwd()
assert (root / "crates/pyopenquant/Cargo.toml").is_file(), "run from the repository root"
native = Path(openquant._core.__file__).resolve()
receipt = {
    "checkout_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip(),
    "working_tree": subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=root, text=True
    ).splitlines(),
    "python": sys.executable,
    "package_path": str(Path(openquant.__file__).resolve()),
    "native_path": str(native),
    "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
}
print(json.dumps(receipt, indent=2))
```

The hash identifies the on-disk extension at the recorded path when read; it does
**not** prove which source or build settings produced it. In a long-running process,
a file replaced after import may differ from the native code already mapped in memory. Retain the build command, source revision and
relevant local diff with it. A binary copied from another checkout needs its own
build provenance; matching a version string or filename is not enough. If either
import points elsewhere, resolve that mismatch before using a passing test as
evidence for the selected source.

For notebook results, also run the
[inside-kernel probe](/workflows/notebook-research-workflow/#inspect-the-interpreter-inside-the-kernel).
A shell receipt cannot establish what the notebook's named kernel loaded.

### Existing `just` shortcuts

The repository also has shortcuts in `justfile`, if you have
[`just`](https://github.com/casey/just):

```bash
just py-setup          # uv venv --python 3.13 .venv && uv sync --group dev
just py-develop        # maturin develop (debug build)
just py-develop-release  # maturin develop --release
just py-import-smoke   # import openquant; print('openquant bindings OK')
just py-test           # pytest python/tests -q
```

These recipes are not exact equivalents of the explicit sequence above: `py-setup`
currently uses an unlocked `uv sync` that installs the project, and the `py-*` commands
above use `uv run` without `--no-sync`. They can therefore trigger environment synchronization
and an additional project build. Use the explicit commands when you need to isolate the
native build or preserve the environment just prepared from the lockfile.

:::note[When environment setup fails]
A plain `uv sync` (including `just py-setup`) builds the project through maturin's
PEP 517 hook; `--no-install-project` skips that project build. If a project build fails
before showing a useful compiler error, follow the explicit diagnostic build in
[Troubleshooting](/setup/troubleshooting/#uv-sync-fails-with-an-opaque-pep517-build-wheel-error).
Use the pinned toolchain rather than changing dependency versions to suppress
an error.
:::

### Debug or release

`maturin develop` without `--release` compiles a **debug** extension: unoptimised,
with Rust debug checks that can expose different failure behavior on invalid inputs. That is fine for tests and most of the API. Numerically
heavy calls are a different matter — a full-series
[SADF](/modules/structural-breaks/) run can take minutes per model in a debug build.
Before timing anything or running a long research job, rebuild with
`maturin develop --release` (or `just py-develop-release`). For distributable wheels, pass `--release` to `maturin build` explicitly.

## Building a wheel

`maturin develop` installs into the selected environment for development. After the
setup above has installed maturin and the dependencies, produce a distributable wheel:

```bash
uv run --no-sync --python .venv/bin/python \
  maturin build --release --manifest-path crates/pyopenquant/Cargo.toml --out dist
```

The wheel lands in `dist/`. It is a stable-ABI (`abi3`) wheel: `pyproject.toml`
sets `[tool.maturin] features = ["pyo3/abi3-py311"]`, so one wheel installs on
compatible CPython 3.11+ builds on the platform it was built for. The wheel tag
is an ABI compatibility declaration, not evidence that every later interpreter
has passed this project's tests; see the [configured test matrix](/setup/prerequisites/#version-floors-and-why). Build
from the repository root so maturin reads that setting from `pyproject.toml`.

### Verify the packaged installation separately

A successful build does not prove an import came from the wheel: the checkout or an editable
installation can mask it. Create a separate test environment, replace the quoted filename
with the compatible wheel just built, and inspect imports in isolated Python mode:

```bash
uv venv --python 3.13 .venv-wheel-check
uv pip install --python .venv-wheel-check/bin/python "dist/REPLACE_WITH_WHEEL_FILENAME.whl"
.venv-wheel-check/bin/python -I -c "import sys, openquant, openquant._core; print(sys.executable); print(openquant.__file__); print(openquant._core.__file__)"
```

Use a new environment path if `.venv-wheel-check` already exists. `-I` excludes the current
working directory and `PYTHONPATH` from imports; this environment has no editable checkout
installation. Both package paths should point into its `site-packages`, not `python/openquant`
in the source tree. Check from outside the checkout as well when investigating path problems.
The install command also installs runtime dependencies; the wheel does not bundle NumPy,
Polars or PyArrow. This is an import check, not the full test suite or cross-platform validation.

### Test a CI wheel without compiling locally

For a packaging review, an available wheel from the [release workflow](https://github.com/Open-Quant/openquant/blob/main/.github/workflows/release.yml)
can replace the locally built wheel **in the separate test environment above**.
First record the run and attempt, checked-out commit, platform/ABI, build job result,
artifact name and SHA-256 of the downloaded wheel. Do not infer any of these from
the package version or from the overall workflow result. If the artifact has expired,
record that the check could not run; do not substitute a wheel from an unrelated commit.

For a wheel from the exact checkout, use the repository's release smoke script from
outside the checkout, with the wheel installed and no editable package or
`PYTHONPATH` pointing back at the source:

```bash
/path/to/venv-wheel-check/bin/python -I /path/to/openquant/scripts/release/smoke_wheel.py \
  --dist-name pyopenquant --version 0.1.0 --abi3
```

Use the candidate's own distribution metadata rather than hard-coding this
version for future releases. Use `Scripts/python.exe` on Windows. Passing this
test establishes the exercised **packaged** paths on that host. It does not test
uncommitted Python changes, establish cross-platform support or prove the
artifact was published to PyPI. A wheel from an earlier commit is not a drop-in
replacement for qualifying the current source checkout.

### Check the dependency floors on the same wheel

Default dependency resolution can pass with newer packages while the documented
minimum versions fail. For a release rehearsal, repeat the packaged smoke test in
a second fresh **Linux x86-64, CPython 3.11** environment with the **same**
compatible wheel. These versions are the lower bounds in
[`pyproject.toml`](https://github.com/Open-Quant/openquant/blob/main/pyproject.toml)
for this example; for a different candidate, check its own source and wheel
metadata first.

From outside the checkout, replace the two absolute paths and the expected
version below with the candidate's values:

```bash
wheel="/absolute/path/to/compatible-candidate.whl"
checkout="/absolute/path/to/the-candidate-source"
expected_version="0.1.0"
sha256sum "$wheel"
uv venv --python 3.11 .venv-wheel-floor
uv pip install --python .venv-wheel-floor/bin/python "$wheel" \
  "numpy==1.26.0" "polars==1.28.1" "pyarrow==15.0.0"
uv pip check --python .venv-wheel-floor/bin/python
.venv-wheel-floor/bin/python -VV
uv pip show --python .venv-wheel-floor/bin/python numpy polars pyarrow
.venv-wheel-floor/bin/python -I "$checkout/scripts/release/smoke_wheel.py" \
  --dist-name pyopenquant --version "$expected_version" --abi3
```

Use a new path if that environment already exists. Confirm the printed Python
and dependency versions match the test matrix before scoring the result. Then
save the following as `wheel_floor_bars.py` outside the checkout and run it with
`.venv-wheel-floor/bin/python -I wheel_floor_bars.py`. This adds a specific
call to the public Python bars wrapper, from Polars input through the native
bar builder and back to Polars output. The wrapper passes lists to the native
builder, so this does not separately test direct DataFrame interchange.

```python
import polars as pl
from openquant.bars import build_tick_bars

ticks = pl.DataFrame({
    "ts": ["2025-01-02T14:30:01", "2025-01-02T14:30:02"],
    "symbol": ["SYNTH", "SYNTH"],
    "open": [10.0, 11.0],
    "high": [10.0, 11.0],
    "low": [10.0, 11.0],
    "close": [10.0, 11.0],
    "volume": [2.0, 3.0],
})
bars = build_tick_bars(ticks, ticks_per_bar=2)
observed = bars.select("symbol", "n_obs", "open", "close", "volume", "dollar_value").rows()
expected = [("SYNTH", 2, 10.0, 11.0, 5.0, 53.0)]
if observed != expected:
    raise RuntimeError(f"tick bars: expected {expected}, got {observed}")
print("packaged tick-bar smoke passed")
```

The two timestamps are intentionally distinct. This checks a documented OHLCV
adapter, not [same-timestamp raw trades](/workflows/point-in-time-data/#replay-a-pinned-raw-trade-archive).
Keep the wheel hash, resolved versions and both smoke results together. A
failure at install or runtime is evidence for that exact combination, separate
from the default-dependency result. A pass covers only the exercised path on
that interpreter and platform, not every supported dependency or platform.

## Smoke test the real surface

Once the import check passes, this exercises the layer you actually came for. It
runs entirely on generated data, so it needs no market data feed:

```python
from openquant.research import make_synthetic_futures_dataset, run_flywheel_iteration

dataset = make_synthetic_futures_dataset(n_bars=192, seed=7)
result = run_flywheel_iteration(dataset)

print(result["summary"])
print(result["promotion"])
```

`result["summary"]` is a `polars.DataFrame`, `result["promotion"]` a
`dict` of boolean gates. For what the numbers mean, see
[Python Core Workflow](/workflows/python-core-workflow/).

## What you installed

`import openquant` re-exports two different kinds of thing
(`python/openquant/__init__.py`):

| Attribute | Kind | Comes from |
|---|---|---|
| `risk`, `filters`, `sampling`, `labeling`, `bet_sizing`, `portfolio`, `fracdiff`, `fast_ewma`, `volatility`, `codependence`, `backtest_stats`, `sample_weights`, `microstructural`, `strategy_risk`, `ensemble`, `structural_breaks`, `synthetic_bt`, `ef3m`, `streaming_hpc`, `hrp`, `hcaa`, `onc`, `cla`, `sb_bagging`, `dynamic_allocation` | compiled | `openquant._core`, i.e. the Rust crate |
| `bars`, `data`, `pipeline`, `backtesting_engine`, `cross_validation`, `feature_importance`, `hyperparameter_tuning`, `evaluation`, `feature_diagnostics`, `research`, `adapters`, `viz` | Python | `python/openquant/*.py` |

The extension registers 32 submodules: the 25 in the first row, re-exported
unchanged, plus `bars`, `data`, `pipeline`, `backtesting_engine`,
`cross_validation`, `feature_importance` and `hyperparameter_tuning`, which the
Python modules of the same name wrap (the compiled ones stay reachable as `openquant._core.<name>`).
Both rows require an installed extension: package initialization imports `_core`,
and the Python wrappers call it. Editing Python source does not itself require
recompilation, but a running interpreter may retain previously imported modules.
Restart it to test those edits. Editing Rust source requires rebuilding the
extension and restarting any process that loaded the old binary.

Runtime dependencies are `numpy>=1.26,<3`, `polars>=1.28.1,<2` and `pyarrow>=15,<26`
(`pyproject.toml`); `uv` installs them for you.

## Next

- [Quickstart](/quickstart/) — interpret the first synthetic result
- [Research journey](/workflows/research-journey/) — trace fold-local fitting and saved predictions
- [Python Core Workflow](/workflows/python-core-workflow/) — the convenience pipeline and its limits
- [Troubleshooting](/setup/troubleshooting/) — when the compile step fails
