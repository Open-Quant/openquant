---
title: Troubleshooting
description: Symptom, cause and fix for the failures you actually hit building OpenQuant.
status: authored
last_authored: '2026-12-26'
audience:
  - quant-dev
  - platform-engineering
sidebar:
  order: 4
---

Each entry is a symptom you can match against your terminal, the cause, and
the fix. Entries marked **reproduced** were triggered and fixed on a real
machine while writing this page; entries marked **not reproduced** are
derived from reading the source or the CI configuration and have not been
observed in the original troubleshooting session. **Source-checked** entries identify
implementation behavior without claiming the failure was reproduced on your machine.

## Find the first failing stage

Read the first substantive error, not only the final nonzero exit. Start with the
row matching the command you ran; a later stage cannot diagnose an earlier one.

| Where it fails | Start here | Preserve while diagnosing |
| --- | --- | --- |
| Resolving or installing dependencies | [`uv sync` build errors](#uv-sync-fails-with-an-opaque-pep517-build-wheel-error) | Full log and lockfile; separate dependency setup from the native build |
| Finding the build tool | [`maturin` not found](#maturin-command-not-found) | Selected interpreter and development dependencies |
| Compiling for the wrong CPU | [Architecture mismatch](#rust-toolchain-and-python-interpreter-disagree-on-architecture) | Rust target and Python architecture, not only operating system |
| Importing after a build | [Import failures](#import-openquant-fails-after-a-successful-build) | Package and binary locations; restart processes that loaded an older extension |
| Running a function on your data | [Input-error guide](/setup/input-errors/) | Exact shape, time units and row order; do not relax validation to force success |
| Importing notebook tooling before it starts | [Missing notebook dependencies](#nbformat-or-nbclient-cannot-be-imported) | Launcher path and failed module; this is not a kernel startup or Rust failure |
| Starting a notebook kernel | [Kernel startup failures](#a-notebook-fails-before-its-first-cell) | Kernel interpreter and the first startup exception; distinguish it from a failing cell |
| Comparing notebook outputs and seeing `stale` | [Read the notebook diff](/workflows/notebook-research-workflow/#explain-a-stale-result-before-regenerating) | Baseline revision, comparison mode, and the first changed source, output, or figure |
| Building or checking the website | [Docs quality gates](/setup/local-build/#documentation-quality-gates) | First failed gate and which later gates did not run |

If the [quickstart](/quickstart/) runs but prints `promote_candidate: False`,
setup has not failed. That is a research decision from its synthetic example,
not a request to reinstall or tune thresholds until it passes.

## A package install reports no matching distribution

**Source-checked** — OpenQuant is pre-release. The intended Python distribution is
`pyopenquant`, but the Python import is `openquant`; neither a `0.1.0` manifest nor a
changelog heading means a wheel has been published. Installing a similarly named package
is not a substitute for this repository. An available [CI wheel](/setup/python-bindings/#test-a-ci-wheel-without-compiling-locally)
can support an isolated packaging check; it is not a registry release or evidence
that a separate source checkout has been tested.

Use the [source setup](/setup/python-bindings/) and then the
[package identity receipt](/setup/python-bindings/#record-what-the-interpreter-loaded).
If a future release is available, check its exact version, Python version and wheel
platform against the release files. A version that exists but has no compatible wheel
is a different problem from an unpublished distribution. Do not bypass package-index
security or replace dependencies with an unrelated name to force installation.

## Rust toolchain and Python interpreter disagree on architecture

**Symptom** — `maturin develop` dies almost immediately, while plain
`cargo build` works fine:

```
error[E0463]: can't find crate for `core`
  |
  = note: the `aarch64-apple-darwin` target may not be installed
  = help: consider downloading the target with `rustup target add aarch64-apple-darwin`
error: could not compile `cfg-if` (lib) due to 1 previous error
💥 maturin failed
  Caused by: Failed to build a native library through cargo
```

**Cause** — `maturin` builds for the architecture of the *Python
interpreter*, not of your default Rust toolchain, so it passes
`--target aarch64-apple-darwin` explicitly. If `rustup` was ever installed
under Rosetta you have an `x86_64-apple-darwin` toolchain, which has no
arm64 standard library. `cargo build` succeeds because it uses the host
target and never crosses.

Confirm the mismatch:

```bash
rustup show | head -3        # "Default host: x86_64-apple-darwin"
uv run --no-sync --python .venv/bin/python python -c "import platform; print(platform.machine())"  # selected interpreter
```

**Fix** — add the missing standard library:

```bash
rustup target add aarch64-apple-darwin
```

This resolved the recorded missing-standard-library failure. A cross-build also needs
the platform linker and SDK; installing a Rust target does not provide those. Prefer a
native toolchain matching the selected interpreter when possible.

**Status: reproduced.** This is the error that blocked the first bindings
build on the machine this page was written on, and `rustup target add`
cleared it.

## `uv sync` fails with an opaque `pep517 build-wheel` error

**Symptom** —

```
Error: command ['maturin', 'pep517', 'build-wheel', '-i', '...', '--compatibility', 'off', '--editable']
returned non-zero exit status 1
hint: This usually indicates a problem with the package or the build environment.
```

**Cause** — a plain `uv sync` installs this project through maturin's PEP 517 hook.
The final nonzero status is a summary; inspect the earlier output for the actual cause,
which can include architecture, linker, compiler or build-environment errors.

**Fix** — capture the whole log and read upward from the bottom for the
first `error[E...]` or `error:` line:

```bash
uv sync --locked --group dev > sync.log 2>&1
rg -n "error|Caused by" sync.log
```

To isolate the project build, use the same environment as [Python bindings setup](/setup/python-bindings/).
Do not recreate an existing environment just to diagnose it:

```bash
uv sync --locked --group dev --no-install-project
uv run --no-sync --python .venv/bin/python maturin develop --release --manifest-path crates/pyopenquant/Cargo.toml
```

The first command can still fail while resolving or installing dependencies; it only
skips installing OpenQuant itself. The second exposes the native build directly without
another automatic project sync.

**Status: reproduced.**

## `maturin: command not found`

**Symptom** — a bare `maturin develop` is not found by the shell, or a
`uv run --no-sync ... maturin` invocation cannot find maturin in its environment.

**Cause** — maturin is a build-system requirement and a dev dependency, not a
guaranteed global command. A successful isolated PEP 517 build does not establish that
maturin is installed in your shell's environment. Unlike a bare shell command,
`just py-develop` uses `uv run`, which normally synchronizes the project's dependencies;
inspect its full error rather than assuming a global PATH failure.

**Fix** — from an existing checkout environment, install the locked development tools
and then invoke maturin through that environment:

```bash
uv sync --locked --group dev --no-install-project
uv run --no-sync --python .venv/bin/python maturin --version
```

If `.venv` does not exist, follow [Python bindings setup](/setup/python-bindings/) first.
There is no need to install a separate global maturin merely to use these commands.

**Status: source-checked.** The dependency declarations and invocation paths are read
from `pyproject.toml` and `justfile`; no missing-tool failure was induced in this session.

## `import openquant` fails after a successful build

**Symptom** — `maturin develop` reports success, then:

```
ModuleNotFoundError: No module named 'openquant'
```

or

```
ImportError: dynamic module does not define module export function (PyInit__core)
```

**Cause** — the first error can mean the package is absent from the selected
interpreter's environment. The second means the loaded native library lacks
the expected `PyInit__core` export; check for a stale or incorrectly named
extension instead of assuming it is the same installation-path problem.

The default maturin build enables `pyo3/abi3-py311` in `pyproject.toml`.
Its `cp311-abi3` wheel uses CPython's stable ABI for Python 3.11 and later;
a different supported CPython minor version alone does not require a rebuild.
Platform and architecture compatibility still matter. A custom build without
the stable-ABI feature may be interpreter-specific.

**Fix** — always name the interpreter explicitly, on both sides. Every
`just py-*` build/test recipe selects `.venv/bin/python`. For diagnosis, suppress
automatic syncing so the check observes the existing environment:

```bash
uv run --no-sync --python .venv/bin/python python -c "import sys; print(sys.executable); import openquant; print(openquant.__file__); import openquant._core; print(openquant._core.__file__)"
```

Printing the interpreter first still gives useful evidence when the import
fails. If the paths point to another checkout or environment, install into
the intended one and remove unintended path overrides. A recreated `.venv`
needs the package and its dependencies installed again; a compatible abi3
wheel can be reused. If the native export error remains, rebuild from this
checkout with the explicit maturin command in [bindings setup](/setup/python-bindings/)
and check which extension path is being loaded. Restart processes that imported the old binary.

**Status: not reproduced.** The reasoning is read off maturin's build
environment and the `[lib] name = "_core"` / `module-name =
"openquant._core"` wiring in `crates/pyopenquant/Cargo.toml` and
`pyproject.toml`; the failure itself was not triggered here.

## `AttributeError: 'builtins.PySeries' object has no attribute '_export'`

**Symptom** — `import openquant` works, but any `openquant._core.data.*_df`
call that takes a polars `DataFrame` raises this `AttributeError`, followed by
`while processing 'pydf'`.

**Cause** — the installed Python polars is older than 1.28.1. The extension
takes each column through `pyo3-polars` 0.28, which calls the polars
`Series._export` method; older Python polars releases do not have it.
`pyproject.toml` requires `polars>=1.28.1`, so this only happens when polars
was installed or pinned outside it.

**Fix** — for this missing-method failure, upgrade polars in the environment the extension runs in. The command below selects the known-compatible 1.x fallback; it is a diagnostic pin, not the project's full supported version range:

```bash
uv pip install --python .venv/bin/python 'polars>=1.28.1,<2'
```

**Status: reproduced** with polars 1.25.2 and 1.27.1 against the extension
built from this repository; 1.28.1, 1.29.0, 1.32.3 and 1.44.2 pass
`python/tests/test_data_module.py`. (Before #220 the extension used a patched
`pyo3-polars` 0.20.0 to avoid a `compat_level` `TypeError` on polars 1.32.3
and later; that patch is gone.)

## `linker 'cc' not found` (Linux)

**Symptom** — every Rust build fails at the link step, no matter which
crate.

**Cause** — `rustc` shells out to the system C compiler to link. `rustup`
installs neither.

**Fix** —

```bash
sudo apt-get install -y build-essential      # Debian/Ubuntu
sudo dnf groupinstall -y "Development Tools" # Fedora/RHEL
```

On macOS the equivalent is `xcode-select --install`.

**Status: not reproduced** — this page was written on macOS, where the
Command Line Tools were already present.

## The build is killed, or the machine swaps to a halt

**Symptom** — `cargo` or `maturin` output ends in `signal: 9, SIGKILL` or
`Killed`, usually while compiling `polars`.

**Cause** — this workspace depends on `polars 0.55` and `nalgebra 0.35`.
Cargo compiles as many crates in parallel as you have cores, and several
polars crates are individually memory-hungry. On a machine with less than
about 2 GB of RAM per core, the peak overlaps and the OOM killer wins.

**Fix** — trade wall-clock for memory:

```bash
cargo build -j 2                # or: export CARGO_BUILD_JOBS=2
```

`maturin` inherits `CARGO_BUILD_JOBS`, so export it before
`maturin develop` rather than passing `-j` to maturin.

**Status: not reproduced.** The dependency set is read from
`crates/openquant/Cargo.toml`; the OOM was not induced here, and the
2 GB-per-core figure is a rule of thumb, not a measurement.

## Python runs out of memory building bars from a large dataset

**Symptom** — `build_time_bars` / `build_volume_bars` /
`build_dollar_bars` on a multi-million-row frame consumes far more memory
than the frame itself, and may be killed.

**Cause** — this is structural, not a leak. `openquant.bars` crosses the
PyO3 boundary with plain Python objects. In
`python/openquant/bars.py`, `_build_by_symbol` does, per symbol:

```python doc-check=skip
rows = rust_builder(
    [str(x) for x in sdf["ts"].to_list()],
    [float(x) for x in sdf["close"].to_list()],
    [float(x) for x in sdf["volume"].to_list()],
    param,
)
```

Three fully materialised Python lists go in — one of them a list of
formatted timestamp *strings* — and a Python list of 9-tuples comes back,
before any of it becomes a DataFrame. A Python `str` and `float` cost
tens of bytes each in object overhead alone, so peak memory is a large
multiple of the Arrow-backed frame you started from.

**Fix** — reduce the data retained at once without splitting a symbol's
ordered input stream. Load and process complete symbols separately, and
persist completed outputs instead of retaining every symbol's frame. This
can reduce simultaneous input/output storage, but it does not remove the
per-symbol Python-list cost.

Do not treat independent time chunks followed by concatenation as equivalent
to one call. Each call starts a new aggregation state. Tick, volume and dollar
bars can lose unfinished bars at a boundary; time bars retain a trailing
partial bar and start the next call with a new anchor. A calendar-date boundary
does not in general fix either problem. The Python wrappers do not expose
state to carry an unfinished bar into the next call.

The [executed chunk-boundary comparison](/modules/data-structures/#decide-where-aggregation-state-resets)
shows a case where both paths return two time bars but their member rows differ.
Compare complete records when checking a proposed batching change, not only bar counts.

If one complete symbol still exceeds the memory budget, use more memory or
implement state-preserving streaming and verify it against a single-pass
reference. There is no general safe chunk size for the existing wrappers.

**Status: source-checked.** The materialization and per-call state behavior
come from `python/openquant/bars.py` and the Rust bar builders; no peak-memory
profile was measured here.

## Run or imbalance bars close at unexpected trades

First distinguish the stopping statistic from the output's observation count and
unsigned volume. These native builders take ordered trade lists, not the frame
wrapper, and they implement fixed-threshold variants rather than AFML's adaptive
expectations.

| Symptom | Check |
| --- | --- |
| A flat price extends a run | After a signed price change, a tie inherits that sign and counts toward the run. Initial ties have sign zero. |
| The second bar needs more rows than expected | Direction resets after every completed bar. Its first trade and subsequent initial ties are unsigned, even when the previous bar ended with a nonzero sign. |
| Tick imbalance closes but a run does not | Opposite signs subtract from imbalance but break a consecutive run. The [reversal example](/modules/data-structures/#separate-consecutive-runs-from-net-imbalance) distinguishes them. |
| Reported volume greatly exceeds the imbalance threshold | Every trade contributes to reported volume, including unsigned and negatively signed trades. The threshold instead tests the absolute signed sum in the selected units. |
| A flat path yields no bars at a positive threshold | No direction is established; a large total volume alone cannot close an imbalance bar. The unfinished tail is dropped. |

Use the [row-by-row reset trace](/modules/data-structures/#trace-direction-across-a-completed-bar)
and [weighted totals example](/modules/data-structures/#distinguish-signed-activity-from-reported-totals)
as small reproducers. Compare exact first/last timestamps and full bar records,
then preserve the raw input, builder, threshold units and loaded revision in the
report. Do not adjust the threshold just to make counts match another library:
first reconcile its tie, reset and adaptive-threshold policies. The current reset
policy is under discussion in [#279](https://github.com/Open-Quant/openquant/issues/279).

## The slow structural-break test looks stalled

**Symptom** — `cargo test` sits on `test_sadf_test` for a long time.

**Cause** — this case is deliberately slow; a quiet terminal alone does not
establish a hang. The test is annotated in
`crates/openquant/tests/structural_breaks.rs`:

```rust
#[ignore = "long-running hotspot; run explicitly with `cargo test -p openquant --test structural_breaks test_sadf_test -- --ignored`"]
```

It is excluded from the default run. A line ending in `... ignored` means the
test was listed, not executed. If it is actually running, inspect the launcher
for `--ignored` or `--include-ignored`, including flags added by a recipe.

**Fix** — use the fast path for iteration and run the slow test
deliberately:

```bash
cargo test --workspace --lib --tests --all-features -- --skip test_sadf_test
cargo test -p openquant --test structural_breaks test_sadf_test -- --ignored
```

See [Rust check scopes](/setup/local-build/#match-the-rust-check-to-the-evidence-you-need)
before using a fast-run result as verification for a structural-break change.

**Source-checked** — the test annotation and selection flags above match the
integration test and the current recipes.

## An optional pandas or scikit-learn import fails

The base package declares NumPy, Polars and PyArrow as runtime dependencies. Pandas
and scikit-learn are not included in the repository's development dependency group,
and no pandas/scikit-learn installation extra is declared. A successful base import
therefore does not establish that these optional integrations are available.

| Symptom | Relevant operation | Next step |
| --- | --- | --- |
| `RuntimeError: pandas is not installed` | `adapters.to_pandas(frame)` checks for pandas before delegating to Polars | Add pandas to the environment that calls the bridge, or continue using the Polars frame. |
| `ModuleNotFoundError: No module named 'sklearn'` | Your code imports an external estimator or `GridSearchCV` | Add the distribution named `scikit-learn` to that research environment. The import name is `sklearn`. |
| A custom estimator behaves differently when scikit-learn is present | `feature_importance` attempts `sklearn.base.clone`; without it, or on `TypeError`, it uses `deepcopy` | Inspect the [estimator cloning contract](/modules/feature-importance/) and ensure each fold starts from the intended unfitted state. |

Inspect the interpreter you actually use:

```python
import importlib.util
import sys

print("interpreter:", sys.executable)
for module in ("openquant", "pandas", "sklearn"):
    print(module, "available" if importlib.util.find_spec(module) else "not installed")
```

An available module spec means Python can locate it, not that importing it or loading
its compiled dependencies will succeed. If an installed package fails to import, retain
the full exception and check dependency consistency in the same environment:

```bash
uv pip check --python .venv/bin/python
```

In a separate research project managed by uv, `uv add pandas` or `uv add scikit-learn`
records the chosen optional dependency in that project's metadata and lockfile. Running
those commands in this repository changes its project files. An ad hoc environment-only
install is not recorded in `uv.lock` and a later exact sync may remove it. Record optional
versions with the result and restart an existing notebook kernel after changing its
environment. The native OpenQuant examples do not require scikit-learn merely because
some APIs also accept scikit-learn-style estimators.

## `nbformat` or `nbclient` cannot be imported

A missing `nbformat` or `nbclient` at the start of the notebook runner or
[interpreter probe](/workflows/notebook-research-workflow/#inspect-the-interpreter-inside-the-kernel)
is a launcher dependency failure. The runner has not tried to open a kernel
yet. The OpenQuant wheel does not install the notebook development group.

From the checkout, install the locked development group and verify the
launcher imports before re-running:

```bash
uv sync --locked --group dev --no-install-project
.venv/bin/python -c 'import sys, nbformat, nbclient; print(sys.executable)'
```

The import check only covers the launcher. It does not prove that the native
extension has been installed in this environment, that a kernel can start,
or that notebook outputs match. Use the
[one-notebook check](/workflows/notebook-research-workflow/#start-with-one-notebook)
after completing the native setup.

## A notebook fails before its first cell

A successful shell import is not a successful Jupyter run. Use the
[one-cell kernel probe](/workflows/notebook-research-workflow/#inspect-the-interpreter-inside-the-kernel)
with the prepared environment before rerunning a long notebook. It uses the same
executor without rewriting the research notebook.

| First error | What to check next |
| --- | --- |
| Kernel not found or an unexpected Python executable | Inspect the environment's `python3` kernelspec and the probe's inside-kernel paths. The executor explicitly selects `python3`; notebook metadata alone does not override it. |
| Kernel dies before replying to `kernel_info` | Read the earlier exception. A restricted Linux run reproduced this with `Operation not permitted` during ZeroMQ interface discovery. Interface enumeration can fail even when a loopback socket can bind; the final exception alone does not identify the cause. |
| `Address already in use` on loopback | Treat this as a bind conflict, not a Python cell failure. The error does not identify the process holding the port. Compare the serial and parallel runs below. |
| `Permission denied` on bind | Check the runner's loopback permissions. This is different from both an occupied port and interface discovery. |
| A Python cell traceback | Inspect the partially executed output at the path reported by the executor. Fix that cell or its input, not the kernel's startup configuration. |

The executor writes partial output after an ordinary cell execution error.
A kernel-start exception can occur before that write, so the absence of an output
file does not establish that the notebook was never attempted. Keep the command,
stdout/stderr and environment receipt alongside the result.

If the runtime cannot start the real kernel, preserve the failed gate and use a
runtime that supports it. Do not disable security controls, suppress the error,
or replace the executor with a plain `exec` loop to report success.
`notebooks/python/scripts/smoke_all.py` is a useful **separate** API smoke check,
not validation of notebook rich outputs, kernel isolation or committed figures.
A one-cell probe in another environment also does not replace the affected full
notebook run and output comparison.

### Compare serial and parallel kernel starts

Use a disposable checkout of the **same commit**, with the same locked
dependencies and release extension. Clear unintended notebook input overrides.
If the log identifies the affected notebook, run its numeric ID first:

```bash
just notebooks-run --check --jobs 1 --only 01  # replace 01 with the affected ID
just notebooks-run --check --jobs 1           # full suite including figure comparison
```

If the full serial check passes, repeat with the original worker count in an
isolated environment (use `--jobs 0` to match hosted CPU-based concurrency).
A serial pass with a parallel failure narrows the problem to the conditions of
the parallel run; it does not identify who held the port or establish CI recovery.
Keep the first ZeroMQ error, notebook selection, worker count and exact SHA.
Do not kill the process that owns a port without identifying it.

If the parallel traceback has no notebook name, do not use the last `ok` line
to identify the failed notebook. The runner prints results as workers finish.
In the December 11 job, a startup exception escaped before a named result could be
printed, so the log does not show which unreported notebooks started. Use
`just notebooks-run --list` to find IDs, then use
`just notebooks-run --check --jobs 1 --only NN` with an actual ID to check a
suspect notebook. A single-notebook pass does not exercise full-suite
parallelism or compare the suite's exported figures.

#### Tell a passing run from a fixed failure

In the hosted [Notebooks workflow](/workflows/notebook-research-workflow/#what-ci-checks),
read **Execute every notebook** and **Committed outputs are up to date** on
the same job and commit. Do not use artifact upload as a substitute for either:
the upload runs even after a failure, and in-place execution can leave committed
notebooks alongside fresh outputs.

| Same main commit (`8f13dd6`), different scheduled runs (UTC dates) | Execution | Committed-output comparison |
| --- | --- | --- |
| [December 11](https://github.com/Open-Quant/openquant/actions/runs/48681756931/job/149634164567) | Several notebooks ran before a loopback bind conflict; the kernel never replied to `kernel_info`. | Skipped. |
| [December 12 (earlier)](https://github.com/Open-Quant/openquant/actions/runs/48907585334/job/150414392552) | All eligible notebooks executed successfully. | Passed. |
| [December 12 (later)](https://github.com/Open-Quant/openquant/actions/runs/49039083886/job/150840900425) | All eligible notebooks executed successfully. | Passed. |

The two successful jobs verify the committed outputs at that commit in those
runs. They do not identify the port owner or prove the failure was fixed. If it
recurs, compare the first error and the actual worker count on the affected
runner before attributing it to a code change. `--jobs 0` selects a worker count
from the current machine's CPUs, so the same flag need not reproduce the same
parallelism elsewhere.

**Status: source-checked.** The distinctions follow
`notebooks/python/scripts/execute_notebook_cells.py` and the workflow's probe.
The exact permission failure is runtime-dependent; the table is not evidence that
a particular notebook or operating system has failed.

### Keep a failing notebook output

Run from the repository root after environment setup, with all unintended source and
registry overrides cleared. The direct executor uses the same real Jupyter kernel; the
paths below keep the output, exported figures and data cache outside the checkout:

```bash
(
run_dir=$(mktemp -d) || exit
status=0
OPENQUANT_FIGURE_DIR="$run_dir/figures" \
OPENQUANT_DATA_CACHE="$run_dir/cache" \
MPLBACKEND=Agg \
uv run --no-sync --python .venv/bin/python \
  python notebooks/python/scripts/execute_notebook_cells.py \
  notebooks/python/01_event_labeling_and_pipeline.ipynb \
  --out "$run_dir/notebook.ipynb" > "$run_dir/runner.log" 2>&1 || status=$?
printf 'Exit status: %s\nEvidence: %s\n' "$status" "$run_dir"
exit "$status"
)
```

Read `runner.log` first. An ordinary cell error is also in `notebook.ipynb`; a
kernel startup error may leave only the log. This diagnostic neither compares
against committed output nor checks figures. It does not isolate other writes or
access to custom data. Use a disposable checkout for notebooks whose side effects
you have not inspected, and record the checkout SHA with the evidence.

## A build runs out of temporary disk space

`No space left on device` is a capacity error, not necessarily a Rust or Python
defect. Check the filesystem holding the build target and dependency cache, not
only free space beside the repository. In a disposable environment, a small
memory-backed temporary directory can fill while another writable volume has room.

Use a writable build/cache directory with sufficient space and record any
`CARGO_TARGET_DIR` or `UV_CACHE_DIR` override with the build command. Do not
delete unrelated work, retained test evidence or other agents' caches to make room.
After moving build output, rerun the failed build and confirm the loaded extension
using the [source identity receipt](/setup/python-bindings/#record-what-the-interpreter-loaded);
do not count the interrupted build as a pass.

**Status: source-checked.** Directory selection is a build-environment decision,
not a change to the package's numerical behavior.

## Docs-site gates

Failures in `check:links`, `check:api-drift` and `check:content-schema`
are maintainer gates, not first-run problems. They are documented where
they are run, on [Local Build Setup](/setup/local-build/#when-a-gate-fails).

## The call succeeds, but the numbers disagree

First distinguish a contract mismatch from a numerical defect. Confirm the interpreter,
package and extension paths using the import checks above, then reduce the comparison to
one function with explicit inputs. A package version alone cannot identify the loaded code.
For validation exceptions or non-finite output, start with [Diagnose input errors](/setup/input-errors/).

| Difference you see | Compare before changing the calculation |
| --- | --- |
| Sharpe differs by a fixed scale | Match return frequency, `sqrt(periods_per_year)` and risk-free units. The low-level `backtest_stats.sharpe_ratio` takes a per-period risk-free value; the pipeline accepts an annual rate. See the [executed comparison](/workflows/python-core-workflow/). |
| Sharpe differs slightly on a short sample | The low-level ratio uses sample standard deviation (`ddof=1`); NumPy's default is `ddof=0`. Compare the same observations, including whether a leading zero was added to a backtest frame. |
| Allocator Sharpe differs from strategy Sharpe | The allocator reports its fitted portfolio on supplied price/return inputs. The convenience pipeline's strategy curve is a separate calculation; its weights do not drive that curve. Check [portfolio conventions](/modules/portfolio-optimization/) and [pipeline accounting](/modules/pipeline/). |
| A saved CLA result reports positive expected returns although every supplied forecast is zero | Earlier versions perturbed the last forecast. Current code preserves the vector and solves the equal-return minimum-variance point. Check the loaded revision and the [equal-return contract](/modules/cla/#equal-return-inputs-preserve-the-forecasts), then compare reported means with the original forecasts. |
| ES differs at a quantile boundary | This implementation averages observations strictly below its VaR cutoff. Ties can reduce the selected tail or make it empty. Compare the actual selected observations, not just the requested percentage. |
| Two CV runs have different training rows | Match label spans, their units and input order, the number of splits and the embargo fraction. Purging uses closed spans; embargo is based on sample positions. Use [split diagnostics](/modules/cross-validation/) to explain exclusions. |
| A hash matches but a result differs | Content hashing normalizes row order. Check the order consumed by the calculation, duplicate policy, protocol settings and loaded binary; a data hash is not a complete execution identity. |

Use a small deterministic example and an independent reference with the same conventions.
Keep the expected formula or reference implementation separate from the function under test.
Do not loosen tolerances, fill NaN with zero, or discard inconvenient observations merely to
make the results agree. If the matched comparison still differs, report the inputs, expected
and actual values, conventions and revision with the reproducer. Statistical sampling
uncertainty and floating-point rounding require different explanations.

## Still stuck

Open an issue with the output of:

```bash
rustc --version && cargo --version && uv --version
rustup show | head -5
uv run --no-sync --python .venv/bin/python python -c "import platform, sys; print(sys.executable, platform.machine(), sys.version)"
```

Include the exact failing command and its first substantive error, plus the interpreter
and extension paths when import succeeds. Redact credentials or private source locations
from logs before sharing them.
