---
title: "hpc_parallel"
description: "AFML's atoms and molecules: split a job into contiguous chunks of equal work, run a callback over each in serial or on threads, and get the outputs back in order."
status: authored
last_authored: '2026-12-04'
audience:
  - quant-dev
  - platform-engineering
module: "hpc_parallel"
api_surface: "rust-only"
afml_chapter:
  - "20"
citation:
  - "López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley. Chapter 20: §20.4 Atoms and Molecules (§20.4.1 Linear Partitions, §20.4.2 Two-Nested Loops Partitions, Snippets 20.5–20.6); §20.5 Multiprocessing Engines (Snippets 20.7–20.9)."
rust_api:
  - "partition_atoms"
  - "run_parallel"
  - "dispatch_async"
  - "AsyncParallelHandle"
  - "ExecutionMode"
  - "PartitionStrategy"
  - "HpcParallelConfig"
  - "MoleculePartition"
  - "ParallelRunReport"
  - "HpcParallelMetrics"
  - "ProgressSnapshot"
  - "HpcParallelError"
sidebar:
  badge: Module
---

Most of the expensive loops in this library are embarrassingly parallel: one label per
event, one feature per asset, one backtest per parameter set. AFML's Chapter 20 names the
pieces. An **atom** is the smallest task that cannot be split; a **molecule** is a contiguous
group of atoms handed to one worker. The whole design problem is choosing the molecules so
that every worker finishes at the same time, because a parallel run is only as fast as its
slowest molecule.

This module is the Rust version of the book's `mpPandasObj`: `partition_atoms` forms the
molecules, `run_parallel` runs a callback over each of them, in serial or on a pool of
threads, and returns the outputs in molecule order with a timing report.

## Equal atoms or equal work

`PartitionStrategy::Linear` gives molecules atom counts differing by at most one, AFML's `linParts`.
With $N$ atoms and $M$ molecules, molecule $i$ ends at

$$
b_i = \left\lfloor \frac{iN}{M} \right\rfloor .
$$

That is right when atoms cost the same. Many do not. Building a lower-triangular matrix —
an overlap matrix, a distance matrix, anything with a loop over $j<k$ inside a loop over $k$
— makes atom $k$ touch exactly $k$ cells when atoms are indexed from zero.
For a molecule spanning $[a,b)$, its exact cell count is
$\sum_{k=a}^{b-1}k=(b-a)(a+b-1)/2$. The continuous approximation is
$(b^2-a^2)/2$. With equal-width linear partitions that approximation
makes the last molecule $2M-1$ times as costly as the first; the exact ratio can differ.
If the first molecule contains only atom zero, its cell count is zero and the ratio is undefined.

`PartitionStrategy::Nested`, AFML's `nestedParts`, picks the boundaries that make those costs
approximately equal:

$$
b_i = \operatorname{round}\!\left(N\sqrt{i/M}\right)
\quad\Longrightarrow\quad
\frac{b_i^2-b_{i-1}^2}{2} \approx \frac{N^2}{2M}.
$$

Early molecules get many cheap atoms, late molecules a few expensive ones. The book solves a
quadratic for each boundary so that the discrete sums $\sum k$ match; this is the continuous
form of the same rule before rounding. The implementation also clamps each boundary so
every remaining molecule receives at least one atom; this can substantially change the
formula when there are nearly as many molecules as atoms. With `N=M`, every molecule
contains exactly one atom, regardless of strategy.

`HpcParallelConfig::mp_batches` is the book's `mpBatches`. The job is split into
up to `workers × mp_batches` molecules, capped at the atom count. With `mp_batches > 1`,
a worker can take several molecules and a
slow molecule occupies only one worker while the others take remaining jobs. More batches
can improve load balancing when neither strategy predicts costs, but add scheduling overhead.

<img src="/figures/modules/hpc-parallel.svg" alt="Linear molecules have equal spans but increasing work; nested molecules have decreasing spans and nearly equal work, for 1000 atoms split into four molecules." />

[Open the full-size figure](/figures/modules/hpc-parallel.svg) to inspect labels or zoom on a narrow screen.

*The boundary formulas above applied to 1,000 atoms and four molecules. Spans are
half-open intervals $[\mathrm{start},\mathrm{end})$; work is the exact discrete sum
$\sum_{k=\mathrm{start}}^{\mathrm{end}-1} k$, not elapsed time. Both strategies total
499,500 work units. Nested work ranges from 124,750 to 124,974, close to the mean
124,875. The bars share one scale, so their lengths can be compared across panels.*

## From Rust

```rust
use openquant::hpc_parallel::{
    partition_atoms, run_parallel, ExecutionMode, HpcParallelConfig, HpcParallelError,
    MoleculePartition, PartitionStrategy,
};

// Row k of a lower-triangular job touches k cells, so atom k costs k.
let cost = |p: &MoleculePartition| (p.start..p.end).sum::<usize>();

let linear = partition_atoms(1_000, 4, PartitionStrategy::Linear)?;
let nested = partition_atoms(1_000, 4, PartitionStrategy::Nested)?;
assert_eq!(linear.iter().map(|p| p.end).collect::<Vec<_>>(), [250, 500, 750, 1000]);
assert_eq!(nested.iter().map(|p| p.end).collect::<Vec<_>>(), [500, 707, 866, 1000]);
// Equal atom counts, unequal work: the last linear molecule costs about 7 times the first.
assert_eq!(linear.iter().map(cost).collect::<Vec<_>>(), [31_125, 93_625, 156_125, 218_625]);
// Nested molecules cost the same to within 0.2%.
assert!(nested.iter().all(|p| (cost(p) as f64 / 124_875.0 - 1.0).abs() < 2e-3));

// The job itself: each molecule returns the sums of its rows, in atom order.
let atoms: Vec<usize> = (0..1_000).collect();
let row_sums =
    |rows: &[usize]| Ok::<Vec<usize>, String>(rows.iter().map(|&k| (0..k).sum()).collect());
let config = |mode| HpcParallelConfig {
    mode,
    partition: PartitionStrategy::Nested,
    mp_batches: 4,
    progress_every: 1,
};
let serial = run_parallel(&atoms, config(ExecutionMode::Serial), row_sums)?;
let threaded =
    run_parallel(&atoms, config(ExecutionMode::Threaded { num_threads: 4 }), row_sums)?;

// Serial counts as one worker, so the two runs cut the job differently...
assert_eq!(serial.metrics.molecules_total, 4);
assert_eq!(threaded.metrics.molecules_total, 16);
// ...but outputs come back in molecule order, so the flattened results are identical.
assert_eq!(serial.outputs.concat(), threaded.outputs.concat());
assert_eq!(threaded.outputs.concat()[999], 999 * 998 / 2);
// The imbalance ratio compares atom counts, not work: 500 atoms against a mean of 250.
assert_eq!(serial.metrics.partition_imbalance_ratio, 2.0);

let failing =
    run_parallel(&atoms, config(ExecutionMode::Threaded { num_threads: 4 }), |rows| {
        if rows.contains(&0) {
            Err("row 0 is bad".to_string())
        } else {
            Ok(rows.len())
        }
    });
assert!(matches!(failing, Err(HpcParallelError::CallbackFailed { molecule_id: 0, .. })));
```

The callback receives a slice of atoms, not one atom, and returns one value per molecule;
putting the pieces together is the caller's job, here a `concat`. That matches the book,
where the callback takes a `molecule` argument and `mpPandasObj` concatenates what comes back.

`dispatch_async` runs the same thing on a background thread and returns a handle, with
`is_finished()` to poll and `wait()` to collect the report. It takes ownership of the input
vector; dropping the handle does not cancel the background computation.

## Empty input and invalid configuration

An empty job can be a valid result without calling any user code. It is
different from starting a misconfigured runner. `partition_atoms(0, 0, ...)`
returns no partitions directly, but `run_parallel` validates its
configuration even for an empty input:

```rust
use openquant::hpc_parallel::{
    partition_atoms, run_parallel, ExecutionMode, HpcParallelConfig, HpcParallelError,
    PartitionStrategy,
};

let atoms: [usize; 0] = [];
let unexpected_callback = |_: &[usize]| -> Result<(), &'static str> {
    panic!("empty jobs must not call the callback");
};
let config = HpcParallelConfig { mode: ExecutionMode::Serial, ..Default::default() };
let report = run_parallel(&atoms, config, unexpected_callback)?;
assert!(report.outputs.is_empty());
assert!(report.metrics.progress.is_empty());
assert_eq!(report.metrics.molecules_total, 0);
assert!(matches!(
    run_parallel(&atoms, HpcParallelConfig { mp_batches: 0, ..config }, unexpected_callback),
    Err(HpcParallelError::InvalidConfig(_))
));
assert!(partition_atoms(0, 0, PartitionStrategy::Linear)?.is_empty());
assert!(matches!(
    partition_atoms(1, 0, PartitionStrategy::Linear),
    Err(HpcParallelError::InvalidConfig(_))
));
```

This lets an upstream filter legitimately produce no work without hiding a
bad worker or batch configuration.

## What to watch for

- **`Serial` is not the same partition as `Threaded`.** It counts as one worker, so it forms
  `mp_batches` molecules where a threaded run forms `num_threads × mp_batches`. A callback
  whose result depends on where the molecule boundaries fall will give different answers in
  the two modes. The book's single-thread debugging mode has the same property. Compare
  flattened outputs, as the example does, not per-molecule ones.
- **Ordered outputs do not imply ordered execution.** Thread scheduling, callback side
  effects and the first error to arrive can vary between runs. `Send + Sync` permits safe
  sharing; it does not make a callback deterministic. Derive random seeds from stable atom
  identities, and preserve those identities when assembling results.
- **`partition_imbalance_ratio` measures atoms, not work.** It is the largest molecule's atom
  count over the mean. A well-balanced nested partition reports 2.0 in the example, and a
  linear partition of a triangular job reports 1.0 while its last molecule does about seven times
  the work of its first.
- **Nested assumes cost rises with the index.** The book's `nestedParts` takes an
  `upperTriang` flag for jobs whose cost *falls* with the index; this module has no such flag.
  For those, reverse the atoms before calling. If each callback emits one result per atom
  in slice order, concatenate and reverse that flat result, or map by original atom index.
  Reversing only the outer vector of molecule outputs does not restore within-molecule order.
- **A failing callback does not cancel the run.** In threaded mode every molecule still
  executes, and the first error to arrive is returned once all have finished; in serial mode
  the run stops at the first error. Either way no partial outputs are returned.
- **A panicking callback is an error, not a crash.** `run_parallel` catches the panic per
  molecule and returns `HpcParallelError::WorkerPanic`, as `dispatch_async`'s `wait()` does.
  The panic message is still printed by the panic hook. In threaded mode the other
  molecules still run, so a callback must not depend on state a panic could leave broken.
- **Progress is recorded, not reported.** `progress_every` controls how often a
  `ProgressSnapshot` is appended to `metrics.progress`, which you read after the run. Nothing
  is printed while it runs, unlike the book's `reportProgress`.
- **Every output is held until the end.** There is no on-the-fly reduction (AFML §20.5.5).
  If each molecule returns something large, return a summary from the callback instead.
- **These are threads, not processes.** Chapter 20's case for multiprocessing is Python's
  global interpreter lock, and so is its advice on pickling. Rust threads share the atoms
  by reference and need neither; the callback must be `Send + Sync`.
- **A nested partition of 7 atoms into 7 molecules used to panic.** Rounding the nested boundaries could push one past
  the end of the atoms, so a nested partition with nearly as many molecules as atoms either
  panicked or came back a molecule short. Every molecule now gets at least one atom.

## Related modules

- [`streaming-hpc`](/modules/streaming-hpc/) — runs many event streams through
  `run_parallel`, one stream per atom.
- [`combinatorial-optimization`](/modules/combinatorial-optimization/) — exhaustive searches,
  the other kind of job Part 5 of the book parallelises.
- [`codependence`](/modules/codependence/) — pairwise distance matrices, a triangular
  workload of exactly the kind nested partitions are for.
