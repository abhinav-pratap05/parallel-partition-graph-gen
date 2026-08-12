# Parallel Partition Graph Generator

This project studies **integer partition generation**,parallel partition generation,
and **partition graph construction** using both **CUDA** and **OpenMP** implementations.
A partition graph contains one node per integer partition of `n` and a
directed edge `P → Q` whenever `Q` is obtained from `P` by splitting one
part into two smaller parts.

The repository contains four independent implementations designed to
compare:

- GPU vs. CPU execution,
- **parallel partition generation on GPU threads vs. parallel partition generation on CPU threads*
- BFS-based local-move enumeration vs. recursive enumeration,
- trie-based deduplication vs. flat-array generation, and
- split-derived edge construction vs. all-pairs edge checking.

## Quick start

### CUDA version

In Google Colab, create a code cell and put the following as the first
line, followed by the full contents of the source file pasted below it:

```
%%writefile partition_cuda.cu
<paste the full contents of src/partition_cuda.cu here>
```

Then, in a separate cell, compile and run:

```bash
!nvcc -O2 -arch=sm_75 partition_cuda.cu -o partition_cuda
!./partition_cuda
```

`sm_75` targets the NVIDIA T4 GPU used by most free-tier Colab runtimes.
To check which GPU you were actually assigned, run `!nvidia-smi` — the
GPU name is shown near the top of the output — then look up its compute
architecture if it isn't a T4 (for example `sm_86` for many RTX 30-series
GPUs, `sm_89` for many RTX 40-series GPUs). If you're not sure, omit
`-arch=sm_75` entirely and let `nvcc` pick a default; it will still
compile, just without architecture-specific tuning.

When prompted, enter `n` — the integer to partition.

Repeat the same steps for `partition_graph.cu`, substituting the
filename in the `%%writefile` cell and the `nvcc`/`./` commands.

### OpenMP version

In Google Colab, create a code cell and put the following as the first
line, followed by the full contents of the source file pasted below it:

```
%%writefile partition_graph_omp.cpp
<paste the full contents of src/partition_graph_omp.cpp here>
```

Then, in a separate cell, compile and run:

```bash
!g++ -O2 -std=c++17 -fopenmp partition_graph_omp.cpp -o partition_graph_omp
!./partition_graph_omp
```

When prompted, enter `n`.

Repeat the same steps for `partition_graph_ompserial.cpp`. Note that
although this file links OpenMP and is compiled with `-fopenmp`, it
internally forces single-threaded execution — it exists as a serial
timing baseline to compare against `partition_graph_omp.cpp`'s parallel
speedup, not as a parallel version itself.

## Files

| File | Runs on | Output | Notes |
|------|----------|--------|-------|
| `src/partition_cuda.cu` | GPU (CUDA) | Partitions only |**Parallel partition generation on GPU threads** using BFS with local moves and linear-scan deduplication |
| `src/partition_graph.cu` | GPU (CUDA) | Full partition graph | **Parallel recursive partition generation on GPU threads**, split-derived edges, trie deduplication |
| `src/partition_graph_omp.cpp` | CPU (OpenMP) | Full partition graph | DP counts, flat arrays, **Parallel partition generation with OpenMP threads**, all-pairs edge check |
| `src/partition_graph_ompserial.cpp` | CPU (serial baseline) | Full partition graph | Same logic as the CUDA graph version, forced single-threaded |

**Compile-time limits per file** (fixed-size arrays — see "Known
limitations" below for what happens if `n` exceeds these):

- `partition_cuda.cu`: `N_MAX = 30`, `K_MAX = 30`, `MAX_COMBS = 2300`, `MAX_LEN = 30`
- `partition_graph.cu`: `N_MAX = 25`, `K_MAX = 25`, `MAX_LEN = 25`, `MAX_COMBS = 2048`, `MAX_EDGES = 10000`, `TRIE_NODES = 12000`
- `partition_graph_omp.cpp`: `N = 45`, `MAX_PARTS = N`
- `partition_graph_ompserial.cpp`: `MAX_LEN = 55`, `MAX_COMBS = 300000`, `MAX_EDGES = 1000000`, `TRIE_NODES = 500000`

## Scaling to larger machines

The values above were chosen to fit comfortably within the memory limits
of a typical Google Colab T4 GPU and Colab CPU runtime. If you have
access to a machine with a larger GPU (more VRAM), more system RAM, or a
newer GPU architecture, these limits can be increased by editing the
corresponding `#define` constants in the source files and recompiling.

Examples of parameters that can be increased on stronger hardware:

- `MAX_COMBS`
- `MAX_EDGES`
- `TRIE_NODES`
- `MAX_LEN`
- `N_MAX`

For example, a GPU with substantially more memory than a Colab T4 may
allow significantly larger values of `MAX_COMBS` and `TRIE_NODES`,
enabling experiments with larger `n`. The OpenMP versions can also
benefit from machines with more CPU cores and RAM.

## Requirements

- A Google Colab account (all four files were developed and run on Colab).
- For the two CUDA files: a Colab GPU runtime.
  `Runtime -> Change runtime type -> Hardware accelerator -> T4 GPU`
  (or whichever GPU Colab assigns you — T4 is the typical free-tier GPU).
  Verify it's active and check versions before running:
  ```
  !nvidia-smi
  !nvcc --version
  ```
- For the two OpenMP files: no GPU is required. A CPU-only runtime works
  (`Runtime -> Change runtime type -> Hardware accelerator -> None`), and
  they'll also run fine on a GPU runtime if you don't want to switch back
  and forth. Verify your compiler and available cores:
  ```
  !g++ --version
  !nproc
  ```


## Known limitations

- All four files use **fixed-size arrays** sized by compile-time
  constants (listed above under "Files"). The number of partitions of
  `n` grows quickly — `p(30) = 5,604`, `p(40) = 37,338`, `p(45) = 89,134`
  — so if `n` is pushed past what a file's constants were sized for,
  generated partitions or edges beyond the array capacity will either be
  silently dropped (not all insertion points in this code check their
  "array full" return values) or cause undefined behavior from an
  out-of-bounds write. If you plan to run `n` larger than the defaults
  above, raise the relevant `#define` constants first and re-test
  against a known partition count (OEIS
  [A000041](https://oeis.org/A000041)) before trusting the output.
- `partition_cuda.cu` deduplicates via a linear scan (`isUnique`) rather
  than a trie, so its cost grows with the number of partitions already
  found at each length `k` — fine at the tested range, but it will slow
  down disproportionately if pushed to larger `n`.
- `partition_graph_omp.cpp`'s edge-construction step compares every
  partition of length `k` against every partition of length `k+1`
  (`is_child_of_parent_host`), which is much more expensive than the
  split-derivation approach used in `partition_graph.cu` /
  `partition_graph_ompserial.cpp` as partition counts grow.
- All four programs print full output (partitions and/or edges) to
  stdout/Colab cell output. For larger `n`, this can be slow to render
  or get truncated by Colab's output limits — redirect to a file
  (`!./binary < input.txt > output.txt`, or pipe `n` via `echo n |
  ./binary > output.txt`) if you need the complete output for larger
  runs.

## License

This project is released under the **MIT License**. See the [LICENSE](LICENSE) file for details.
