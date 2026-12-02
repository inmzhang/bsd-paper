# Bayesian sector decoupling

Code, circuits, and simulation data for *Fast and Accurate Correlated Decoding of Quantum Error-Correcting Codes*. [Read the manuscript](paper/main.pdf).

A circuit error can trigger checks in both stabilizer sectors. Bayesian sector decoupling (BSD) uses the opposite-sector syndrome as evidence about such errors. It runs bounded, damped belief propagation on a compressed witness graph. A closed-form extrinsic update conditions each cross-sector bridge on that evidence and folds the result into the primary error priors. The primary decoder uses those priors for one shot on its original graph.

```text
bsd/       Rust engine, Python package, and unit tests
vendor/    Pinned upstream revisions and four in-place update patches
circuits/  Stim circuits, loaders, generators, and SHA-256 manifest
data/      Merged accuracy and runtime measurements
scripts/   Local benchmarks, figure scripts, and benchmark reduction check
paper/     Manuscript source, bibliography, figures, and compiled paper
```

## Install and test

Use a recent Linux distribution such as Ubuntu 22.04 or later, or macOS. Install Git, uv, Cargo, a C++20 compiler, and Boost headers. On macOS, install the Xcode command line tools and `brew install boost`. On Debian or Ubuntu, the compiler and headers are available through `build-essential` and `libboost-dev`. The setup script downloads pinned decoder sources and installs CMake and Ninja.

```sh
git clone https://github.com/inmzhang/bsd-paper.git
cd bsd-paper
uv venv --python 3.12 /tmp/test-bsd-paper-venv
source /tmp/test-bsd-paper-venv/bin/activate
bash scripts/setup_env.sh
python vendor/verify_hooks.py
python -m pytest bsd/tests
python circuits/verify.py
```

PyMatching, Chromobius, Tesseract, and Relay-BP receive per-shot updates on persistent graphs. BP+OSD uses its native update interface. For a fresh environment with upstream packages and the portable fallback paths, use `bash scripts/setup_env.sh --upstream`. See the [patch descriptions](vendor/README.md) and [BSD Python example](bsd/README.md).

## Run a local benchmark

The smoke test exercises all five primary decoders, BeliefMatching, BSD-Erasure, and BSD-2P. Set the shot count and seed for longer runs. Circuit names and physical error rates appear in the [manifest](circuits/manifest.json).

```sh
python scripts/benchmark.py --smoke
python scripts/benchmark.py --circuit color_d7 --decoder bsd_tesseract --p 0.002 --shots 1000 --seed 42
python scripts/benchmark_2p.py --distance 5 --p 0.002 --shots 100
```

To repeat a main-paper grid at its recorded shot counts, run `python scripts/benchmark.py --paper-grid accuracy` or `python scripts/benchmark.py --paper-grid runtime`. Add `--shots 16` for a short check of each cell. Full accuracy grids include rare logical errors and can take substantial CPU time.

The local runner samples detector and observable bits, predicts the logical word, and reports error counts, decoder status, and warm per-shot runtime. Runtime excludes circuit preparation and offline decoder setup. Published runtime measurements used an AMD EPYC 9755 core. The paired runner evaluates both Tesseract passes on the same shots.

## Reproduce the figures and benchmark reductions

Figure 1 is a schematic. Figures 2 through 5 use `data/merged_stats.json`. Figure 6 combines the paired measurements in `data/bsd2p_merged.json` with the full Tesseract baseline. Figure 7 uses `data/spatial_hadamard_all_flag.json`. The figure scripts write directly to `paper`.

```sh
python scripts/fig1_framework.py
python scripts/plot_main_figures.py
python scripts/plot_fig6_bsd2p.py
python scripts/plot_figB1_spatial_hadamard.py
python scripts/verify_table.py
```

The reduction check computes the per-round logical error rate from each block error count and shot count. It divides the primary decoder rate by the BSD rate and checks the rounded result against the values reported in the results text.

## Compile the paper

Install Tectonic and run the following from the repository root. Tectonic downloads the required TeX packages on its first run.

```sh
cd paper
tectonic main.tex
```

The output is `paper/main.pdf`. TeX Live users can run `latexmk -pdf main.tex` in the same directory.

## Citation

When using BSD, please cite our [paper](https://arxiv.org/abs/2612.01694):

```bibtex
@misc{zhang2026bsd,
  title = {Fast and Accurate Correlated Decoding of Quantum Error-Correcting Codes},
  author = {Zhang, Yiming and Li, Riling and Liu, Ke},
  year = {2026},
  eprint = {2612.01694},
  archivePrefix = {arXiv},
  primaryClass = {quant-ph},
  url = {https://arxiv.org/abs/2612.01694}
}
```
