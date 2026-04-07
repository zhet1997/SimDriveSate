# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository guidance carried from Cursor rules

- Respect the repo's explicit mode-switching preference from `.cursor/rules/mode-change.mdc`: do not move from exploration into planning or implementation unless the user clearly asks for that transition.
- Favor simple, readable, debuggable research code from `.cursor/rules/research-code.mdc`. Avoid over-engineering, broad compatibility layers, and speculative abstractions.
- Keep control flow shallow. If a function starts accumulating large `if/elif/else` trees, split it into smaller functions or use table-driven dispatch.
- Do not hide failures with broad `try/except`. Let errors surface unless handling a narrow, justified batch-processing or external-process case.
- Prefer explicit, typed parameters over passing large mutable config objects through unrelated layers.
- Keep notebooks reproducible: when editing tracked notebooks, prefer a scripted workflow and keep `.py` / `.ipynb` counterparts in sync as described in `.cursor/rules/ipynb.mdc`.

## Common commands

## Install

```bash
python -m pip install -e .
python -m pip install -e .[dev]
python -m pip install -e .[solver]
```

Evidence: `setup.py` defines the package plus `dev` and `solver` extras.

## Tests

The test suite is written with `unittest` classes under `tests/`.

```bash
python -m unittest
python -m unittest discover tests
```

Run a single test file:

```bash
python -m unittest tests.test_layout.test_seq_ls
```

Run a single test case or method:

```bash
python -m unittest tests.test_layout.test_seq_ls.TestSeqLS
python -m unittest tests.test_layout.test_seq_ls.TestSeqLS.test_rect_layout
```

Some test files also support direct execution:

```bash
python tests/test_layout/test_seq_ls.py
python tests/test_solver/test_temperature_solver.py
```

## Dataset generation and analysis entrypoints

Primary end-to-end generation script:

```bash
python scripts/dataset_generation.py --config configs/config_new.yaml
```

Common stage-specific runs:

```bash
python scripts/dataset_generation.py --config configs/config_new.yaml --only-layout
python scripts/dataset_generation.py --config configs/config_new.yaml --only-temperature
python scripts/dataset_generation.py --config configs/config_new.yaml --only-preprocess
python scripts/dataset_generation.py --config configs/config_new.yaml --only-visualize
```

Other commonly used workflows documented in `docs/README.md` and script CLIs:

```bash
python scripts/augment_dataset.py -i INPUT_DIR -o OUTPUT_DIR --n-coefficients 10
python scripts/analyze_dataset.py --dataset1 DATASET1 --dataset2 DATASET2 --output OUTPUT_DIR
python scripts/solve_from_definition.py sample_0001/sample_definition.json
python scripts/augment_h5_simple.py --input INPUT --output OUTPUT --config CONFIG --n_coefficients 10
```

## Lint / build status

There is no clearly configured repo-wide lint or formatter command in the current tree. I did not find `pyproject.toml`, `tox.ini`, `noxfile.py`, `.pre-commit-config.yaml`, `ruff`, `black`, `flake8`, or `mypy` configuration at the repo root.

## High-level architecture

SimDriveSate is a thermal-conduction dataset pipeline for 2D electronic layouts. The core workflow is:

1. generate a valid component/cooling layout
2. serialize the sample to canonical JSON
3. solve the temperature field with FEniCSx
4. postprocess into ML-ready arrays and visualizations
5. optionally augment or analyze the resulting dataset

The package is organized around that pipeline, with the real logic in `simdrivesate/*` and thin CLI wrappers in `scripts/*`.

### Canonical handoff artifact: `sample_definition.json`

The most important cross-module contract is `sample_definition.json`, defined by `simdrivesate/layout/sample_def.py`.

This file is the canonical sample description used across layout generation, standalone solving, postprocessing, and augmentation. A future change that alters sample semantics should be checked against every consumer of this format, not just the producer.

### `simdrivesate.layout`

Main files:
- `simdrivesate/layout/interfaces.py`
- `simdrivesate/layout/seq_ls.py`
- `simdrivesate/layout/sample_def.py`

This subsystem generates feasible 2D component layouts plus cooling-line geometry. The concrete layout engine is `SeqLS`, which places larger components first and uses mesh-aware occupancy constraints. Layout validity is coupled to grid / mesh resolution rather than being purely geometric, so layout changes can affect downstream solver behavior.

### `simdrivesate.data_generation`

Main files:
- `simdrivesate/data_generation/interfaces.py`
- `simdrivesate/data_generation/generator.py`

`DataGenerator` is the orchestration spine. It exposes a staged pipeline:
- layout generation
- temperature solving
- postprocessing

The CLI in `scripts/dataset_generation.py` maps directly onto those stages with `--only-layout`, `--only-temperature`, `--only-preprocess`, and `--only-visualize`. When debugging generation failures, treat these stages as independently runnable checkpoints.

### `simdrivesate.solver`

Main files:
- `simdrivesate/solver/interfaces.py`
- `simdrivesate/solver/fenicsx_solver.py`
- `simdrivesate/solver/temperature_solver.py`

This layer converts canonical sample definitions into PDE inputs, runs the FEniCSx solve, and interpolates FEM results back onto regular grids used by the dataset pipeline.

Important design detail: the solver can run independently from the generator if given only `sample_definition.json` via `scripts/solve_from_definition.py` or the helper in `temperature_solver.py`. That independence is intentional and is part of the repo's architecture.

Solver dependencies are optional at package import time; the top-level package uses guarded imports so non-solver workflows can still work without FEniCSx installed.

### `simdrivesate.utils`

Main files currently in active use include:
- `simdrivesate/utils/sample_io.py`
- `simdrivesate/utils/file_utils.py`
- `simdrivesate/utils/visualization.py`

This area holds shared sample I/O, helper loading logic, and visualization helpers used by the generator and scripts. Some docs mention utility modules such as dataset packaging or postprocessing helpers that are partially removed or in flux in the current tree, so treat utils APIs as an area under refactor and verify imports before extending them.

### `simdrivesate.augmentation`

Main files:
- `simdrivesate/augmentation/dimensional_analysis.py`
- `simdrivesate/augmentation/dimensional_transform.py`
- `simdrivesate/augmentation/batch_augmentation.py`
- `simdrivesate/augmentation/h5_augmentation.py`
- `simdrivesate/augmentation/validation.py`

Augmentation is physics-informed rather than image-only. It uses dimensional-analysis constraints to derive valid scaling transformations for existing samples.

There are two augmentation paths in the repo:
- folder-based sample augmentation using canonical sample directories
- H5-based augmentation driven by config files such as `configs/aug_config_simple.yaml`

A recurring pattern in this subsystem is compatibility handling for multiple historical config/sample schemas (`sample_definition.json`, older sample metadata, `thermal_conductivity` vs `material_kappa`, nested `solver_config`, etc.). If you modify this area, inspect all schema branches before simplifying anything.

### `simdrivesate.analysis`

Main files:
- `simdrivesate/analysis/tsne_analysis.py`
- `simdrivesate/analysis/visualizations.py`
- `simdrivesate/analysis/sample_analysis.py`

Analysis works on generated sample folders, typically by loading field arrays such as `temperature.npy`, flattening them, and comparing datasets with PCA/t-SNE and summary plots. It is downstream of generation/augmentation rather than part of the solver core.

### `simdrivesate.optimization`

There is an emerging optimization module plus related docs under `docs/optimization_module.md`. It appears to be adjacent to the main generation pipeline rather than the primary stable path, so inspect current callers before assuming it is fully integrated.

## Important repo-specific patterns

- `scripts/*` are mostly thin orchestration wrappers over package APIs. If behavior seems duplicated, the package implementation in `simdrivesate/*` is the real source of truth.
- `configs/*` contains multiple generations of YAML schemas. `DataGenerationConfig.from_yaml()` / `from_dict()` already absorb some schema migration logic, so config compatibility is handled in code, not only in docs.
- The project is in the middle of refactoring: docs and code do not always match perfectly, especially around packaging/postprocessing utilities and older script names such as `scripts/generate_data.py` referenced in `docs/README.md`. Verify the current script/module before editing based on docs alone.
- Geometry, source generation, and PDE discretization are tightly coupled by mesh assumptions. Changes to layout resolution or sample definitions can ripple into solver interpolation and downstream array shapes.
