# Contributing

This guide covers the development setup, code checks, CLI usage, and package layout for `fouri`, the Python package behind the 4i Pipeline.

## Development set-up

```bash
git clone https://github.com/PurvisLabTeam/fouri-pipeline
cd fouri-pipeline
uv sync
uv run pre-commit install
```

`uv sync` creates `.venv` with Python 3.12 and the package versions locked in `uv.lock`, with the development tools included. `uv run pre-commit install` installs the pre-commit and pre-push hooks and is run once per clone. `fouri` is installed in editable mode, so a change under `src/fouri/` applies at the next run of a step and at the next start of the app (`uv run fouri-pipeline`, or `uv run fouri-pipeline --browser` for a browser tab).

## Checks

```bash
uv run ruff check src tests
uv run ruff format src tests
uv run mypy
uvx pydoclint@0.12.0 src/fouri
uv run pytest -m 'not slow and not gpu'
```

- **ruff** lints (`check`) and formats (`format`) `src` and `tests` with the rule families in `pyproject.toml` (read more about rule families in [Ruff's Rule Docs](https://docs.astral.sh/ruff/rules/)).
- **mypy** checks `src/fouri` in strict mode. Calls into library functions without type information carry `# type: ignore[no-untyped-call]` comments. The libraries without type information are listed in the override in `pyproject.toml`.
- **pydoclint** checks each numpy-style docstring of `src/fouri` against the signature. Public modules, classes, and functions in `src/fouri` have numpy-style docstrings. One-line docstrings are accepted, and docstrings with a `Parameters` section must list every parameter with the type of the annotation. pydoclint runs through `uvx` in a separate environment, outside the project's environment: pydoclint's dependency `docstring-parser-fork` and the `docstring-parser` package required by napari's `magicgui` install the same `docstring_parser` module.
- **pytest** runs the tests in parallel (pytest-xdist) and prints no traceback by default; `--tb=short` prints one. The marker `slow` is set on tests that import torch, Cellpose, PHATE or UMAP (`uv run pytest -m slow`), and `gpu` for tests that require a CUDA GPU. `uv run pytest -n 0` runs the tests serially, as in CI.

## Hooks

`.pre-commit-config.yaml` defines the hooks installed by `uv run pre-commit install`.

- Before each commit: `ruff check --fix`, then `ruff format`, on the staged Python files under `src/` and `tests/`; `mypy` on all of `src/fouri` when a Python file under `src/` is staged; `pydoclint` on the staged Python files under `src/`.
- Before each push: `pytest -m "not slow and not gpu"`.

If a hook fixes or reformats the file the commit fails and leaves the change unstaged in the working tree. To commit with the changes, stage the edits and commit again. Each hook except pydoclint runs via `uv run --no-sync`, with the tool versions installed from `uv.lock`; pydoclint runs via `uvx`, at the version given in `.pre-commit-config.yaml`.

## The Checks workflow, coverage and Codecov

`.github/workflows/checks.yml` (the workflow `Checks`) runs on every pull request and on every push to `main`, on Ubuntu, Windows and macOS. Each job runs:

```bash
uv sync --locked
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uvx pydoclint@0.12.0 src/fouri
uv run pytest -m "not gpu" -n 0 --tb=short
```

`uv sync --locked` fails when `uv.lock` does not match `pyproject.toml`. `ruff format --check` reports each unformatted file without changing the files. The test command includes the slow tests and runs the tests serially; the `gpu` tests do not run in CI.

On Ubuntu the test command also measures the statement coverage of `fouri` (pytest-cov, `--cov=fouri`). The coverage table is printed in the log and appended to the job summary, and the XML report is uploaded to Codecov. No minimum coverage is set. `.github/codecov.yml` sets the color range of the Codecov badge: red below 60 %, green from 80 %. The same table is printed locally by:

```bash
uv run pytest -m 'not slow and not gpu' --cov=fouri
```

## Tests

The tests are pytest under `tests/`. The tests focus on bugs that would miscount or lead to incorrect data, especially without an error. Other behaviors are verified manually. The tests run on a synthetic three-well experiment: `tests/builders.py` writes the output files of each step, and `tests/conftest.py` provides the fixture.

The napari tests (`tests/test_viewers.py`) open a hidden napari viewer on Qt's offscreen platform, with napari's OpenGL queries replaced by fixed values; the tests require neither an OpenGL context nor a display. Under PyQt6 an exception escaping a Qt callback aborts the test process, and such a test calls the editor's handler directly.

Coverage (`[tool.coverage.run]` in `pyproject.toml`) excludes the modules without logic. Those modules are verified manually in the app and in the editors:

- `src/fouri/app/pages/`, the app's pages;
- `src/fouri/viewers/`, the napari editors;
- `src/fouri/app/__init__.py`, `figures.py`, `plate.py`, `dialogs.py`, `theme.py`, `shell.py`, `editors.py` and `state.py`, the app's support modules;
- `src/fouri/app/batch_figures.py`, `gate_figures.py` and `embedding_figures.py`, and `src/fouri/plots.py`, the figure modules.

Coverage counts only the code run by the test process: code run in a worker process started by `fouri.parallel`, or in a step started as a separate program, is reported as not covered.

## Command line

Each step runs as a separate program, as the app starts each step:

```bash
uv run python -m fouri.run --help
uv run python -m fouri.run measure --config experiment.json --wells B02 --settings '{"overwrite": true}'
uv run python -m fouri.run measure --config experiment.json --wells B02 --settings-file measure.yaml ring_width=8
```

| Name        | Step               |
|-------------|--------------------|
| `convert`   | Convert images     |
| `segment`   | Segment nuclei     |
| `align`     | Align rounds       |
| `artifacts` | Find artifacts     |
| `measure`   | Measure cells      |
| `table`     | Build cell table   |
| `batch`     | Batch effects      |
| `embedding` | Embedding          |
| `export`    | Export             |
| `finetune`  | Fine-tune Cellpose |

- `--config` is the experiment's `experiment.json`.
- `--wells` lists the wells of a per-well step; every well is processed when the option is omitted.
- `--settings` takes the step's settings as a JSON object, and `--settings-file` as a YAML or JSON file; giving both results in an error.
- Each `key=value` argument replaces one setting, the value read as YAML (`8`, `true`, `[B02, B09]`).
- A setting absent from the step's settings, a missing required setting, or a value of the wrong type result in an error before the step starts.

The exit code is 0 for a successful completion of a step, 1 for a failure, 3 for a manually stopped step and 2 for an invalid argument. Each run adds a started line and an ended line, with the settings used, to `run_record.jsonl` in the results directory.

`reconvert` lists the wells whose converted rounds changed in `info_exp.csv`, each with the changed rounds and the outputs deleted by a reconversion:

```bash
uv run python -m fouri.run reconvert --config experiment.json --wells B02 --dry-run
uv run python -m fouri.run reconvert --config experiment.json --wells B02 --force
```

`--dry-run` lists and exits with code 0. `--force` deletes the outputs listed, runs Convert images on those wells, recorded in the run record, and exits with the step's code. With neither option the command lists and exits with code 2, without deleting any files. With no changed well the command exits with code 0 and runs no step.

Each napari editor (`segmentation`, `alignment` or `artifacts`) also opens as a separate program:

```bash
uv run python -m fouri.viewers --help
uv run python -m fouri.viewers alignment --config experiment.json --well B02 --round R2
```

`--round` is optional. The exit code is 0 once the window is closed, 2 for an unknown editor or a well absent from the experiment, and 1 when the editor cannot be opened (no `experiment.json`, or a well whose files cannot be loaded).

## The package

| Path                                                        | Contents                                              |
|-------------------------------------------------------------|-------------------------------------------------------|
| `src/fouri/preprocess.py`                                   | Convert images                                        |
| `src/fouri/segment.py`                                      | Segment nuclei                                        |
| `src/fouri/align.py`                                        | Align rounds and the hand alignment                   |
| `src/fouri/artifacts.py`                                    | Find artifacts and the growth of painted artifacts    |
| `src/fouri/measure.py`, `rings.py`                          | Measure cells and the cytoplasmic rings               |
| `src/fouri/features.py`, `filters.py`, `labels.py`, `adata.py` | Build cell table                                   |
| `src/fouri/batch.py`                                        | Batch effects                                         |
| `src/fouri/embedding.py`, `embedding_setup.py`              | Embedding                                             |
| `src/fouri/export.py`                                       | Export                                                |
| `src/fouri/finetune.py`, `models.py`                        | Fine-tune Cellpose and the kept models                |
| `src/fouri/run.py`, `status.py`                             | the command line and the state of each step           |
| `src/fouri/config.py`, `io.py`, `metadata.py`               | `experiment.json`, file names and file access, well metadata |
| `src/fouri/report.py`, `parallel.py`, `plots.py`, `stats.py` | messages and progress bars, worker processes, figures, statistics |
| `src/fouri/app/`                                            | the NiceGUI app, one module per page in `app/pages/`  |
| `src/fouri/viewers/`                                        | the napari editors                                    |

- Steps exchange data only through files in the results directory. File names and paths for writing and reading are defined in `fouri/io.py`.
- Every output of a step is written through `io.atomic_write`: the file is written under the name plus `.partial` and renamed when the write ends without error. A stopped run does not leave a completed file.
- Messages and progress bars are emitted through `fouri.report` (`say`, `say_skipped`, `progress`). The app reads the messages and bars from a file.
- Work in parallel is run through `fouri.parallel.parallel_map`, in spawned processes on every system. A failed item does not stop the other items; `check_results` reports the failures after the finished results are saved.
- Torch, Cellpose, PHATE and UMAP are imported inside the functions using each library, and the import of `fouri` stays fast. `nicegui` is imported only inside `fouri/app/`, and napari only inside `fouri/viewers/`. No other module of `fouri` imports either package.
