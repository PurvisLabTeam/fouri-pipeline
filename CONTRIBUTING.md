# Contributing

This guide covers the development setup, code checks, and package layout for `fouri`, the Python package behind the 4i Pipeline.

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
uv run python -m fouri.step_settings --check
uv run pytest -m 'not slow and not gpu'
```

- **ruff** lints (`check`) and formats (`format`) `src` and `tests` with the rule families in `pyproject.toml` (read more about rule families in [Ruff's Rule Docs](https://docs.astral.sh/ruff/rules/)).
- **mypy** checks `src/fouri` in strict mode. Calls into library functions without type information carry `# type: ignore[no-untyped-call]` comments. The libraries without type information are listed in the override in `pyproject.toml`.
- **pydoclint** checks each numpy-style docstring of `src/fouri` against the signature. Public modules, classes, and functions in `src/fouri` have numpy-style docstrings. One-line docstrings are accepted, and docstrings with a `Parameters` section must list every parameter with the type of the annotation. pydoclint runs through `uvx` in a separate environment, outside the project's environment: pydoclint's dependency `docstring-parser-fork` and the `docstring-parser` package required by napari's `magicgui` install the same `docstring_parser` module.
- **step_settings** compares `docs/reference/step-settings.md` with the page `uv run python -m fouri.step_settings` writes from the step functions' signatures and the entries of `SETTING_DOCS` in `src/fouri/step_settings.py`. `--check` exits 1, writing no file, when the page differs or a step function's parameter has no entry. After adding or changing a step function's parameter or an entry, run `uv run python -m fouri.step_settings` and commit the page; the page is never edited by hand.
- **pytest** runs the tests in parallel (pytest-xdist) and prints no traceback by default; `--tb=short` prints one. The marker `slow` is set on tests that import torch, Cellpose, PHATE or UMAP (`uv run pytest -m slow`), and `gpu` for tests that require a CUDA GPU. `uv run pytest -n 0` runs the tests serially, as in CI.

## Hooks

`.pre-commit-config.yaml` defines the hooks installed by `uv run pre-commit install`.

- Before each commit: `ruff check --fix`, then `ruff format`, on the staged Python files under `src/` and `tests/`; `mypy` on all of `src/fouri` when a Python file under `src/` is staged; `pydoclint` on the staged Python files under `src/`.
- Before each push: `pytest -m "not slow and not gpu"`.

If a hook fixes or reformats the file the commit fails and leaves the change unstaged in the working tree. To commit with the changes, stage the edits and commit again. Each hook except pydoclint runs via `uv run --no-sync`, with the tool versions installed from `uv.lock`; pydoclint runs via `uvx`, at the version given in `.pre-commit-config.yaml`.

## The Checks workflow, coverage and Codecov

`.github/workflows/checks.yml` (the workflow `Checks`) runs on every pull request, on every push to `main`, every Monday at 07:00 UTC, and when started by hand from the repository's Actions tab, on Ubuntu, Windows and macOS. GitHub disables a public repository's scheduled runs after 60 days without activity; Enable workflow, on the workflow's page in the Actions tab, turns them on again. Each job runs:

```bash
uv sync --locked
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uvx pydoclint@0.12.0 src/fouri
uv run python -m fouri.step_settings --check
uv run pytest -m "not gpu" -n 0 --tb=short
```

`uv sync --locked` fails when `uv.lock` does not match `pyproject.toml`. The step settings check runs on Ubuntu only and fails the job when `docs/reference/step-settings.md` is not the page the generator writes. The test `tests/test_step_settings.py` runs the same check on every system and in the pre-push hook. `ruff format --check` reports each unformatted file without changing the files. The test command includes the slow tests and runs the tests serially; the `gpu` tests do not run in CI.

`.github/workflows/rerun.yml` (the workflow `Re-run jobs with no runner`) runs after a Checks run fails on its first or second attempt. When none of the jobs that did not pass was assigned a runner (each such job's annotation reads `The job was not acquired by Runner of type hosted even after multiple attempts`, most often on macOS), the workflow re-runs the failed jobs. A job that ran and failed is not re-run. A third attempt is started by hand, from the run's page on GitHub or with `gh run rerun <run id> --failed`.

On Ubuntu the test command also measures the statement coverage of `fouri` (pytest-cov, `--cov=fouri`). The coverage table is printed in the log and appended to the job summary, and the XML report is uploaded to Codecov. No minimum coverage is set. `.github/codecov.yml` sets the color range of the Codecov badge: red below 60 %, green from 80 %. The same table is printed locally by:

```bash
uv run pytest -m 'not slow and not gpu' --cov=fouri
```

## Tests

The tests are pytest under `tests/`. The tests focus on bugs that would miscount or lead to incorrect data, especially without an error. Other behaviors are verified manually. The tests run on a synthetic three-well experiment: `tests/builders.py` writes the output files of each step, and `tests/conftest.py` provides the fixture.

The napari tests (`tests/test_viewers.py`) open a hidden napari viewer on Qt's offscreen platform, with napari's OpenGL queries replaced by fixed values; the tests require neither an OpenGL context nor a display. Under PyQt6 an exception escaping a Qt callback aborts the test process, and such a test calls the editor's handler directly.

Coverage (`[tool.coverage.run]` in `pyproject.toml`) excludes the modules without logic and the system-dependent modules. Those modules are verified manually in the app and in the editors:

- `src/fouri/app/pages/`, the app's pages;
- `src/fouri/viewers/`, the napari editors;
- `src/fouri/app/__init__.py`, `figures.py`, `plate.py`, `dialogs.py`, `theme.py`, `shell.py`, `editors.py` and `state.py`, the app's support modules;
- `src/fouri/app/batch_figures.py`, `gate_figures.py` and `embedding_figures.py`, and `src/fouri/plots.py`, the figure modules;
- `src/fouri/app/shortcuts.py`, the shortcuts written on Windows, Linux and macOS, and `src/fouri/app/gpu.py`, the GPU check run in a separate process.

Coverage counts only the code run by the test process: code run in a worker process started by `fouri.parallel`, or in a step started as a separate program, is reported as not covered.

## Releases

A lab member's copy follows releases: tags of the form `vMAJOR.MINOR.PATCH` on `main`. `uv run fouri-update` checks out the newest such tag at `origin` and runs `uv sync --locked`; a tag of another form (`v1.1.0-rc1`) is never chosen, and a clone already at the newest release, or at a newer one, is left as it is. The app checks for a newer release at start only in a copy checked out at a release tag; a clone on `main` or on a branch is never offered an update. In a development clone, `uv run fouri-update` leaves the clone on a detached HEAD at the release tag; `git switch main` returns the clone to `main`.

`src/fouri/update.py` imports only the Python standard library. `fouri-update` copies the module to a new temporary directory and runs the copy with the base Python interpreter of the environment in isolated mode (`-I`), and no file of `.venv` is in use while `uv sync` replaces the environment.

To publish a release:

1. On a branch, raise `version` in `pyproject.toml`, run `uv lock` to write the new version to `uv.lock`, and merge the branch by a pull request.
2. Tag the merge commit on `main` with the new version and push the tag: `git tag v1.1.0 <merge commit>`, then `git push origin v1.1.0`.
3. Publish the release on GitHub from the tag, with its release notes.

## Issues

`.github/ISSUE_TEMPLATE/` holds the two issue forms lab members fill in, `bug_report.yml` (labeled `bug`) and `feature_request.yml` (labeled `enhancement`); `config.yml` turns blank issues off and links the tutorial. A page added to the app is added to both forms' lists of pages.

## Command line

The steps and the napari editors run from a command line as given in the tutorial's [command-line page](docs/7-command-line.md).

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
| `src/fouri/update.py`                                       | the update command, `fouri-update`                    |
| `src/fouri/step_settings.py`                                | each step's settings: the Run page's tooltips, a step's `--help` and `docs/reference/step-settings.md` |
| `src/fouri/config.py`, `io.py`, `metadata.py`               | `experiment.json`, file names and file access, well metadata |
| `src/fouri/report.py`, `parallel.py`, `plots.py`, `stats.py` | messages and progress bars, worker processes, figures, statistics |
| `src/fouri/app/`                                            | the NiceGUI app, one module per page in `app/pages/`  |
| `src/fouri/viewers/`                                        | the napari editors                                    |

- Steps exchange data only through files in the results directory. File names and paths for writing and reading are defined in `fouri/io.py`.
- Every output of a step is written through `io.atomic_write`: the file is written under the name plus `.partial` and renamed when the write ends without error. A stopped run does not leave a completed file.
- Messages and progress bars are emitted through `fouri.report` (`say`, `say_skipped`, `progress`). The app reads the messages and bars from a file.
- Work in parallel is run through `fouri.parallel.parallel_map`, in spawned processes on every system. A failed item does not stop the other items; `check_results` reports the failures after the finished results are saved.
- Torch, Cellpose, PHATE and UMAP are imported inside the functions using each library, and the import of `fouri` stays fast. `nicegui` is imported only inside `fouri/app/`, and napari only inside `fouri/viewers/`. No other module of `fouri` imports either package.
