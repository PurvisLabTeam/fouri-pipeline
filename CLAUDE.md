# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

The Purvis lab 4i image-analysis pipeline: stitched ND2 images from the Photon microscope → per-cell feature
tables → AnnData → embeddings. Lab members run the pipeline from the app (`fouri-pipeline`) or as programs, one
step each (`python -m fouri.run`). The code is the `fouri` package, `src/fouri/`.

Further guidance is read on demand: a subdirectory's `CLAUDE.md` when a file under that directory is read, a
file in `.claude/rules/` when a file matching its `paths` list is read.

- `src/fouri/app/CLAUDE.md`: lab install, update, `fouri-shortcuts`, the icons, the Experiment page
- `src/fouri/viewers/CLAUDE.md`: the napari editors
- `.claude/rules/skip-rules.md`: each step's skip and refuse rules, `fouri.status`
- `.claude/rules/filters-labels.md`: the saved filter and label rules, Build cell table's filters and labels,
  the threshold helpers
- `.claude/rules/embeddings.md`: subsampling, feature ranking, PHATE and UMAP runs, embedding keys, the
  `app.embedding` format
- `.claude/rules/adata.md`: what `build_adata` writes to `.obs`, `.X`, `.var` and `.uns`
- `.claude/rules/batch-effects.md`: Batch effects (`fouri.batch`): the batch metrics, the ComBat correction, the
  log transform, the recomputed derived features, the warnings and refusals, `layers["combat"]` and
  `.uns["batch_effects"]`

## Commands

```bash
uv sync                        # create/update .venv (Python 3.12, locked by uv.lock)
uv run ruff check src tests    # lint src/fouri and the tests
uv run ruff format src tests   # format them
uv run mypy                    # type-check src/fouri
uvx pydoclint@0.12.0 src/fouri # check the docstrings of src/fouri against the signatures, outside .venv
uv run pytest -m 'not slow and not gpu'  # the quick tests; -m slow for the ones importing torch or UMAP
uv run pre-commit install      # once per clone: install the commit and push hooks of .pre-commit-config.yaml

# run one step as its own program, as the app does (steps: convert segment align artifacts measure table batch embedding export finetune)
uv run python -m fouri.run measure --config ~/data/4i_local_test/experiment.json --wells B02 --settings '{"overwrite": true}'
# the same with the settings in a YAML or JSON file, and one setting replaced on the command line
uv run python -m fouri.run measure --config experiment.json --wells B02 --settings-file measure.yaml ring_width=8
# list the outputs of the wells whose rounds changed in info_exp.csv; --force deletes them and converts the wells again
uv run python -m fouri.run reconvert --config experiment.json --wells B02 --dry-run
uv run python -m fouri.run reconvert --config experiment.json --wells B02 --force
# start an experiment as New experiment does: experiment.json and, when missing, info_exp.csv from the ND2 files
uv run python -m fouri.run new --config ~/data/new_exp --data ~/data/4i_baseline/data --metadata well_metadata.csv
# print each well's state in each step and the states of the outputs, as the Status page shows them
uv run python -m fouri.run status --config ~/data/4i_local_test/experiment.json --wells B02
# list the kept fine-tuned models; --delete NAME deletes one, with no question
uv run python -m fouri.run models
# a step's settings after the usual help
uv run python -m fouri.run measure --help
# write docs/reference/step-settings.md from the step functions' signatures; --check exits 1 when the page is stale
uv run python -m fouri.step_settings
# check out the newest release tag at origin and sync the environment, in a separate process (never in a development clone)
uv run fouri-update
```

`--settings` takes a step's settings as a JSON object and `--settings-file` as a YAML or JSON file; giving both is
refused. Each `key=value` argument in any position, a `--wells` value holding `=` included, replaces one setting,
with the value read as YAML (`8`, `true`, `[B02, B09]`), and the run record holds the merged settings. The Embedding
step given no `runs` makes the runs of the experiment's saved set-up (`app.embedding`) or, with none saved, of the
default set-up (every feature, every sample), as the Run page does, each setting given replacing the set-up's; with
neither a saved set-up nor a cell table the step is refused. `--settings` that is not a JSON object is refused with
exit code 2. `fouri.run.check_settings` refuses,
before the started line, a setting the step does not take, a required setting missing, and a value whose type differs
from the default's: a `true`/`false` default takes only `true` or `false`, a whole-number default a whole number, a
decimal default a whole or decimal number, a text default (a `StrEnum` included) any text, a tuple default a list; a
setting defaulting to `None`, or with no default, takes any value.

`reconvert` lists each changed well among `--wells` (every well when left out) with its changed rounds and the
outputs a reconversion deletes. `--dry-run` exits 0; with neither option the command deletes no file and exits 2;
`--force` runs Convert images through `run_step` with `reconvert_changed` true on those wells, so the run record holds
the run, and exits with the step's code.

`new` (`fouri.run.new_experiment`) takes `--config` (the results directory, or its experiment.json; the directory may
not exist), `--data` and `--info`, read as the New experiment dialog's boxes (empty for the results directory's own
`data` and `info_exp.csv`, a relative path read against the results directory), and an optional `--metadata` CSV. It
refuses, with exit code 2 and before writing any file, what `fouri.experiment_setup.new_config` refuses, a metadata
CSV that cannot be read (`Can't import: <reason>`), one Import CSV refuses (`experiment_setup.import_refusal`: a
column named as one the cell pages use, a sample ID other than a whole number above 0) and one `check_metadata` finds
an error in, and a failed read of the ND2 files or a failed write (`Not created: <reason>`). `--metadata` replaces the
CSV's columns for the wells it lists, as Import CSV does (`experiment_setup.imported_rows`), every other well with ND2
files kept at `sample_ID` 1, and the sample IDs are filled by `fill_sample_ids` against the new config's conditions,
all blank (`conditions_in`); `check_metadata`'s errors and warnings are printed one per line. It then creates the
directory, writes experiment.json with `save_config` and, when no file exists at `exp.info_file`, `info_exp.csv`
from `rounds_from_nd2`, prints a line per file written and exits 0. It writes no run record line.

`status` (`fouri.run.print_status`) takes `--config` and an optional `--wells` and prints a line naming the experiment
by its `experiment_key`, or by its directory's name when the key is empty, with the count of the wells shown; a table of
each chosen well's state in each per-well step as `fouri.status.step_status` gives it (`partial 4/6` with the rounds
done of the total); a line under the table per blocked state, `C02, Convert images: <note>.`; then the states of Build
cell table, Batch effects and Embedding, each with its note when there is one. An experiment, well or output that cannot
be read (an `OSError`, `ValueError` or `KeyError`) prints `Can't show the status: <reason>` and exits 2. `models`
(`fouri.run.manage_models`) lists the kept models newest first, each as its shown name with its directory name in
brackets, then `Not readable, left out: <names>` when any; `--delete NAME` deletes one through
`fouri.models.delete_model` with no question asked, exiting 2 with the refusal for a name `delete_model` refuses and 1
with `Not deleted: <reason>` when the deletion fails. Neither command writes a run record line. A step's name followed
by `--help` prints the usual help, then `<step> settings:` and a line per setting
(`fouri.step_settings.settings_help`).

`fouri-update` (`fouri.update:main`, a `[project.scripts]` console command; `fouri/update.py` imports only the standard
library and prints with `print` and `flush=True`, exempt from ruff's T20 in `pyproject.toml`) prints `The update runs in
a separate process; its progress follows.`, then `start_update` copies `fouri/update.py` to a new temporary directory,
left in place, and starts the copy with the base Python (`getattr(sys, "_base_executable", sys.executable)`, the
`python.exe` beside it on Windows) in isolated mode with `--run --clone <clone>`; the command exits 0, or 1 with `Update
not started: <reason>.` when the copy does not start. The copy (`run_update`) waits for the process `--wait-for` names to
end; refuses with exit 2, changing nothing, a clone where `git status --porcelain --untracked-files=no` lists a file;
looks for `uv` on `PATH`, else in `~/.local/bin`, exiting 1 without one; reads the newest `vMAJOR.MINOR.PATCH` tag from
`git ls-remote --tags origin` (`newest_release`), exiting 1 with none or on a git failure; exits 0 when the clone's
release (`installed_release`, `git describe --tags --exact-match HEAD`) is that tag or a newer one; otherwise runs `git
fetch --tags origin`, `git checkout --quiet <tag>` and `uv sync --locked`, and when one fails checks out the commit
recorded before the fetch, runs `uv sync --locked` again and exits 1. Given `--report`, the copy writes the outcome file
(`outcome` one of `updated`, `current`, `refused` or `failed`, with `from`, `to` and `error`); given `--reopen`, the copy
starts the clone's launcher at the end, whatever the outcome. Every git call captures its output, reads its input from
`DEVNULL`, sets `GIT_TERMINAL_PROMPT` to `0` and passes `CREATE_NO_WINDOW` on Windows; `git ls-remote` and `git
describe` time out after `GIT_TIMEOUT` (30 s). Started by the app (`report` given), the copy runs in a console window of
its own on Windows and writes its output to `update.log` beside the outcome file on Linux and macOS, replaced at each
update. `fouri-update` run in a development clone checks the clone out at the release tag.

`fouri/step_settings.py`, which imports no NiceGUI, holds `SettingDoc` and `SETTING_DOCS`: an entry for every parameter
of every step function but the experiment, the PHATE and UMAP settings inside Embedding's `runs` excepted, giving the
setting's effect in general terms, in one sentence ending with its default (on the Run page, the tooltip of an info
icon beside the setting, Overwrite included),
`see` (pairs of link text and address, for a setting passed to another package: the effect then names the package's
parameter, `Passed to Cellpose as flow_threshold.`), and `default` and `takes`, the words replacing those read from
the signature (a parameter defaulting to None or with no default; Embedding's set-up settings, the saved set-up's).
`WORKERS_TOOLTIP` is the tooltip of the Run page's Parallel processes box, and each `n_workers` entry ends with
`Default Automatic, chosen from this PC's cores and free memory.` `python -m fouri.step_settings` writes
`docs/reference/step-settings.md`, a table per step in run order with each setting's default and the values it takes
read from the step function's signature by `check_settings`' rules (an empty tuple's default `none`); `--check` exits 1,
writing no file, when the page differs from what it would write or a step function's parameter has no entry. A
parameter added to a step function needs an entry, and the page written again.

`.github/workflows/checks.yml`, the workflow `Checks`, runs on every pull request, every push to `main`, every Monday
at 07:00 UTC (`schedule`) and when started by hand (`workflow_dispatch`), on Ubuntu,
Windows and macOS with `fail-fast` off and uv's cache off: `uv sync --locked`, `uv run ruff check src tests`,
`uv run ruff format --check src tests`, `uv run mypy`, `uvx pydoclint@0.12.0 src/fouri` and
`uv run pytest -m "not gpu" -n 0 --tb=short`. On Ubuntu only, a step before `uv sync --locked` installs `libgl1`,
`libegl1`, `libxkbcommon-x11-0` and `libdbus-1-3` with `apt-get`, for Qt; a step after pydoclint runs
`uv run python -m fouri.step_settings --check`, failing the job on a stale step settings page; the test step adds `--cov=fouri` with a
terminal report, a Markdown report appended to the job summary and `coverage.xml`; and a last step uploads
`coverage.xml` to Codecov with `codecov/codecov-action@v7` and the `CODECOV_TOKEN` secret, a failed upload not failing
the job. No coverage minimum is set; `.github/codecov.yml` sets the Codecov badge's color range, red below 60 % and
green from 80 %. `[tool.coverage.run]` in `pyproject.toml` names `fouri` as the source and omits
the app's pages, the napari editors, the app's support and figure modules and `plots.py`; code run in a spawned worker
or in a step started as a separate program counts as not covered.

`.github/workflows/rerun.yml`, the workflow `Re-run jobs with no runner`, starts on Ubuntu when a Checks run ends in
failure on its first or second attempt. When every job of that attempt that did not pass carries GitHub's annotation
`The job was not acquired by Runner of type hosted even after multiple attempts` (no runner assigned within GitHub's
15 minutes, most often on macOS), the workflow re-runs the run's failed jobs with `gh run rerun --failed`; when any of
those jobs ran and failed, no job is re-run. A third attempt is started only by hand. GitHub starts a `workflow_run`
workflow only from the copy on `main`: a change to `rerun.yml` takes effect once merged.

`.github/ISSUE_TEMPLATE/` holds the issue forms `bug_report.yml` (label `bug`) and `feature_request.yml` (label
`enhancement`), each listing the app's pages in a dropdown, and `config.yml`, which turns blank issues off and links
`docs/`; a page added to the app is added to both lists.

`.pre-commit-config.yaml` defines two git hooks, installed by `uv run pre-commit install` once per clone; a lab
member's clone, never set up with that command, has no hooks. Before each commit, `ruff check --fix` and then
`ruff format` run on the staged Python files under `src/` and `tests/`, `mypy`, given no file names, runs when a
Python file under `src/` is staged, and `pydoclint` runs on the staged Python files under `src/`. Before each push, `pytest -m "not slow and not gpu"` runs. A hook fixing or
reformatting a file stops the commit and leaves the change unstaged in the working tree, to be reviewed, staged and
committed again; no hook stages a file. Each hook except pydoclint calls `uv run --no-sync`, so ruff, mypy and pytest are
the versions installed from `uv.lock`; pydoclint runs through `uvx` at the version pinned in the hook and the workflow
(0.12.0), in a separate environment and absent from the dev group: pydoclint's dependency `docstring-parser-fork`
and magicgui's `docstring-parser` install the same `docstring_parser` module, the one installed last breaking the
other. No hook changes the environment or `uv.lock`. While the hooks run, pre-commit
sets every unstaged edit to a tracked file aside and restores the edits afterwards, so commits, pushes and hand runs
of the hooks are made only while other sessions working in the same tree wait at a commit point; mypy and the tests
also read untracked files of the working tree.

Tests are pytest under `tests/`, on a made-up three-well experiment (`tests/builders.py` writes what each
step would have, `tests/conftest.py` the fixture); they cover only mistakes that would lose or miscount data
without anyone noticing. `slow` marks a test that imports torch, Cellpose, PHATE or UMAP, `gpu` one that
needs a CUDA GPU. The napari tests (`tests/test_viewers.py`) open a hidden napari viewer on Qt's offscreen
platform. Their fixture replaces napari's OpenGL queries (`get_max_texture_sizes`, `get_gl_extensions`) with fixed
values and vispy's command flush (`GLContext.flush_commands`) with one issuing no OpenGL call; the tests need no OpenGL context and no display. Under PyQt6 an exception escaping a Qt
callback aborts the test process, so such a test calls the editor's handler directly. ruff and mypy are configured in `pyproject.toml`: ruff uses foursight's rule
families, the missing-docstring rules D100 to D106 applied to `src/fouri`, D107 ignored and `tests/` exempt from
D100 to D106; mypy checks `src/fouri` in strict mode, a call into a
library function without type information carrying `# type: ignore[no-untyped-call]`, and skips the libraries named
in the override in `pyproject.toml`, which ship no type information. `fouri` is installed editable, so changes under
`src/fouri/` apply at the next step run, each step running as its own program, and at the next start of the app.

Segment nuclei needs a CUDA GPU: it raises if Cellpose can't use one, unless its `allow_cpu` setting is `True`.
Hand alignment, and the check of Align rounds' transforms, are done in the alignment viewer
(`fouri.viewers.AlignmentViewer`).

## experiment.json drives every step

Every step opens the experiment with `load_config`; every folder and the well list are read from the
`fouri.config.Experiment` it returns.
The app's Experiment page starts an experiment and saves, each with its own Save, its paths and anchor round,
the details, the wells with their metadata and condition columns, and the derived features; each Save writes
the file through `save_config`, which copies the previous version to `experiment.json.bak` and writes the new one
through `io.atomic_write`; each Save writes only its own keys, every other key as it was.
The page's rules are in `src/fouri/app/CLAUDE.md`.

- `base_dir` is `mac_base_dir` on non-Windows if set, else `base_dir`, else the folder holding the config.
- Folder names are `DEFAULT_PATHS` in `config.py`; each can be overridden in the config's `paths`
  (relative to `base_dir` or absolute). A new folder needs an entry there and a property on `Experiment`.
- The format stays readable as the older `project_config` files (`experiment_key`, `base_dir`,
  `mac_base_dir`, `well_list`, `well_metadata`). New fields must be optional.
- Optional `anchor_round`: the round every other round is aligned onto, counted from 0 like `round_index`;
  default 0, the first round in `info_exp.csv`. The app's Experiment page sets it and always writes it, 0
  included.
- Optional `app`: what the app's pages save, through `save_config`. `app.filters` and `app.labels` hold the
  filter and label rules, in the format given in `.claude/rules/filters-labels.md`; `app.embedding` holds the
  Embedding page's set-up, in the format given in `.claude/rules/embeddings.md`; `app.batch_effects` holds the
  Batch effects page's set-up, in the format given in `.claude/rules/batch-effects.md`.
- Wells are always zero-padded (`B02`), normalized by `metadata.normalize_well`, sorted by `plate_sort_key`.

## Files passed between steps

Steps exchange data only through files under `base_dir`, one set per well. File names are hard-coded on both
the writing and the reading side, so change them together.

| Step | Writes | Read by |
|------|--------|---------|
| Convert images | `output_df/round_table_{well}.csv`: one row per round × channel listed in `info_exp.csv`, with its ND2 file, acquisition settings, `is_align_channel` and `raw_file_name`. `output_images/{well}/Round_{round_name}_well{well}_{signal}.tif` (the `raw_file_name`): every channel of every round, cropped to the smallest image, with an OME header (pixel size, wavelengths, exposure); 0.3–0.9 GB per well | table: Segment nuclei, Align rounds, hand alignment, Measure cells, Find artifacts; images: Segment nuclei (the `is_align_channel` ones), Measure cells (all), Find artifacts (the image size from each header) |
| Segment nuclei | `segmented/{well}/labels_{well}_round_{NNN}.tif` (Cellpose-SAM, or the kept fine-tuned model named in Segment nuclei's `model` setting). The segmentation editor saves over these, and the first time it saves a round keeps the file as Cellpose left it in `segmented/{well}/cellpose_original/` under the same name; a round with a file there is hand-edited; `io.label_paths` lists only files named `labels_{well}_round_NNN.tif`, in round order, and `io.read_labels` reads each round index by that name, a file of another name (`labels_B02_round_000 - Copy.tif`) passed over | Align rounds, hand alignment, Measure cells (anchor round only) |
| Align rounds | `output_df/tmat_{well}.npy`: rigid transforms (rounds × 3 × 3) indexed by `round_index`, identity for the anchor; found on the outlines at half size by default (`downscale_factor` 2: within 0.27 px of full size on the local wells, 4× faster) | hand alignment, Measure cells |
| Hand alignment (alignment viewer) | replaces one entry of `tmat_{well}.npy` per saved round with a hand alignment: matching cells clicked in the alignment viewer (`fouri.viewers.AlignmentViewer`); creates the file if Align rounds never ran | Measure cells |
| Find artifacts | `masks/{well}/masks_{well}_round_{NNN}.npz` (`fouri.artifacts.find_artifacts`; the step `artifacts` in `fouri.run`, Find artifacts on the Run page): `final_{signal}` (true or false per pixel) and `outlines_{signal}` (numbered objects, 0 for none) for every channel in the round's round table, in the shape of the round's images; `masks_{well}_round_{NNN}.json` beside the `.npz`: `edited` and, per signal, `spread` and `pad`. Until the artifact U-Net is retrained, the step is a stub: every mask empty, `spread` and `pad` 0, `edited` false; `fouri.artifacts.round_masks` is the one function the U-Net replaces. The mask editor (`fouri.viewers.artifacts.ArtifactViewer`, Review in napari) writes the same two files for each saved round, with `edited` true, the round's minimum mark size as `min_size` (a whole number from 0 to 200, 25 when absent, as in the `.json` written by Find artifacts) and, per signal, each artifact's own `spread` and `pad` under `artifacts` (`{"1": {"spread": 3, "pad": 5}}`); Find artifacts never replaces such a round | Measure cells (`final_{signal}`); the mask editor (both files) |
| Measure cells | `cell_data/cell_data_{well}_df.csv` (no row-number column) | Build cell table |
| Build cell table | `fullest_df.csv`, `standard_adata.h5ad` in `base_dir`: every cell no artifact mask covers, with `included` (true or false: whether the filters named in Build cell table's `filters` setting kept it) and a column per label named in its `labels` setting; excluded cells stay in both. Batch effects (`fouri.batch.correct_batches`; the step `batch` in `fouri.run`, Batch effects on the Run page) adds `layers["combat"]` (the ComBat-corrected z-scores, empty where not corrected) and `.uns["batch_effects"]` to `standard_adata.h5ad`, and the same layer to `standard_adata_sub.h5ad` when that file exists and was drawn from the same cell table (one drawn from an earlier cell table receives no layer, and the step says so); Build cell table writes `standard_adata.h5ad` again without either and removes the layer from `standard_adata_sub.h5ad` | Embedding, Batch effects |
| Embedding | `standard_adata_sub.h5ad` in `base_dir`: the subsample with every measurement, each embedding in `.obsm` and the settings that made it in `.uns["embeddings"]`. Rerunning the subsample replaces the file and its embeddings | — |
| Export | `exports/<name>.h5ad` or `exports/<name>.csv` in `base_dir` (`fouri.export.export_cells`, not listed on the Run page: the app's Export page, `fouri/app/pages/export.py`, starts the step and lists the exports made, with Load settings, which refills its form from the run record, and Delete): the included cells, or with embeddings the subsampled cells still included, each with its metadata, label columns and the features chosen, as measurements, z-scores (as built or from `layers["combat"]`) or both; an existing file is replaced only with `overwrite`, which the page sends after asking | nothing in the pipeline |

`NNN` is the 0-based `round_index`, zero-padded to 3 digits. A step run through `python -m fouri.run` (the app)
also adds a "started" and an "ended" line to `run_record.jsonl` in `base_dir` (`io.run_record_path`). The app's
Run page starts its steps that way one after another (`fouri.app.runner.Run`), each step's settings file
(`<step>.settings.json`, passed to the step through `--settings-file`), progress file, stop file and printed output in
`fouri-app/<run id>/` under the system's temporary folder; the run id, also in the run record, is the run's start
time in ISO's compact form, `20261109T173005`, with `-2`, `-3` and so on added when a run's folder of that id already
exists.

File names live in `fouri/io.py` (`round_table_path`, `tmat_path`, `cell_data_path`, `label_paths`,
`label_path`, `original_label_path`, `mask_path`, `mask_paths`, `mask_record_path`, `fullest_df_path`, `adata_path`, `adata_sub_path`, `run_record_path`, `export_path`), with the functions that read and write those
files. `io.write_info_file(exp, table)` is the one writer of an input file: it writes `info_exp.csv` at
`exp.info_file` through `io.atomic_write`, the first column headed `round_name` and no index, after copying a file
already there to its own name with `.bak` added (`info_exp.csv.bak`).

The round table is only read through `fouri.io.read_round_table`, from `round_table_{well}.csv` alone; a well without
one raises `FileNotFoundError` (`Could not find the round table for well B02. Run Convert images on it.`). The
`df_{well}.pkl` an older version of Convert images wrote is never read: a well holding it and no round table counts as
changed (below), so Convert images refuses it until it is reconverted.

The transforms file is only read and written through `fouri.io.load_transforms` and `save_transforms`
(the name lives in `tmat_path`), from `tmat_{well}.npy` alone; a missing file raises `FileNotFoundError`. An older
version's `tmat_{well}.pkl` is never read; such a well runs Align rounds again. A
round nobody has aligned is stored as a 3 × 3 matrix of NaN (the identity at the anchor):
`align.save_manual_transform` creates the file that way when a round is aligned by hand before Align rounds has
run, and adds such rows to the end of a shorter file up to the round it saves; `measure_well` refuses a well with any NaN round, naming the rounds. `measure_well` also refuses, as Align
rounds does, a well whose saved transforms hold fewer rounds than its round table or a matrix other than the identity
at `anchor_round` (saved for another anchor); the other wells are measured.

Convert images, Segment nuclei, Align rounds, Find artifacts and Measure cells only create outputs that are
missing, unless their `overwrite` setting (false by default) is `True`. Done means done for the rounds
`info_exp.csv` lists now, so rounds added at the end of `info_exp.csv` are processed without redoing the earlier
ones. Each step's skip
and refuse rules, and `fouri.status`, which applies them for the Status page, are in
`.claude/rules/skip-rules.md`.

A converted well is changed when a round its round table holds is now named otherwise, placed elsewhere, given other
channels or signals, or no longer listed in `info_exp.csv`; a round added at the end does not count. A well holding
`df_{well}.pkl` and no round table is changed too, every round of `info_exp.csv` named, its hand-edited rounds named
`round N` by 0-based index (from the file names `labels_{well}_round_NNN.tif` and `masks_{well}_round_NNN.npz` alone,
a file of another name passed over), and Convert images' message says it was converted by an older version
(`fouri.preprocess.changed_wells`: a `ChangedWell` per changed well, with its changed rounds, its hand-edited rounds
and the outputs that exist among its round table, `df_{well}.pkl`, images directory, labels directory with the
Cellpose originals, transforms (`.npy` and `.pkl`), masks directory and cell data). A round whose mask record cannot be
read counts as hand-edited, so one such record never stops the check. `changed_wells` given `info`, a rounds table in
the layout `read_info_file` returns, compares it in place of `info_exp.csv` by row position, so the Experiment page's
rounds table shows a question before a Save that would change converted rounds. Convert images refuses each changed well alone, Overwrite on or off,
unless its `reconvert_changed` setting is true, which deletes those outputs, naming them, and converts the well again.
The Run page shows a question first (`src/fouri/app/CLAUDE.md`); `reconvert` does the same on the command line.

Nothing tracks what an output was made from, so after a hand alignment or a new Segment nuclei run, Measure cells
needs `overwrite=True`.
Every output a step writes goes through `io.atomic_write`: it is written to its own name plus `.partial`
(`cell_data_B02_df.csv.partial`), renamed over the output when the write ends cleanly, and removed when it doesn't
(an error or Ctrl+C), so a stopped run never leaves a half-written file that would count as done and an earlier
file stays as it was. Readers match exact names or the `.tif` suffix, so a `.partial` left by a killed process is
never read. `save_transforms` hands `numpy.save` an open file, since it adds `.npy` to any other name.
Every step takes `wells=` (checked and put in plate order by `Experiment.choose_wells`); `None` means every well.

Build cell table replaces `fullest_df.csv` and `standard_adata.h5ad` together or not at all: both are written under
their `.partial` names, then the old CSV is set aside, the new CSV and then the new h5ad are renamed in, every rename
through `Path.replace`, and the set-aside CSV is removed. A failed write or rename of either file leaves both as they
were, with no set-aside copy or `.partial` left, and the step fails with an `OSError` naming the file (a CSV open in
Excel on Windows: `Could not replace fullest_df.csv: <reason>. Close any program that has it open and run Build cell
table again; both files are as they were.`). Each build writes a new id, a uuid4
hex string, to `.uns["cell_table"]["id"]` of `standard_adata.h5ad`; Embedding's `subsample` copies the id to
`.uns["subsample"]["cell_table"]` and refuses a table without one. Embedding reusing a subsample and Export call
`fouri.adata.check_subsample`, which refuses a table without an id (Build cell table again) and a subsample whose id
differs or is missing (Embedding again with Overwrite). Batch effects refuses a table without an id, and corrects the
cell table past a subsample from another cell table, writing no layer into it and saying so.

## Fine-tuning Cellpose

Fine-tune Cellpose (`fouri.finetune.finetune_cellpose(exp, n_epochs=100, wells=None)`; the step `finetune` in
`fouri.run`, absent from the Run page, the Status page and the Experiment page's plate, and passed wells as the
per-well steps are, through `status.WELL_STEPS`) trains a copy of Cellpose-SAM on the hand-edited rounds of the
chosen wells.
`training_squares` cuts, for each 4-connected region where a round's saved labels differ from its Cellpose original,
a 300 × 300 px square of the round's alignment-channel image and saved labels, centered on the region's bounding box
and moved inside the image at its edges; every square found is trained on, none held back, with Cellpose's
`train_seg` at Cellpose's default settings except `n_epochs`. The step refuses an `n_epochs` below 1, then a PC without a CUDA
GPU, before any square is read, and then a run with no square in any chosen well; a chosen well with no square is
named and passed over. Cellpose drops a square with fewer than 5 nuclei (`min_train_masks`): a logging handler on
the `cellpose.train` logger states the count and refuses the step when every square is dropped. The same handler
moves the bar from Cellpose's epoch lines (epoch 0, epoch 5 and every 10th), so Stop ends training at the next such
epoch; when no epoch line is recognized, the step states so, with the Cellpose version.

Each fine-tuned model is kept until deleted, in `models/cellpose/<name>` under the app-data directory
(`io.app_data_dir`: `%LOCALAPPDATA%\4i Pipeline` on Windows, `~/.local/share/4i Pipeline` elsewhere; NiceGUI's
storage is its `nicegui` directory, `fouri.app.storage_dir`), the name being the creation time in ISO's compact
form, `20261117T204206`. The directory is written as `<name>.partial`, renamed when training ends cleanly and
removed on any failure or Stop. Before training, each `.partial` directory left under `models/cellpose` is removed,
each named, when neither the directory itself nor any file in it at any depth changed within the last 24 hours
(`finetune.LEFTOVER_AGE`); a newer one is kept and named, since another fine-tune may still be writing it. A name
whose kept directory exists refuses the step with `FileExistsError`, no directory made. The
directory holds Cellpose's file `models/model` (1.2 GB) and `model.json`: `created` (ISO time), `experiment_key`,
`config` (the experiment.json path), `wells` (each well with the rounds its squares come from), `squares` (the count
found) and `n_epochs`. `fouri.models.kept_models` returns the readable kept models, newest first, and the names of
the directories whose `model.json` cannot be read (not JSON, a key missing, or a value of the wrong type);
`model_path(name)` returns a kept model's file and raises `FileNotFoundError` for a name not kept or not readable;
`shown_name` gives the name the app shows, `Fine-tuned 2026-11-17 20:42 [4i_local_test: B02]`.

Segment nuclei's `model` setting is `None` for Cellpose-SAM, the default, or a kept model's name: `segment_wells`
refuses a name `model_path` refuses before examining any well, and the run record keeps the name. The Run page's
Model row lists Cellpose-SAM (built in) and each kept model by its shown name, and names under the row the models
left out for an unreadable `model.json`.

The app's Models page (`fouri/app/pages/models.py`) starts fine-tuning as a run of one step, with the wells chosen
on the page's plate (`fouri.app.plate.wells_card`, the Run page's well chooser, every well chosen at first) and Epochs, a
whole number of 1 or more, then opens the Run page, which shows the step's bar, Stop and log as for any run.
Fine-tune is disabled while a run is going, while the GPU check has not answered and on a PC with no GPU. The page
counts the corrected regions saved (`fouri.app.finetuning.corrected_regions`: the squares `training_squares` finds
in every well, a well whose round table is missing passed over) and names each well's
rounds that hold them. The page lists the kept models with their created time, experiment key and wells, and the
left-out line of the Run page's Model row. Delete asks, then removes the model's directory whole through
`fouri.models.delete_model`, which raises `FileNotFoundError`, removing nothing, for an empty name, `.` or
`..`, a name that is not a directory's own name inside `models/cellpose` (a name with a drive), a name holding a path
separator, a name ending in `.partial`, or a directory without `model.json`; Delete is disabled while a run is going.

## Inputs, naming and couplings

- `info_exp.csv`: one row per round; the first column is the round name (`R0`, `R1`, …), read as
  `round_name` whatever its header (`myRound` in existing files); every other column is an ND2 optical
  configuration name and its cell is the signal (antibody) in that round, empty if unused. Every channel
  in an ND2 file needs a column. The rounds are read only from `info_exp.csv`, written by hand or by the Experiment
  page's rounds table (`src/fouri/app/CLAUDE.md`) through `io.write_info_file`. New experiment and
  `python -m fouri.run new` write it, when no file exists at its path, from
  `fouri.experiment_setup.rounds_from_nd2(data_dir)`: one round per directory whose name holds `Round_<name>_`, in
  natural order of the names (`R2` before `R10`); the channels of the first ND2 file (by name) of each round as
  columns, in the order first met; `DNA` under a channel whose name holds `DAPI`, regardless of case; every other cell
  empty; a round directory with no ND2 file a row of empty cells. Convert images finds the round folder in `data/` by the substring
  `Round_{round_name}_` and the file by `Well{well}_` and the `.nd2` suffix. A round whose name matches two round
  directories, or two ND2 files of the well, is refused, naming both.
- Convert images' `align_signal` setting (default `"DNA"`) marks each round's alignment channel as
  `is_align_channel`; `round_table` refuses a well unless every round has exactly one. Segment nuclei segments
  those channels, listed in round order by `fouri.io.alignment_paths`. `round_table` also refuses a round that
  names the same signal twice, since both channels would be written to the same TIFF, and a round whose
  `info_exp.csv` row lists a signal under a column the round's ND2 file has no channel for, naming the round, the
  column and the signal (`R1 lists p21 under FITC, but the ND2 file of R1 for well B02 has no FITC channel (it has
  DAPI, Cy3, Cy5).`), before any file of the well is written.
- Feature columns from Measure cells are `{prefix}_{suffix}` with the prefix from `metadata.feature_prefix(round_name,
  signal)`, e.g. `R0_pRB_nuc_mean`, `_ring_mean`, `_total_nuc_protein`, `_nuc_cyto_ratio` and `_covered`;
  plus the anchor's shape columns from skimage's `regionprops` (`axis_major_length`, … with `area` renamed
  `nuc_area` and `ring_area`). `metadata.channel_names` builds its suggestions with the same `feature_prefix`.
- Cells are outlined once, on the anchor round's segmentation (`exp.anchor_round`, so Align rounds, the hand alignment
  and Measure cells cannot disagree). `fouri.measure.measure_well` moves those outlines and their rings into each other
  round with `align.move_to_round` (inverse of the round's transform, nearest pixel, cv2; `move_to_anchor` goes the
  other way), blanks pixels where every channel of the round is 0 (no image data in the montage), and measures Convert
  images' TIFFs. A cell is dropped if its nucleus or ring, in any round, falls outside the image or on such a blank
  area, or within `edge_margin` px of one (Measure cells' setting, 1 by default; 0 drops only cells that reach a blank
  area or the image's edge): each round's has-data area, the image's outermost rows and columns excluded, is moved into
  the anchor's frame, the areas are combined, and the result is eroded `edge_margin` times (3 × 3), the area outside
  the image counting as no data. Cells with no ring are dropped by the inner joins. `measure_well` returns its path
  with one count of the cells dropped, from every nucleus in the anchor's labels: those `clear_border` removes, those
  the edge rule drops and those with no ring; `measure_wells` states the count per well. `measure_wells` refuses,
  before measuring any well, a negative margin and ring settings that make no ring (`ring_width` below 1, `ring_gap`
  below 0, or `ring_gap` not below `ring_width`). A well left with no cell is refused, at every margin, and no cell
  data is written for it; the other wells are measured. Per channel of each round, `measure_well` writes
  `{prefix}_covered`: true when the channel's `final_{signal}` mask, read by `fouri.artifacts.final_masks`, shares a
  pixel with the cell's nucleus or ring as moved into that round's frame. A round with no `.npz` is uncovered: every
  cover column of the round is false. A well is refused, naming the round, when a round's `.npz` lacks `final_{signal}`
  for a channel of the round table or holds a mask of another shape than the round's images; the other wells are
  measured.
- Cytoplasmic rings come from `fouri.rings.make_rings(labels, width, gap)` (Measure cells'
  `ring_width`/`ring_gap` settings, 6 and 1): a pixel joins a ring only if exactly one nucleus lies within
  `width`, so pixels two cells could claim are dropped. cv2 dilate/erode, identical to the original skimage version.

## Metadata and Build cell table

- New experiment gives every well `sample_ID` 1; the Save of the Experiment page's wells card splits an ID held by
  wells of two or more conditions and fills the wells with none (`experiment_setup.fill_sample_ids`, in
  `src/fouri/app/CLAUDE.md`).
- `features.build_fullest_df(exp, wells)` joins the CSV of each well given, in the order given (via
  `io.cell_data_path`) with its `well_metadata`; `treatment_time` is
  renamed `treatment time` in `fullest_df` and `adata.obs` (`_OBS_NAMES`), the name the pre-refactor notebooks used.
  The table holds every metadata column of the experiment (`features.metadata_obs_columns`), empty for a cell whose well
  has no value in it, a column held only by wells not measured included.
  `sample_ID` stays a category of numbers (Embedding selects samples with `isin([1, 2, …])`), other metadata text.
- `features.reserved_names(exp)` gives the names a derived feature may not take: the measured columns
  (`features.measured_columns`, from the round tables), every metadata column as the cell table names it, `sample_ID`,
  `well`, `label` and `included`. Build cell table and the Experiment page both refuse such a name, and a name ending in
  `_covered`, whether or not a well is measured (`treatment: the cell table already has a column with this name.`).
- `derived_features` are `pandas.eval` formulas applied in order, so one may use an earlier one; a formula
  naming a missing column is skipped with a printed message rather than raising, and any other error stops
  Build cell table. The app's Experiment page checks them the same way (`fouri.app.derived.check_formulas`) on
  `Cells.base`, the measured wells' cells as `build_fullest_df` joins them, and refuses to save a row that would
  stop Build cell table, a blank row, a name used twice, a name ending in `_covered`, a name `reserved_names` gives
  (whether or not a well is measured), a column of the measured cells, or a cell-page group's.
- Build cell table (`run.build_cell_table(exp, filters=(), labels=())`) builds from the measured wells
  (`fouri.status.measured_wells`: those whose Measure cells status is complete, as the cell pages choose them): before
  the per-well cell counts it states how many of the experiment's wells it built from and names the wells not measured
  yet, and with no well measured it refuses before reading any cell data. It refuses, before reading any cell data, a
  derived feature named with the suffix `_covered` or with a name `features.reserved_names` gives, and a label named
  twice in `labels`. It then refuses, before reading any cell data, a measured well whose cell data file's header
  does not hold exactly the columns Measure cells writes for the well's round table (`features.unrecognized_cell_data`,
  the columns from `features.cell_data_columns`), naming the wells and asking for Measure cells on them with Overwrite;
  such a well still counts as measured, and the cell pages (`fouri.app.cells`) pass it over and name it. It removes,
  after the derived features, every cell covered in any channel (`fouri.artifacts.remove_covered`; an empty cover
  value, for a channel the cell's well lacks, counts as uncovered), states the count, 0 included, and drops every
  `_covered` column. The saved filters named in the `filters`
  setting are then applied to the cells left, so a filter may use a derived feature, and the result is added as the
  column `included`; the saved labels named in the `labels` setting are applied to every cell left, included or not,
  one column per label. How each rule is computed and what Build cell table refuses are in
  `.claude/rules/filters-labels.md`.
- `fouri.adata.build_adata(exp, fullest_df, labels=())` builds the AnnData and saves `fullest_df.csv` and
  `standard_adata.h5ad`; what `.obs`, `.X`, `.var` and `.uns` hold, and which columns `.X` drops, are in
  `.claude/rules/adata.md`.

## Embeddings

`fouri/embedding.py`, one call per step, all on `standard_adata_sub.h5ad` (`io.adata_sub_path`): `subsample`,
`rank_features`, `embed`, `make_runs` and `embed_grid`, with `plots.plot_embedding` for the figures. What each
does, the embedding keys (`run_key`) and the `app.embedding` format are in `.claude/rules/embeddings.md`.

## Dependencies

- `torch`/`torchvision` come from the PyTorch CUDA 13.0 index on Windows only (`[tool.uv.sources]`);
  other platforms take PyPI builds.
- `delve-fs` is pinned to a tag on the omar-merhebi fork until the upstream change is merged.
- OpenCV is `opencv-python-headless`, the build Cellpose also uses; the plain `opencv-python` bundles its
  own Qt, which can clash with napari's.
- OmegaConf is used only by `python -m fouri.run`, to read `--settings-file` and the `key=value` overrides;
  PyYAML, installed with OmegaConf, supplies the error caught for a file that is not YAML or JSON, and
  `types-PyYAML` in the dev group types PyYAML for mypy.

## Register of app text, messages and slides

- **UI strings (labels, tooltips, errors, logs):** Target audience is wet-lab scientists. State only what is
  shown, what was computed, or what a control does using standard scientific terms ("Segment nuclei",
  "Variance explained by batch", "Computed for N of M cells").
- **UI bans:**
  - Never explain internal software mechanics in UI text unless the user must take action on it.
  - No promotional/chatty phrases ("whenever you want", "never hold up a run", "Tip:").
  - Dropdowns name the option only ("Condition only", not "Only this condition"). "(default)" is the only
    allowed note.
- **Spelling:** American, in UI text and in code names (`color`, `colored`, `canceled`); names defined by
  Python or a library (`asyncio.CancelledError`) stay as defined.
- **Slides & presentations (if generated here):** Data presentation for wet-lab biologists. No "we", no
  progress timelines, no internal code/dataset nicknames (`Daugrid`, `H1`), no cute titles. Define every
  computational metric and dataset on first appearance.

## Writing for this repo

- `README.md` and the tutorial, the pages under `docs/` (the index `docs/README.md` and seven numbered pages, their
  screenshots in `docs/images/`), and the reference pages in `docs/reference/` (`experiment-file.md`, written by hand,
  and `step-settings.md`, generated by `python -m fouri.step_settings` and never edited by hand) are written for lab
  members, and `CONTRIBUTING.md` for developers; a change that alters what `README.md`, `CONTRIBUTING.md`, a tutorial
  page or `experiment-file.md` states updates that file in the same commit.
- `main` is protected: each change is a short branch off `main` (`feat/…`, `fix/…`, `chore/…`, `docs/…`,
  `refactor/…`), merged by a pull request with a merge commit once the three Checks jobs pass; squash and rebase
  merges are off, and the head branch is deleted on merge.
- The steps' code is in `fouri`: Convert images in `fouri/preprocess.py`, Segment nuclei in `segment.py`, Align
  rounds in `align.py`, Measure cells in `measure.py`, Build cell table's AnnData in `adata.py` and Embedding in
  `embedding.py`; figures go in `plots.py` (plotly). Torch, Cellpose, PHATE and UMAP
  are imported inside the functions that use them, so importing `fouri` stays fast; napari is imported at the
  top of `fouri/viewers/` only, which nothing else in `fouri` imports.
- Work run side by side: `fouri.parallel.parallel_map(function, items, …)` runs a top-level function (or a
  `functools.partial` of one) over items in spawned processes with a progress bar. It returns, in item order,
  each item's result, a `Failed` (its name and the error) when its job raised, or a `Dropped` when a stop left
  it unstarted: the pool gets only as many items as it has workers, and the next as each one finishes, so on
  `report.Stopped` from the bar nothing more is handed out and running ones finish; a worker killed outright
  fails every unfinished item, including those not yet handed out. Each caller saves what finished, then calls
  `check_results`, which says each failure and raises `report.Stopped` if anything was dropped, else
  `report.StepFailed` naming the failed items (wells, or embedding keys), which `fouri.run` records. Its
  message gives each item's reasons in brackets, the first sentence of each distinct error, because the Run
  page shows only that line in red.
  Convert images, Align rounds, Measure cells and `embed_grid` use it; `segment_wells`, which has no pool,
  carries on past a failed well the same way. `fouri.worker_count()` picks how many at once on the current PC (memory at
  8 GB per process, and cores, never more than the items) and prints why; an empty list returns `[]`
  without starting any. Worker processes start with `spawn` on every platform,
  so a run on Linux behaves like the Windows lab PCs; a worker is handed file paths, not arrays, and
  prints nothing. Progress bars use `tqdm.auto`, and
  nothing prints while one is running.
- Messages and bars go through `fouri.report` (`say`, `say_skipped`, `progress`), never `print` or tqdm directly:
  after `report.report_to(path)` (the app, when it starts a step) they are written to that file as JSON lines
  (message; bar open, move, close with its parent bar; `report.finished` at the end) instead of printed.
- `.gitignore` ignores every dotfile except `.gitignore`, `.gitattributes`, `.python-version`,
  `.pre-commit-config.yaml`, `.github/` and `.claude/rules/` (the rest of `.claude/` stays ignored), so a new
  dot-folder (e.g. `.vscode/`) is not committed unless that rule changes.

## Checking a change

On the maintainer's workstation, `~/data/4i_refactor_test/experiment.json` is a one-well (B02) experiment whose
`paths` point at the raw data and pre-refactor segmentation in `~/data/4i_baseline/`.
`~/data/4i_baseline/old/` holds the pre-refactor outputs to compare against, e.g.
`old/cell_data/cell_data_B02_df.csv` against `~/data/4i_refactor_test/cell_data/cell_data_B02_df.csv`.

`~/data/4i_local_test/experiment.json` is the 5-well experiment (B02, B09, C02, E02, E09) run through the
new Convert images to Measure cells; its outputs are safe to overwrite. Its segmentation is Cellpose-SAM, while
`old/` is Cellpose 2.0.5's `cyto` model run on the processor, so cell numbers don't match the old tables. To
compare Measure cells' output with `old/cell_data/cell_data_B02_df.csv`, use a scratch experiment whose
`segmented` is `old/segmented`, whose `output_df` holds the new `round_table_B02.csv`, and whose `output_images` is
the local test's; run Align rounds on it to write `tmat_B02.npy` (the old `tmat_B02.pkl` is no longer read). Expected (checked 2026-11-06): 5,324 of
the old 5,388 cells (the edge rule drops 83, 19 of which the old table already lacked); the same columns except
`nuc_mask`/`ring_mask` (gone) and `major_axis_length`/`minor_axis_length` (now
`axis_major_length`/`axis_minor_length`); shape columns and every R0 value identical; rounds 1–5 differ by a median
0.3 % (nuclei) and 0.4 % (rings), worst about 16 % and 26 %.
