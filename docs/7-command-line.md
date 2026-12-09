# 7. Run the steps from a command line

Each step also runs as a separate program from a terminal, as the app starts each step, and each napari editor opens as a separate program. An experiment can also be started, its status shown and its fine-tuned models listed from a terminal.

## Start an experiment

`new` does what **New experiment** does on the Experiment page (page 1): it writes `experiment.json` in the results directory and, when no `info_exp.csv` exists, writes one from the ND2 files.

1. Open a terminal in the clone's directory, as for the [update steps](../README.md#update).
2. Run `new` with `--config` set to the results directory or its `experiment.json`. Add `--data` when the ND2 directory is not `data/` in the results directory, and `--info` for an existing `info_exp.csv` stored elsewhere; a relative path is read from the results directory.
3. To fill in the well metadata at the same time, add `--metadata` with a metadata CSV, in the format given in the repository's [README](../README.md#the-metadata-csv). The CSV is read as **Import CSV** reads it, and every well not listed in it keeps sample ID 1.

```bash
uv run python -m fouri.run new --help
uv run python -m fouri.run new --config /data/exp12 --data /data/raw/exp12
uv run python -m fouri.run new --config /data/exp12 --data /data/raw/exp12 --metadata well_metadata.csv
```

Then type the signal of each channel in the **Rounds** section of the Experiment page (page 1). Every key `new` writes, and every other key of `experiment.json`, is listed in [The experiment file](reference/experiment-file.md).

Check before moving on: the command prints the files written and exits with code 0. It exits with code 2, without writing any file, when the results directory already has an `experiment.json`, the ND2 directory has no ND2 files, an existing `info_exp.csv` cannot be read, or the metadata CSV is rejected (a well listed twice, a well without ND2 files, or a sample ID other than a whole number above 0). `new` adds no line to `run_record.jsonl`.

## Run a step

1. Open a terminal in the clone's directory, as for the [update steps](../README.md#update).
2. Run `uv run python -m fouri.run --help` to list the options.
3. Run the step by name, with `--config` set to the experiment's `experiment.json`:

```bash
uv run python -m fouri.run --help
uv run python -m fouri.run measure --config experiment.json --wells B02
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

`--wells` lists the wells of a per-well step; with the option omitted, every well is processed.

A step's name followed by `--help` lists that step's settings after the options, each with its default, the values it takes and its effect:

```bash
uv run python -m fouri.run measure --help
```

Check before moving on: the exit code is 0 when the step completes, 1 when the step fails, 3 when the step is stopped manually and 2 for an invalid argument. Each run adds a started line and an ended line, with the settings used, to `run_record.jsonl` in the results directory.

## Change a setting

1. Give the step's settings as a JSON object with `--settings`, or as a YAML or JSON file with `--settings-file`. Giving both results in an error.
2. To change one setting, add a `key=value` argument, with or without `--settings` or `--settings-file`. The value replaces that setting's value and is read as YAML (`8`, `true`, `[B02, B09]`).

```bash
uv run python -m fouri.run measure --config experiment.json --wells B02 --settings '{"overwrite": true}'
uv run python -m fouri.run measure --config experiment.json --wells B02 --settings-file measure.yaml ring_width=8
```

A setting absent from the step's settings, a missing required setting, or a value of the wrong type results in an error before the step starts. Every step's settings are listed in [Step settings](reference/step-settings.md), each with its default, the values it takes and its effect.

## Reconvert changed wells

`reconvert` lists the wells whose converted rounds changed in `info_exp.csv`, each with the changed rounds and the outputs a reconversion deletes.

1. Run `reconvert` with `--dry-run` to list the wells; the command exits with code 0.
2. Run `reconvert` with `--force` to delete the outputs listed and run Convert images on those wells. The run is recorded in the run record, and the command exits with the step's code.

```bash
uv run python -m fouri.run reconvert --config experiment.json --wells B02 --dry-run
uv run python -m fouri.run reconvert --config experiment.json --wells B02 --force
```

With neither option the command lists the wells and exits with code 2, without deleting any files. With no changed well the command exits with code 0 and runs no step.

## Show the status

`status` prints the table of the Status page (page 2): each well's state in each per-well step, then the states of Build cell table, Batch effects and Embedding.

1. Run `status` with `--config` set to the experiment's `experiment.json`. Add `--wells` to show some wells only.

```bash
uv run python -m fouri.run status --config experiment.json
uv run python -m fouri.run status --config experiment.json --wells B02 B09
```

Each state is `complete`, `partial` with the rounds done out of the rounds in `info_exp.csv` (`partial 4/6`), `not started` or `blocked`; the reason for each blocked state is printed under the table.

Check before moving on: the command exits with code 0, and with code 2 when the experiment or its files cannot be read. `status` adds no line to `run_record.jsonl`.

## List or delete the fine-tuned models

`models` lists the fine-tuned Cellpose models kept on this PC, newest first, as the Models page lists them (page 2), each followed by its directory name in brackets: the name Segment nuclei's `model` setting takes.

1. Run `models` to list the models.
2. To delete a model, run `models` with `--delete` and the model's directory name. The model is deleted without a confirmation.

```bash
uv run python -m fouri.run models
uv run python -m fouri.run models --delete 20261117T204206
```

Check before moving on: the command exits with code 0. With `--delete`, it exits with code 2 for a name that is not a kept model and with code 1 when the deletion fails. `models` adds no line to `run_record.jsonl`.

## Open an editor

1. Run `uv run python -m fouri.viewers --help` to list the options.
2. Name the editor (`segmentation`, `alignment` or `artifacts`), the experiment's `experiment.json` and the well. `--round` is optional.

```bash
uv run python -m fouri.viewers --help
uv run python -m fouri.viewers alignment --config experiment.json --well B02 --round R2
```

Check before moving on: the exit code is 0 once the window is closed, 2 for an unknown editor or a well absent from the experiment, and 1 when the editor cannot be opened (no `experiment.json`, or a well whose files cannot be loaded).

Next: [back to the tutorial index](README.md)
