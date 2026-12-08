# 7. Run the steps from a command line

Each step also runs as a separate program from a terminal, as the app starts each step, and each napari editor opens as a separate program.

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

Check before moving on: the exit code is 0 when the step completes, 1 when the step fails, 3 when the step is stopped manually and 2 for an invalid argument. Each run adds a started line and an ended line, with the settings used, to `run_record.jsonl` in the results directory.

## Change a setting

1. Give the step's settings as a JSON object with `--settings`, or as a YAML or JSON file with `--settings-file`. Giving both results in an error.
2. To change one setting, add a `key=value` argument, with or without `--settings` or `--settings-file`. The value replaces that setting's value and is read as YAML (`8`, `true`, `[B02, B09]`).

```bash
uv run python -m fouri.run measure --config experiment.json --wells B02 --settings '{"overwrite": true}'
uv run python -m fouri.run measure --config experiment.json --wells B02 --settings-file measure.yaml ring_width=8
```

A setting absent from the step's settings, a missing required setting, or a value of the wrong type results in an error before the step starts.

## Reconvert changed wells

`reconvert` lists the wells whose converted rounds changed in `info_exp.csv`, each with the changed rounds and the outputs a reconversion deletes.

1. Run `reconvert` with `--dry-run` to list the wells; the command exits with code 0.
2. Run `reconvert` with `--force` to delete the outputs listed and run Convert images on those wells. The run is recorded in the run record, and the command exits with the step's code.

```bash
uv run python -m fouri.run reconvert --config experiment.json --wells B02 --dry-run
uv run python -m fouri.run reconvert --config experiment.json --wells B02 --force
```

With neither option the command lists the wells and exits with code 2, without deleting any files. With no changed well the command exits with code 0 and runs no step.

## Open an editor

1. Run `uv run python -m fouri.viewers --help` to list the options.
2. Name the editor (`segmentation`, `alignment` or `artifacts`), the experiment's `experiment.json` and the well. `--round` is optional.

```bash
uv run python -m fouri.viewers --help
uv run python -m fouri.viewers alignment --config experiment.json --well B02 --round R2
```

Check before moving on: the exit code is 0 once the window is closed, 2 for an unknown editor or a well absent from the experiment, and 1 when the editor cannot be opened (no `experiment.json`, or a well whose files cannot be loaded).

Next: [back to the tutorial index](README.md)
