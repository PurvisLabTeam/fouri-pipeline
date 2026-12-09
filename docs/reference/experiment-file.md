# The experiment file

`experiment.json`, in the results directory, holds an experiment's settings, and every step reads it when it starts.
New experiment, or `python -m fouri.run new`, writes the file. The Experiment page's cards then save their own keys, and the Filters, Labels & gates,
Embedding and Batch effects pages save their set-ups under `app`. Each Save writes only its own keys, leaves every
other key as it was, and keeps the previous version of the file as `experiment.json.bak`.

## The keys

| Key | Holds | Written by |
|---|---|---|
| `experiment_key` | A short name for the experiment; New experiment gives the results directory's name | Experiment page: Experiment details |
| `experiment_name`, `cell_type`, `passage`, `date_completed`, `notes` | Text describing the experiment, copied into the cell table's AnnData | Experiment page: Experiment details |
| `base_dir` | The results directory, when it is not the directory holding `experiment.json` | Experiment page: Experiment |
| `mac_base_dir` | The results directory on macOS and Linux, used there in place of `base_dir` | Experiment page: Experiment, on macOS and Linux when the file holds it |
| `paths` | Directories and files kept outside their default place: `data` (the ND2 directory), `info_file` (`info_exp.csv`), and `output_df`, `output_images`, `segmented`, `masks`, `cell_data` and `exports`; each relative to the results directory, or a full path | Experiment page: Experiment (`data` and `info_file`) |
| `anchor_round` | The round every other round is aligned onto, counted from 0 in the order of `info_exp.csv`; 0 when absent | Experiment page: Experiment |
| `well_list` | The wells, zero-padded (`B02`) | New experiment; Experiment page: Wells and metadata |
| `well_metadata` | Each well's metadata | New experiment; Experiment page: Wells and metadata |
| `condition_columns` | The metadata columns whose values together make a well's condition; `treatment`, `dose` and `treatment_time` when absent | Experiment page: Wells and metadata |
| `derived_features` | Features computed from other columns of the cell table | Experiment page: Derived features |
| `app` | The saved filters, labels, embedding set-up and batch set-up | Filters, Labels & gates, Embedding and Batch effects pages |

## Wells and sample IDs

`well_metadata` gives each well its values: `sample_ID` and one entry per metadata column. A well absent from
`well_metadata` has no metadata.

```json
{
  "well_list": ["B02", "B03", "C02"],
  "well_metadata": {
    "B02": {"sample_ID": 1, "treatment": "control", "dose": "0 nM", "treatment_time": "24h"},
    "B03": {"sample_ID": 1, "treatment": "control", "dose": "0 nM", "treatment_time": "24h"},
    "C02": {"sample_ID": 2, "treatment": "palbociclib", "dose": "100 nM", "treatment_time": "24h"}
  },
  "condition_columns": ["treatment", "dose", "treatment_time"]
}
```

A sample ID is a whole number above 0, and the wells of one condition share one ID; the Embedding page and the
Embedding step choose cells by sample ID. New experiment gives every well the ID 1. On Save, the Wells and metadata
card splits an ID held by wells of two or more conditions, the ID staying with one condition, and gives a well
without an ID the ID of the first well with the same condition, or else one more than the largest ID in use. The cell
table holds every metadata column, `treatment_time` named `treatment time`.

## Derived features

Each derived feature has a `name` and a `formula`, written in the syntax of
[pandas' `DataFrame.eval`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.eval.html) over the cell
table's column names. Build cell table computes them in order, so a formula may use an earlier derived feature.

```json
{
  "derived_features": [
    {"name": "pRB_RB_ratio", "formula": "R0_pRB_nuc_mean / R0_RB_nuc_mean"},
    {"name": "pRB_fraction", "formula": "pRB_RB_ratio / (1 + pRB_RB_ratio)"}
  ]
}
```

A formula naming a column the cell table lacks is skipped, with a message; any other error in a formula stops Build
cell table. A name may not end in `_covered`, and may not be a measured column, a metadata column, `sample_ID`,
`well`, `label` or `included`.

## Filters: `app.filters`

A list of rules, each with a `name` (one per rule), `use` (the Filters page's switch: Build cell table on the Run page
applies the rules switched on), `rule` and `feature`. A `middle_percentiles` rule keeps the cells from the `low` to the
`high` percentile (0 to 100); a `robust_sd` rule keeps the cells within `sds` robust standard deviations (the median
absolute deviation times 1.4826) of the median; a `between` rule keeps the cells from `low` to `high` in the feature's
own values. Each rule keeps both bounds. `per_sample`, optional, judges each sample on its own cells.

```json
{
  "app": {
    "filters": [
      {"name": "DNA content", "use": true, "rule": "middle_percentiles",
       "feature": "R0_DNA_total_nuc_protein", "low": 1, "high": 99, "per_sample": false},
      {"name": "Nucleus size", "use": true, "rule": "robust_sd", "feature": "nuc_area", "sds": 3},
      {"name": "pRB range", "use": false, "rule": "between", "feature": "R0_pRB_nuc_mean",
       "low": 100, "high": 5000}
    ]
  }
}
```

## Labels: `app.labels`

A list of labels, each with a `column` (the label's name and the column it becomes in the cell table, one per label),
`use` (the Labels & gates page's Add to cell table switch) and `rule`. A `threshold` rule splits `feature` at one or
two `cutoffs` into `classes`, one more than the cut-offs, from the lowest values up: with one cut-off, a value at
the cut-off takes the upper class; with two, the middle class runs from the lower cut-off to the upper, both included.
A `gates` rule places the cells on `x` and `y`; each gate has a `class`, a `shape` and `points` in
the features' own values, two opposite corners for a `rectangle` and three or more outline points for a `freehand`
gate. A cell takes the first gate holding it, and gates with one class name make one class. Keys the page adds for
its own use (`set_on_samples`, `sds`, `x_log10`, `y_log10`, `cells_per_well`) are not read by Build cell table.

```json
{
  "app": {
    "labels": [
      {"column": "EdU_state", "use": true, "rule": "threshold", "feature": "R1_EdU_nuc_mean",
       "cutoffs": [850.0], "classes": ["EdU-", "EdU+"]},
      {"column": "phase", "use": true, "rule": "gates", "x": "R0_DNA_total_nuc_protein", "y": "R1_EdU_nuc_mean",
       "gates": [
         {"class": "G1", "shape": "rectangle", "points": [[2.1e6, 120.0], [3.9e6, 600.0]]},
         {"class": "S", "shape": "freehand", "points": [[3.0e6, 900.0], [6.0e6, 900.0], [4.5e6, 3000.0]]}
       ]}
    ]
  }
}
```

## Embedding set-up: `app.embedding`

The Embedding page's set-up tab saves one set-up: `chosen` (the features for the neighbor graph), `samples` (sample
IDs), `ranking_k`, `top_n` (a list), `methods`, `skipped`, `seed` and `values` (`original` or `combat`). `methods`
always holds both `PHATE` and `UMAP`, each with `dims` (empty for no run) and `settings`, a list of values per setting:
`knn`, `t`, `gamma`, `decay` and `n_pca` for PHATE, `n_neighbors`, `min_dist` and `metric` for UMAP, as described in
[PHATE's documentation](https://phate.readthedocs.io/en/stable/api.html#phate.phate.PHATE) and
[UMAP's documentation](https://umap-learn.readthedocs.io/en/latest/parameters.html). The set-up makes one run for
each combination of a method's `dims`, `top_n` and setting values; `skipped` names the runs unticked.

```json
{
  "app": {
    "embedding": {
      "chosen": ["R0_DNA_total_nuc_protein", "R1_CyclinA2_nuc_mean", "R2_CyclinB1_nuc_mean"],
      "samples": [1, 2],
      "ranking_k": 100,
      "top_n": [2, 3],
      "methods": {
        "PHATE": {"dims": [3], "settings": {"knn": [80], "t": ["auto"], "gamma": [1], "decay": [40], "n_pca": [100]}},
        "UMAP": {"dims": [], "settings": {"n_neighbors": [15], "min_dist": [0.1], "metric": ["euclidean"]}}
      },
      "skipped": ["X_phate_3d_top3_decay40_gamma1_knn80_n_pca100_tauto"],
      "seed": 42,
      "values": "original"
    }
  }
}
```

## Batch set-up: `app.batch_effects`

The Batch effects page saves `batch` (`well`, `plate row`, `plate column` or a metadata column), `keep` (the metadata
columns whose differences ComBat keeps) and `log_intensities` (true to correct intensities on a log scale).

```json
{
  "app": {
    "batch_effects": {"batch": "plate row", "keep": ["treatment", "dose"], "log_intensities": true}
  }
}
```
