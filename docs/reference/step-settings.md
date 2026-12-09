# Step settings

The settings each step takes, at the command line and in the app.

Generated from the code by `uv run python -m fouri.step_settings`; not edited manually.

## Convert images (`convert`)

| Setting | Default | Takes | Effect |
|---|---|---|---|
| `align_signal` | DNA | text | Marks the channel holding this signal in each round as the alignment channel segmented by Segment nuclei; each round must have one alignment channel. Default DNA. |
| `n_workers` | Automatic | a whole number | Processes this many wells in parallel. Default Automatic, chosen from this PC's cores and free memory. |
| `overwrite` | false | true or false | Re-converts every chosen well and rewrites every round; a well whose rounds changed in info_exp.csv is still rejected. Default off. |
| `wells` | every well | a list of wells | Converts only these wells. Default every well. |
| `reconvert_changed` | false | true or false | Deletes every output of each chosen well whose rounds changed in info_exp.csv, manual edits included, and reconverts the well. Default off. |

## Segment nuclei (`segment`)

| Setting | Default | Takes | Effect |
|---|---|---|---|
| `diameter` | 30.0 | a number | Passed to Cellpose as diameter. Default 30.0. [Cellpose's documentation](https://cellpose.readthedocs.io/en/latest/settings.html#diameter) |
| `flow_threshold` | 0.4 | a number | Passed to Cellpose as flow_threshold. Default 0.4. [Cellpose's documentation](https://cellpose.readthedocs.io/en/latest/settings.html#flow-threshold) |
| `cellprob_threshold` | 0.0 | a number | Passed to Cellpose as cellprob_threshold. Default 0.0. [Cellpose's documentation](https://cellpose.readthedocs.io/en/latest/settings.html#cellprob-threshold) |
| `min_size` | 15 | a whole number | Passed to Cellpose as min_size. Default 15. [Cellpose's documentation](https://cellpose.readthedocs.io/en/latest/api.html#cellpose.models.CellposeModel.eval) |
| `model` | Cellpose-SAM | a kept model's directory name | Segments with Cellpose-SAM, built in, or with a fine-tuned model kept on this PC. Default Cellpose-SAM. |
| `allow_cpu` | false | true or false | Segments on the CPU when this PC has no CUDA GPU, in place of refusing the step. Default off. |
| `overwrite` | false | true or false | Segments every round of each chosen well again and replaces the round's labels; manually edited rounds are kept. Default off. |
| `wells` | every well | a list of wells | Segments only these wells. Default every well. |

## Align rounds (`align`)

| Setting | Default | Takes | Effect |
|---|---|---|---|
| `downscale_factor` | 2 | a whole number | Shrinks the nucleus outlines by this factor before each round's transform is computed; 1 aligns at full size. Default 2. |
| `n_workers` | Automatic | a whole number | Aligns this many rounds in parallel, across the chosen wells. Default Automatic, chosen from this PC's cores and free memory. |
| `overwrite` | false | true or false | Aligns every round of each chosen well again and replaces the round's transform, manual alignments included. Default off. |
| `wells` | every well | a list of wells | Aligns only these wells. Default every well. |

## Find artifacts (`artifacts`)

| Setting | Default | Takes | Effect |
|---|---|---|---|
| `overwrite` | false | true or false | Computes the artifact masks of every round of each chosen well again and replaces the round's masks; manually edited masks are kept. Default off. |
| `wells` | every well | a list of wells | Finds artifacts in these wells only. Default every well. |

## Measure cells (`measure`)

| Setting | Default | Takes | Effect |
|---|---|---|---|
| `ring_width` | 6 | a whole number | Sets how far each cytoplasmic ring reaches from the nucleus edge, in pixels; must be 1 or more. Default 6. |
| `ring_gap` | 1 | a whole number | Leaves a gap of this many pixels between each nucleus and every ring; must be 0 or more and below the ring width. Default 1. |
| `edge_margin` | 1 | a whole number | Excludes each cell whose nucleus or ring lies within this many pixels of the image edge or of a blank area of the montage; 0 excludes only cells touching one. Default 1. |
| `n_workers` | Automatic | a whole number | Measures this many wells in parallel. Default Automatic, chosen from this PC's cores and free memory. |
| `overwrite` | false | true or false | Measures every chosen well again and replaces its cell data. Default off. |
| `wells` | every well | a list of wells | Measures only these wells. Default every well. |

## Build cell table (`table`)

| Setting | Default | Takes | Effect |
|---|---|---|---|
| `filters` | none | a list | Marks as included the cells every saved filter of these names keeps; the other cells stay in the table, marked as excluded. Default none: every cell included. |
| `labels` | none | a list | Adds a column for each saved label of these names, giving each cell the class set by the label's rule. Default none. |

## Batch effects (`batch`)

| Setting | Default | Takes | Effect |
|---|---|---|---|
| `batch` | required | a column name, plate row or plate column | Groups the cells into batches by this column, plate row or plate column, and removes the differences between batches with ComBat. Required. |
| `keep` | every condition column with a value | a list of condition columns | Keeps the differences between the conditions these columns define while ComBat removes those between batches; an empty list corrects every cell as one condition. Default every condition column with a value. |
| `log_intensities` | true | true or false | Corrects each channel's nucleus mean, ring mean and nucleus total on a log scale, ratios and shape as measured. Default on. |

## Embedding (`embedding`)

| Setting | Default | Takes | Effect |
|---|---|---|---|
| `runs` | the saved set-up's | a list of runs | Computes one embedding per run, each run naming the method (PHATE or UMAP), the dimensions (2 or 3), the number of top-ranked features and the method's own settings, passed to PHATE or UMAP. Default: the saved set-up's, or the default set-up's with none saved. [PHATE's documentation](https://phate.readthedocs.io/en/stable/api.html#phate.phate.PHATE) [UMAP's documentation](https://umap-learn.readthedocs.io/en/latest/parameters.html) |
| `chosen` | the saved set-up's | a list of feature column names | Finds each cell's neighbors on these features to rank every feature by Laplacian score; each run embeds the top-ranked features among these. Default: the saved set-up's, every feature with none saved. |
| `samples` | the saved set-up's | a list of sample IDs | Ranks and embeds only the cells of these samples. Default: the saved set-up's, every sample with none saved. |
| `ranking_k` | the saved set-up's | a whole number | Passed to DELVE as k; must be 4 or more and below the number of cells ranked. Default: the saved set-up's, 100 with none saved. [DELVE's documentation](https://github.com/jranek/delve#example-usage) |
| `seed` | the saved set-up's | a whole number | Passed to PHATE and UMAP as random_state. Default: the saved set-up's, 42 with none saved. [PHATE's documentation](https://phate.readthedocs.io/en/stable/api.html#phate.phate.PHATE) [UMAP's documentation](https://umap-learn.readthedocs.io/en/latest/api.html#umap.umap_.UMAP) |
| `values` | the saved set-up's | text | Ranks and embeds the z-scores as built (original) or the ComBat-corrected z-scores written by Batch effects (combat). Default: the saved set-up's, original with none saved. |
| `cells_per_sample` | 2000 | a whole number | Passed to sketchKH as num_subsamples, lowered first to the smallest sample's count of included cells. Default 2000. [sketchKH's documentation](https://github.com/jranek/SketchKH#example-usage) |
| `subsample_seed` | 42 | a whole number | Passed to sketchKH as frequency_seed. Default 42. [sketchKH's documentation](https://github.com/jranek/SketchKH#example-usage) |
| `overwrite` | false | true or false | Draws a new subsample and replaces the subsample file with every embedding in it. Default off. |
| `n_workers` | Automatic | a whole number | Computes this many embeddings in parallel. Default Automatic, chosen from this PC's cores and free memory. |

## Export (`export`)

| Setting | Default | Takes | Effect |
|---|---|---|---|
| `name` | required | text | Names the export file, written as exports/&lt;name&gt;.h5ad or exports/&lt;name&gt;.csv in the results directory. Required. |
| `file_format` | h5ad | text | Writes an AnnData file (h5ad) or a CSV file (csv). Default h5ad. |
| `values` | zscores | text | Writes the measurements (measured), the z-scores (zscores) or both (both). Default zscores. |
| `corrected` | false | true or false | Writes the ComBat-corrected z-scores in place of the z-scores as built; refused with measurements alone. Default off. |
| `features` | every feature | a list of feature column names | Writes only these features. Default every feature. |
| `embeddings` | none | a list | Adds these embeddings of the subsample and limits the export to the subsampled cells still included. Default none. |
| `overwrite` | false | true or false | Replaces an export file of the same name and format. Default off. |

## Fine-tune Cellpose (`finetune`)

| Setting | Default | Takes | Effect |
|---|---|---|---|
| `n_epochs` | 100 | a whole number | Passed to Cellpose's training as n_epochs; must be 1 or more. Default 100. [Cellpose's documentation](https://cellpose.readthedocs.io/en/latest/api.html#cellpose.train.train_seg) |
| `wells` | every well | a list of wells | Trains on the corrected regions of these wells only. Default every well. |
