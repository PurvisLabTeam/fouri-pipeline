# 6. Export the cells and read the history

This stage writes the included cells to an AnnData or CSV file in `exports/`, and lists every run of the experiment.

## Export

1. On the Export page, type a **Name** and choose **AnnData (.h5ad)** or **CSV**.
2. Choose the **Values**: **Measurements**, **Z-scores** or **Both**. **ComBat-corrected z-scores** exports the corrected z-scores.
3. Keep **All features** on, or turn the switch off and choose the **Features**. Choose **Embeddings** to add the embedding coordinates; with embeddings, the export holds only the subsampled cells.
4. Click **Export**. The Run page shows the progress.

The page states the number of cells the export will hold and the filters the cell table was built with. **Exports** lists the files in `exports/`; **Load settings** refills the form with the settings of an earlier export, and **Delete** removes a file.

Each cell of the export carries its well, its position, the well's metadata and the label columns, then the features chosen:

- **AnnData (.h5ad)**: one observation per cell. `.obs` holds the well, the position, the metadata and the labels; `.X` holds the measurements with **Measurements**, the z-scores with **Z-scores** or **Both**, and with **Both** the measurements are also in the layer `measured`; `.obsm` holds the coordinates of each embedding chosen, and `.uns["export"]` the settings of the export with the number of cells exported and excluded by the filters.
- **CSV**: one row per cell, for a spreadsheet. The columns are the well, the position, the metadata and the labels, then the measurements named as the features, then the z-scores named `<feature>_zscore`, then one column per axis of each embedding chosen.

An export of the same name replaces the earlier file only after the page shows a question, **Replace exports/<name>?**.

Check before moving on: the new file is listed under **Exports** with its number of cells, its size and the time written.

## History

The History page lists every run of the experiment, newest first, in the **Runs** table: **Started**, **Steps**, **Wells**, **Result**, **Duration** and **Notes**.

1. Click a run to show its steps: **Step**, **Result**, **Duration**, **Failed** (the wells or embeddings that failed) and **Error** (the reason given by the step).
2. Click the run again to hide its steps.

The same record, with each run's settings and the 4i Pipeline version, is kept in `run_record.jsonl` in the results directory, so a result can be traced to the run that made it.

Check before moving on: each run of the earlier pages is listed, and a failed step names the wells that failed.

Next: [7. Run the steps from a command line](7-command-line.md)
