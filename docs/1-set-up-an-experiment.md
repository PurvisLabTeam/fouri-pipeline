# 1. Set up an experiment

The Experiment page writes `experiment.json` in the results directory. It includes the input paths, the anchor round, the wells with their metadata and the derived features, which are read by every step.

## Experiment

The results directory holds `info_exp.csv` and the `data/` directory of ND2 files, or both are stored elsewhere and chosen below. The format of `info_exp.csv` is given in the repository's [README](../README.md#the-results-directory).

To open an existing experiment, type the path of its `experiment.json`, or of the directory holding the file, in the **experiment.json** box and press Enter, or click **Browse**. To start a new experiment:

1. On the Experiment page, click **New experiment**.
2. In **Results directory (holds experiment.json)**, type the full path or click **Browse**. Leave **ND2 directory** and **info_exp.csv** empty when `data/` and `info_exp.csv` are in the results directory.
3. Click **Create**. The app writes `experiment.json` with every well that has ND2 files, each with sample ID 1.

<img src="images/experiment-new.png" alt="Experiment page: the New experiment dialog" width="560">

Once the experiment is open, the **Experiment** section shows **Raw images (ND2 directory)**, **Round list (info_exp.csv)**, **Results directory** and **Anchor round**, the round every other round is aligned to (the first round by default). After a change, click **Save to experiment.json**; the previous version is kept as `experiment.json.bak`.

Check before moving on: the **Rounds** section lists every round of `info_exp.csv` with the signal in each channel, and the **Plate** section shows every imaged well. A problem with `info_exp.csv` is stated in place of the plate.

<img src="images/experiment-rounds.png" alt="Experiment page: the Rounds section" width="1000">

## Experiment details

Optionally fill in **Experiment key**, **Name**, **Cell type**, **Passage**, **Date completed** and **Notes**, then click **Save details**.

## Wells and metadata

This section sets the wells of the experiment and the metadata of each well. It shows a plate, a box per metadata column and a table with one row per well.

A new experiment starts with three metadata columns: `treatment`, `dose` and `treatment_time`. A column with **Condition** checked defines the conditions: wells with the same values in every such column belong to one condition.

<img src="images/experiment-wells.png" alt="Experiment page: the Wells and metadata section" width="1000">

1. To include or exclude a well, choose **Include or exclude wells** and click the well. Dashed wells have no ND2 files.
2. To fill in metadata, choose **Select wells to fill in**, click the wells of one condition, type the values in the boxes and click **Apply to N selected wells**. Repeat for each condition. Values can also be typed in the table.
3. To add a column such as `cell_line`, type the name in **New column** and click **Add a column**; check **Condition** when the column distinguishes conditions.
4. Click **Save wells and metadata**.

On Save, the app assigns the sample IDs:

- A well without a sample ID receives the ID of the other wells of its condition, or a new ID when its condition has none.
- When wells of two or more conditions share an ID, the ID stays with one condition, and the other wells receive an ID as above.
- A notification names the wells whose ID changed.

To give replicates of one condition separate IDs, type the IDs in the table's `sample_ID` column, as whole numbers above 0. A typed ID is kept while only wells of one condition hold it.

**Export CSV** and **Import CSV** move the metadata to and from a spreadsheet, in the format given in the repository's [README](../README.md#the-metadata-csv).

Check before moving on: each well on the plate should be colored by its sample ID, and pointing at a well shows its metadata.

## Derived features

A derived feature is computed from measured features, such as the ratio of two signals. Build cell table computes the derived features; the section checks each formula once Measure cells has run (page 2).

1. Click **Add a feature** and type a **Name** and a **Formula**, for example `R0_pRB_nuc_mean / R0_RB_nuc_mean`. **Insert a column into the selected formula** lists the column names.
2. Click **Save to experiment.json**.

Under each formula, the section states the number of cells the formula was computed for. A formula marked in red is invalid and will be rejected at Save.

Next: [2. Run the steps and review the results](2-run-and-review.md)
