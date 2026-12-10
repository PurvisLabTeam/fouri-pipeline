# fouri-pipeline

[![Checks](https://github.com/PurvisLabTeam/fouri-pipeline/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/PurvisLabTeam/fouri-pipeline/actions/workflows/checks.yml) [![codecov](https://codecov.io/gh/PurvisLabTeam/fouri-pipeline/branch/main/graph/badge.svg)](https://codecov.io/gh/PurvisLabTeam/fouri-pipeline)

`fouri-pipeline` is the Purvis lab's image-analysis pipeline for iterative indirect immunofluorescence imaging (4i). The pipeline converts the stitched ND2 images to per-cell feature tables, an AnnData file and PHATE and UMAP embeddings. Every step can be started via a GUI app or a [CLI command](docs/7-command-line.md), and each step runs as a separate program.

## Requirements

- **OS:** Windows, macOS, or Linux.
- **GPU:** A CUDA GPU is optional, but segmentation steps will need a manual override to run on CPU and will take significantly longer.
- **Environment:** [Astral uv](https://docs.astral.sh/uv/) is required to sync the environment for this package.

## Install

The commands below can be used to install the app and do not need admin privileges.

### Windows

In PowerShell:

```powershell
git clone https://github.com/PurvisLabTeam/fouri-pipeline "$env:LOCALAPPDATA\fouri-pipeline"
cd "$env:LOCALAPPDATA\fouri-pipeline"
uv sync
uv run fouri-shortcuts
uv run fouri-update
```

### Linux and macOS

Git must be installed first. Then, in a terminal:

```bash
git clone https://github.com/PurvisLabTeam/fouri-pipeline ~/.local/share/fouri-pipeline
cd ~/.local/share/fouri-pipeline
uv sync
uv run fouri-shortcuts
uv run fouri-update
```

`uv sync` creates the Python environment of the app inside the clone. `uv run fouri-shortcuts` creates the program's shortcuts:

| System  | Shortcuts                                                           |
|---------|---------------------------------------------------------------------|
| Windows | `4i Pipeline` in the Start menu and on the Desktop                  |
| Linux   | `4i Pipeline` in the applications menu and on the Desktop           |
| macOS   | `4i Pipeline.app` in `~/Applications` and a link on the Desktop     |

`uv run fouri-update` checks out the newest release of the app and syncs the environment for it. The update runs in a separate process and prints its progress in the same terminal; the install is complete when the last line, `Updated from …` or `Already at …, the newest release.`, is printed.

## Update

At each start, the app checks for a newer release. When a newer release exists, the app names the installed and the newer version, links the release notes, and offers **Update** and **Not now**:

- **Update** closes the app, updates the copy, and opens the app again on the new release. On Windows, a console window shows the progress of the update; on Linux and macOS, the progress is written to `update.log` in `~/.local/share/4i Pipeline`. Update is not available while a run is going.
- **Not now** closes the question until the next start of the app.

To update from a terminal, run `uv run fouri-update` in the clone's directory (`$env:LOCALAPPDATA\fouri-pipeline` on Windows, `~/.local/share/fouri-pipeline` on Linux and macOS) and wait for the last line.

An update is refused when a file of the app has been edited in the clone, and the refusal names the files. An update that fails partway returns the copy to the release it was on and names the step that failed. Running `uv run fouri-shortcuts` again replaces the shortcuts.

## Starting the app

Open the 4i Pipeline shortcut, or run `uv run fouri-pipeline` in the clone's directory.

## Reporting a problem or requesting a feature

New issue, on the repository's [Issues](https://github.com/PurvisLabTeam/fouri-pipeline/issues/new/choose) page, offers two forms: **Bug report**, for a step, page or editor that fails or gives a wrong result, and **Feature request**. The bug report holds the version shown at the foot of the app's page list, the steps before the problem, the expected and the obtained result, and the error message; screenshots are pasted or dragged into any box. Opening an issue requires a GitHub account.

## The results directory

Each experiment has one results directory, the directory holding `experiment.json`:

```
<results directory>/
    experiment.json        written by the Experiment page; experiment.json.bak is the previous version
    info_exp.csv           the signal of each channel in each round; info_exp.csv.bak is the previous version
    data/                  one directory per round (Round_<name>_...) holding the Well<W>_....nd2 files
    output_df/             round tables and transforms
    output_images/         one TIFF per channel of each round
    segmented/             segmentation masks
    masks/                 artifact masks
    cell_data/             one table of measurements per well
    exports/               files written by the Export page
    fullest_df.csv  standard_adata.h5ad  standard_adata_sub.h5ad
    run_record.jsonl       one record per step run
```

`info_exp.csv` and `data/` are the inputs; the steps create all other directories and files.

`info_exp.csv` has one row per 4i round. The first column is the round name. Every other column is named after an optical configuration of the ND2 files, and each cell holds the signal (antibody or stain) imaged with that configuration in that round, empty when unused:

```
round,DAPI,FITC,Cy3,Cy5
R0,DNA,pRB,RB,
R1,DNA,p21,cMyc,CyclinD1
```

`info_exp.csv` is written in the Rounds section of the Experiment page, or by hand, for example in Excel. When the file does not exist, New experiment writes it from the ND2 files: one row per round directory, one column per channel, and `DNA` under the channel whose name contains `DAPI`, the other cells empty for the antibodies. Each Save in the Rounds section keeps the previous file as `info_exp.csv.bak`.

Every channel of an ND2 file requires a column. Every round requires exactly one channel holding the alignment signal (`DNA` by default), and a round may not name the same signal twice. The round directory in `data/` is found by `Round_<name>_` in the directory name, and the ND2 file of a well by `Well<W>_` in the file name. For example:

```
data/
    Round_R0_DNA_pRB_RB_CDK2/
        WellB02_ChannelDAPI_4i,AF488,AF568,AF647_Seq0036.nd2
    Round_R1_DNA_CDK4_E2F1_CyclinA2/
        WellB02_ChannelDAPI_4i,AF488,AF568,AF647_Seq0036.nd2
```

An ND2 directory or an `info_exp.csv` stored outside the results directory is set on the Experiment page.

## Workflow

The pages in the app's navigation follow the order of an experiment:

1. **Experiment**: create the experiment with New experiment, which writes `experiment.json` and, when missing, `info_exp.csv` in the results directory; then type the signal of each channel of each round in the Rounds section, and set the wells, their metadata, the condition columns, the sample IDs, the anchor round and the derived features.
2. **Run**: Convert images, Segment nuclei, Align rounds and Find artifacts, on the wells chosen. **Status** shows the progress of each step in each well.
3. **Review in napari**: check and correct the segmentation masks in the Segmentation editor and the alignment in the Alignment editor, and paint artifact masks in the Artifacts editor.
4. **Run**: Measure cells, then Build cell table.
5. **Explore**, **Filters** and **Labels & gates**: plot the cells and define filters and labels; run Build cell table again to apply the filters and labels switched on.
6. **Batch effects**: compare the variance explained by batch and save a ComBat set-up; run the Batch effects step to apply the correction.
7. **Embedding**: set up the PHATE and UMAP runs; run the Embedding step to compute the embeddings.
8. **Export**: write the included cells to an AnnData file (`.h5ad`) or a CSV.

On **Models**, Fine-tune trains a copy of Cellpose-SAM on the regions corrected in the Segmentation editor, for use under Segment nuclei's Model setting. **History** lists every run of the experiment.

The step-by-step tutorial is in [docs/README.md](docs/README.md): one page per stage of an experiment, from New experiment to Export.

## Running a step again

- Convert images, Segment nuclei, Align rounds, Find artifacts and Measure cells fill in the missing outputs. A stopped run resumes at the missing outputs, and rounds added at the end of `info_exp.csv` are processed without repeating the earlier rounds.
- Overwrite on a step card repeats the step on the wells chosen and replaces the outputs.
- Manual work is kept. Segment nuclei does not replace a round saved in the Segmentation editor, and Find artifacts does not replace a round saved in the Artifacts editor, whether Overwrite is on or off. Align rounds keeps a manual alignment unless Overwrite is on.
- Build cell table and Batch effects replace their outputs in every run. Build cell table removes the corrected z-scores: run Batch effects after each Build cell table, and Embedding with Overwrite on to draw a new subsample.
- When `info_exp.csv` changes for rounds already converted (a round renamed, moved, removed or given other channels or signals), Convert images rejects the well. The Run page shows a question naming the changed rounds, the manually edited rounds and the outputs to delete; Delete and reconvert deletes the outputs and converts the well again.

## The files a run writes

`{well}` is the well name (`B02`) and `{NNN}` the round's position in `info_exp.csv`, counted from `000`.

| Step                             | Files                                                                         |
|----------------------------------|-------------------------------------------------------------------------------|
| Convert images                   | `output_df/round_table_{well}.csv`, `output_images/{well}/Round_{round_name}_well{well}_{signal}.tif` |
| Segment nuclei, Segmentation     | `segmented/{well}/labels_{well}_round_{NNN}.tif`; `cellpose_original/` beside the masks holds the masks before manual edits |
| Align rounds, Alignment          | `output_df/tmat_{well}.npy`                                                   |
| Find artifacts, Artifacts        | `masks/{well}/masks_{well}_round_{NNN}.npz` and `masks_{well}_round_{NNN}.json` |
| Measure cells                    | `cell_data/cell_data_{well}_df.csv`                                           |
| Build cell table                 | `fullest_df.csv`, `standard_adata.h5ad`                                       |
| Batch effects                    | `layers["combat"]` and `.uns["batch_effects"]` in `standard_adata.h5ad`       |
| Embedding                        | `standard_adata_sub.h5ad`                                                     |
| Export                           | `exports/<name>.h5ad` or `exports/<name>.csv`                                 |
| Every step                       | a started and an ended line in `run_record.jsonl`                             |

For analysis:

- `fullest_df.csv` holds one row per cell not covered by an artifact mask: the measurements in their own units, the derived features, the metadata of the well, `included` (false for a cell excluded by a filter) and one column per label.
- `standard_adata.h5ad` holds the same cells. `.X` holds the z-scores, computed with the mean and SD of the included cells; `.obs` the well, the metadata, `included`, the labels and the position of each cell; `.var` the round, signal and measure of each feature; `layers["combat"]` the ComBat-corrected z-scores after Batch effects.
- `standard_adata_sub.h5ad` holds the subsample with every measurement, each embedding in `.obsm` and the settings of each embedding in `.uns["embeddings"]`.
- `exports/` holds the files of the Export page: the included cells only, with the features and values chosen.

## The metadata CSV

The wells' metadata can be filled in outside the app. Export CSV, on the Experiment page's Wells and metadata card, writes `well_metadata.csv` in the results directory with the included wells; Import CSV loads a CSV. The CSV has one row per well:

```
well,treatment,dose,treatment_time,sample_ID
B02,control,0,96h,
B03,abema_fulv,100nM,96h,
```

- `well` is the only required column; `B2` and `B02` are both accepted.
- `sample_ID` is optional, a whole number above 0. At Save, each well with a blank sample ID receives the ID of the wells with the same condition, or a new ID.
- Extra columns (for example `replicate` or `cell_line`) are kept as metadata columns and reach `.obs`. Tick Condition for a column defining a condition.
- Import CSV includes the wells listed and replaces the values of the CSV's columns for those wells; the other wells and columns are unchanged.
