# 2. Run the steps and review the results

This stage runs the image-processing steps of the pipeline, from the ND2 files to one table of measurements per well, and the review of their results in napari.

## Run: from the ND2 files to the masks

1. On the Run page, choose the wells in the **Wells** section by clicking them, or with **All**, **None** or **Condition only**.
2. Check **Convert images**, **Segment nuclei**, **Align rounds** and **Find artifacts**. **Settings** under a step holds the step's settings.
3. Click **Run**. The **Progress** section shows a bar per step with the time left, and the log; **Stop** ends the run and keeps the outputs of the wells already finished.

<img src="images/run-steps.png" alt="Run page: the Wells section and the first four steps" width="576">

The steps run in the order listed. Segment nuclei runs on a CUDA GPU: the line under the step names the GPU or reads **No GPU found**. Without a GPU, Run shows a question first, and **Run on the CPU** segments on the CPU, which takes much longer. Find artifacts currently writes empty masks; artifacts are painted in the Artifacts editor, below.

A step skips the wells and rounds already completed unless the step's **Overwrite** setting is on. When `info_exp.csv` has changed for rounds that were already converted, Run shows a question naming the outputs that will be deleted by the change; **Delete and reconvert** deletes them and converts the well again.

Check before moving on: the Progress section reads **Finished: all wells complete.** A well whose run failed is shown in red in the log, and the other wells continue regardless.

## Status

**Steps completed per well** shows, for each well and step, the rounds completed out of the rounds listed in `info_exp.csv`; **Whole experiment** shows Build cell table, Batch effects and Embedding. Click **Refresh** after a run ends to get the most up-to-date view.

<img src="images/status.png" alt="Status page: the steps completed per well" width="1290">

## Review in napari

**Open** starts an editor in a napari window on the chosen **Well**. In every editor, Left and Right change the well, Ctrl+Z undoes the last edit and **Save** (Shift+S) writes the rounds edited.

- **Segmentation**: check the nucleus masks of every round; Up and Down change the round. Click a cell to select it and Shift+click to add more; **Delete cell** (Delete), **Merge cells** (Shift+M) and **New cell** (Shift+N) correct the masks, and napari's brush and eraser reshape a cell.
- **Alignment**: the anchor round is magenta and the round to fix green; Up and Down change the round. Click a cell in the anchor round, then the same cell in the other round. After three or more pairs spread across the image, click **Fit** (Shift+F), then **Save** when the cells line up.
- **Artifacts**: in the channel chosen under **Channel**, paint over artifacts with napari's paint, fill and polygon tools, or with **Rectangle** and **Ellipse**. Up and Down change the channel, and Page Up and Page Down the round. **Fit to signal** trims each painted artifact to the bright signal, **Spread** grows the artifact into the bright signal around it, and **Pad (px)** widens the artifact. The line under the sliders counts the cells the masks cover, which Build cell table removes.

Segment nuclei and Find artifacts never replace a round saved in an editor, and Align rounds keeps a manual alignment unless Overwrite is on.

## Models

Cellpose can be fine-tuned on the corrections saved in the Segmentation editor.

1. On the Models page, the **Cellpose** section states the corrected regions saved.
2. Choose the wells, set **Epochs** and click **Fine-tune**; the Run page shows the progress. Fine-tuning needs a CUDA GPU.
3. On the Run page, choose the fine-tuned model in the **Model** setting of Segment nuclei.

## Run: Measure cells

1. On the Run page, check **Measure cells**. Turn **Overwrite** on for wells corrected in an editor since an earlier Measure cells run.
2. Click **Run**.

Measure cells measures every channel of every round in each nucleus of the anchor round and in a ring of cytoplasm around the nucleus. A cell touching an image edge or a blank area of the montage is excluded; the log states the count per well.

Check before moving on: the Status page shows Measure cells complete in every well.

Next: [3. Build the cell table, filters and labels](3-cells-filters-labels.md)
