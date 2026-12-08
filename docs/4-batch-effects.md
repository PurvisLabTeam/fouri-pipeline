# 4. Correct batch effects

This stage measures how much of each feature's variation comes from the batch rather than from the biology, and writes ComBat-corrected z-scores of the included cells to `standard_adata.h5ad`.

## What batch correction does

A batch is a group of cells processed together: a well, a plate row or column, or a replicate stained or imaged on another day. Differences in staining, imaging or plate position shift the measurements of a whole batch, so cells of one condition differ between batches for technical reasons alone.

ComBat estimates, for each feature, a shift of the mean and a scaling of the variance per batch, and removes them. The conditions named under **Biology to keep** are protected: ComBat compares batches only within each condition, so the differences between conditions, such as a treatment and its control, are kept. A condition present in one batch only gives no comparison and is left out of the correction.

The examples and screenshots on this page show the published data of page 3, with the two control wells as the two batches.

## Batch effects

1. Choose the **Batch**: `well`, `plate row`, `plate column` or a metadata column that is not a condition column, such as a replicate.
2. Choose the **Biology to keep**: the condition columns whose differences ComBat keeps.
3. Leave **Log-transform intensities** on to correct each channel's nucleus mean, ring mean and nucleus total on a log scale; ratios and shape features are corrected as measured.
4. Click **Save set-up**.

**Conditions and their batches** lists each condition with the batches holding it. A condition in one batch only is left out of the metrics and the correction; batches sharing no condition are corrected separately, and the page names them.

The **Before correction** section states, for the cells included by the filters switched on:

- **Median variance explained by batch**: for each feature, the share of the variance between batches in the total variance, computed within each condition; the median over every feature. **Features over 10 % variance explained by batch** counts the features above 10 %.
- **Batch classifier balanced accuracy**: a random forest is trained to predict each cell's batch from the features, and the balanced accuracy is the fraction of cells assigned to the right batch, averaged over the batches. Chance is 1 divided by the number of batches; an accuracy above chance means the batches can be told apart.
- **Median variance explained by condition**: the same share for the conditions instead of the batches, the biology to keep.

Check before moving on: a classifier accuracy at most 5 percentage points above chance means no batch effect to correct, and the page then states that correction is not recommended. A warning that a condition's share of one batch's cells is under half its share of another batch's means ComBat may make the conditions appear further apart than they are.

## Run: Batch effects

1. On the Run page, check **Batch effects**; the step states the saved set-up.
2. Click **Run**.

## Batch effects after the correction

Back on the Batch effects page, the **After correction** section gives the same metrics on the corrected z-scores.

<img src="images/batch.png" alt="Batch effects page: the set-up, the metrics before and after correction, and the first two figures" width="1354">

Data: Stallaert et al., The structure of the human cell cycle, Cell Systems 13, 230–240 (2022), [doi:10.1016/j.cels.2021.10.007](https://doi.org/10.1016/j.cels.2021.10.007)

The **After correction** section shows the saved correction only while the page's set-up matches the one the step ran with. The app states what a good correction does: it lowers the variance explained by batch and the batch classifier balanced accuracy, and keeps the variance explained by condition.

**ComBat on shuffled batches** is a reference score: the classifier accuracy after ComBat is run on batches shuffled within each condition. ComBat rescales the variance of each batch, which alone makes batches easier to tell apart. On a feature whose spread comes mostly from a few extreme cells, the rescaling also narrows the typical cells of one batch, and a classifier detects the difference. The reference score measures that effect on its own.

The figures, below the sections:

- **Variance explained by batch, 15 most affected features**: the share for each of the 15 features with the largest share, before and after correction.
- **Batches told apart, per condition**: the classifier's balanced accuracy for each condition before and after correction and with ComBat on shuffled batches, against chance.
- **Values per batch, five most affected features**: the z-scores of each batch before and after correction, for one condition chosen under **Condition**.
- **ComBat's adjustment, 15 most adjusted features**: the mean change ComBat made in each batch, in standard deviations, for the 15 features changed most.

On the example data, the median variance explained by batch falls from 0.33 % to 0.00 %, and the features over 10 % from 8 of 196 to 0 of 196. The batch classifier balanced accuracy falls from 100 % to 93 %, against 78 % with ComBat on shuffled batches and a chance of 50 %.

Embedding and Export can use the corrected values (pages 5 and 6). Build cell table removes them: run Batch effects after each Build cell table.

Next: [5. Embed the cells](5-embedding.md)
