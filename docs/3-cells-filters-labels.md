# 3. Build the cell table, filters and labels

This stage produces the cell table, `fullest_df.csv` and `standard_adata.h5ad` in the results directory, with a column `included` set by the filters and one column per label.

The examples and screenshots on this page show published data: the two control wells, A14 and A15, of a 4i experiment on the human cell cycle, 8,850 cells in all.

## Run: Build cell table

1. On the Run page, check **Build cell table**. The step names the filters and labels switched on, none at first.
2. Click **Run**.

Build cell table combines the measured wells, adds each well's metadata and the derived features, and removes every cell covered by an artifact mask. The z-scores in `standard_adata.h5ad` leave out a feature without a value in an included cell, or with one value across all included cells. The log names the wells not measured yet, the cells removed and the features left out of the z-scores.

## Explore

Explore plots the same cells as the cell table, read from the measured wells, so the page can be used before Build cell table runs.

1. Choose the plot: **Histogram**, **Scatter**, **Density**, **Violin plot** or **Well map**.
2. Choose **Feature (x)** and, for a plot of two features, **Feature (y)**: a signal, a shape or a derived feature, then for a signal its **Measure**: nucleus mean, ring mean, nucleus total or nucleus / ring.
3. Under **Color by**, choose a **Feature** or a **Group**, such as the condition or the well. **Group by**, **Split each group by** and **One plot per group** divide the plot by group.

<img src="images/explore.png" alt="Explore page: a histogram of DNA content" width="1354">

Data: Stallaert et al., The structure of the human cell cycle, Cell Systems 13, 230–240 (2022), [doi:10.1016/j.cels.2021.10.007](https://doi.org/10.1016/j.cels.2021.10.007)

**Cells shown**, at the top of the controls, chooses the cells plotted: **Kept by filters** plots the cells included by the filters switched on, and **All cells** adds the cells the filters exclude and the cells under an artifact mask. **log10 x**, **log10 y** and **Hide the lowest and highest 0.5 %** change the axes; the last hides the lowest and highest 0.5 % of the values on each axis plotted, under either choice of **Cells shown**. The Labels & gates page has the same **Cells shown**.

## Filters

A filter keeps the cells whose value of one feature lies in a range.

1. Click **Add a filter**, type a **Name** and choose the **Feature** and **Measure**.
2. Choose the rule: **Keep the middle percentiles** (**Lowest %** and **Highest %**), **Keep within N robust SDs of the median** (**SDs**) or **Keep between two values** (**From** and **To**). Check **Per sample** to compute the range on each sample's cells separately.
3. Switch **Use** on and click **Save filters**.

The page states the cells each filter leaves out and the cells included by every filter switched on. Excluded cells stay in the cell table with `included` set to false; Batch effects, Embedding and Export use only the included cells.

Example: to exclude the 1 % of cells with the lowest and the 1 % with the highest DNA content, add a filter named `DNA content`, choose the feature DNA with the measure nucleus total, choose **Keep the middle percentiles**, and set **Lowest %** to 1 and **Highest %** to 99. On the example data the filter leaves out 178 of the 8,850 cells.

<img src="images/filters.png" alt="Filters page: the DNA content filter and its histogram" width="1354">

## Labels & gates

A label adds a column of classes to the cell table, from cut-offs on one feature or gates on two. Each label has a tab; **+ New label** starts one.

1. Type the **Name of the label column**.
2. Choose **One feature** for cut-offs or **Two features** for gates, and set them as below.
3. Switch **Add to cell table** on and click **Save label**.

For cut-offs, choose the **Feature** and the **Samples that set the cut-offs**; the cut-offs apply to every cell. **Two cut-offs (3 classes)** makes three classes in place of two. Drag a cut line along the histogram, or click a suggestion button (Otsu, valley) above **Class names**. Type a name for each class.

For gates, choose the **x** and **y** features, each with **log10**. To draw a freehand gate, drag around the cells on the plot and release the mouse button to close the gate. To draw a rectangle, choose **Draw rectangle** in the plot's toolbar and drag from one corner to the opposite corner. To change a gate, delete it and draw it again. Gates can also be made from thresholds: check **Suggest a threshold on each axis (Otsu)**, choose the split in **Split at the thresholds into** and click **Make gates**. Type a name for each gate: gates with one name form one class, and a cell in overlapping gates takes the first gate's class.

Each plot draws at most **Cells per well** cells (2,000 by default) from every well, at random; the class shares under the plot count every cell shown.

Example: to label each cell's cell-cycle phase by DNA content, click **+ New label**, type `cycle_phase` as the **Name of the label column**, choose **One feature**, and choose the feature DNA with the measure nucleus total. Check **Two cut-offs (3 classes)**, click the suggestion **Otsu, 2 cut** to set the two cut-offs computed by Otsu's method, and name the classes `G1`, `S` and `G2/M`: cells below the first cut-off are G1, cells between the cut-offs S, and cells above the second cut-off G2/M. On the example data the shares under the plot read G1 69.2 %, S 13.6 % and G2/M 17.2 %.

<img src="images/labels.png" alt="Labels & gates page: the cycle_phase label with two cut-offs on DNA content" width="1354">

## Run: Build cell table again

1. On the Run page, check that the Build cell table step names the filters and labels to apply.
2. Check **Build cell table** and click **Run**.

Check before moving on: the log states the cells each filter leaves out, the cells included, and each label's cells per class. On the example data, the log reads `DNA content: left out 178 cells of 8,850.` and `'cycle_phase': G1: 6,092, S: 1,178, G2/M: 1,580.`, the classes counted over every cell, included or not.

Build cell table replaces both files at every run and removes the ComBat-corrected values: run Batch effects after each Build cell table (page 4).

Next: [4. Correct batch effects](4-batch-effects.md)
