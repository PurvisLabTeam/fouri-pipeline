# Tutorial

The 4i pipeline converts the stitched ND2 images of a 4i experiment to measurements per cell, and then to a cell table with filters and labels, ComBat-corrected z-scores, PHATE and UMAP embeddings and exported files. The first six pages follow the app's pages in the order of an experiment, and the seventh gives the same steps from a command line.

1. [Set up an experiment](1-set-up-an-experiment.md): New experiment, the paths and the anchor round, the wells with their metadata and sample IDs, the derived features.
2. [Run the steps and review the results](2-run-and-review.md): the Run and Status pages from Convert images to Find artifacts, the napari editors, fine-tuning Cellpose, Measure cells.
3. [Build the cell table, filters and labels](3-cells-filters-labels.md): Build cell table, Explore, Filters, Labels & gates, with a filter and a label worked through on synthetic cell data.
4. [Correct batch effects](4-batch-effects.md): what batch correction does, the variance explained by batch and the batch classifier before and after ComBat, and the Batch effects step.
5. [Embed the cells](5-embedding.md): the Embedding set-up and the feature ranking, the Embedding step, and the view of each embedding.
6. [Export the cells and read the history](6-export-and-history.md): the Export page and the History page.
7. [Run the steps from a command line](7-command-line.md): a new experiment, a step with its settings, the reconversion of changed wells, the status of each well, the fine-tuned models, a napari editor.

## Reference

- [The experiment file](reference/experiment-file.md): every key of `experiment.json`, and the format of the saved filters, labels, embedding set-up and batch set-up.
- [Step settings](reference/step-settings.md): each step's settings at the command line and in the app, with the default, the values taken and the effect.

The install and update steps are in the repository's [README](../README.md#install).
