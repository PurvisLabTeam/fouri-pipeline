# 5. Embed the cells

This stage produces `standard_adata_sub.h5ad`: a subsample of each sample's included cells, with every measurement and the PHATE and UMAP embeddings computed on the subsample.

The screenshots on this page show the published data of page 3.

## Embedding: set up an embedding

On the Embedding page, open the **Set up an embedding** tab.

1. In **Features for the neighbor graph**, choose the features that define which cells are neighbors, or use **All** or **None**. Leave out DNA and EdU to keep them as an independent check on the embedding.
2. Choose the **Samples**.
3. Under **Embeddings to make**, check **2D** or **3D** for PHATE and for UMAP and set their settings. A box takes one or more values separated by commas, and one embedding is made per combination.
4. Click **Save set-up**.

<img src="images/embedding-setup.png" alt="Embedding page: the Set up an embedding tab with the feature ranking" width="1354">

Data: Stallaert et al., The structure of the human cell cycle, Cell Systems 13, 230–240 (2022), [doi:10.1016/j.cels.2021.10.007](https://doi.org/10.1016/j.cels.2021.10.007)

The settings boxes are parameters of PHATE and UMAP, described in their documentation. For PHATE, **neighbors**, **diffusion time t**, **gamma**, **decay** and **PCA components** are `knn`, `t`, `gamma`, `decay` and `n_pca` of [`phate.PHATE`](https://phate.readthedocs.io/en/stable/api.html). For UMAP, **neighbors**, **smallest distance** and **distance metric** are `n_neighbors`, `min_dist` and `metric`, described in [UMAP's basic parameters](https://umap-learn.readthedocs.io/en/latest/parameters.html).

The features are ranked on the subsample, so the first time the tab states **No subsample yet**: run Embedding once (below). The tab then ranks the chosen features with DELVE's feature selection: the chosen features define each cell's neighbors, **Neighbors (k) for the ranking** sets how many, and each feature receives a Laplacian score for how smoothly it varies between neighbors, a lower score meaning a smoother feature. **Top-ranked features to use (one or more)** sets how many of the top-ranked features each embedding uses, and **Embeddings to compute (uncheck to skip)** lists each embedding with an estimated time. After Batch effects, **Values** chooses **Original** or **ComBat-corrected** values. Save the set-up again after a change.

DELVE: Ranek et al., DELVE: feature selection for preserving biological trajectories in single-cell data, Nature Communications 15, 2765 (2024), [doi:10.1038/s41467-024-46773-z](https://doi.org/10.1038/s41467-024-46773-z)

## Run: Embedding

1. On the Run page, check **Embedding**; the step states the number of embeddings set up. The step's settings are **Cells per sample** and **Subsample seed**.
2. Click **Run**.

With **Overwrite** on, Embedding draws a new subsample and replaces the embeddings; with Overwrite off, the step reuses the subsample. Turn Overwrite on after each Build cell table.

## Embedding: view embeddings

On the **View embeddings** tab:

1. Choose the **Embedding**.
2. Under **Color by**, choose a **Marker** and its **Measure**, or a **Group**. **Corrected values** colors the cells by their ComBat-corrected z-score.
3. For a 3D embedding, **Box shape** sets the axes to a **Cube** or to the **Data proportions**.

<img src="images/embedding-view.png" alt="Embedding page: the View embeddings tab with a PHATE embedding colored by cycA" width="1354">

The **Record** lists the settings the embedding was made with: method, dimensions, top N, the method's settings, chosen features, samples, values, ranking k, seeds, and the features used with their scores. **Chosen features** and **Features used** show the number of features; a click lists them, one per line, each with its column name in brackets, **Features used** adding each feature's score.

Check before moving on: the **Embedding** list holds each embedding set up, and the **Record** of each names the features and samples chosen.

Next: [6. Export the cells and read the history](6-export-and-history.md)
