---
paths:
  - "src/fouri/{filters,labels,features,plots,run}.py"
  - "src/fouri/app/{rules,gates,gate_figures}.py"
  - "src/fouri/app/pages/{filters,labels}.py"
  - "tests/test_{filters,labels,run}.py"
---

# Filters and labels

Loaded with the root `CLAUDE.md` when a file matching `paths` is read.

## Saved rules in experiment.json

`app.filters` is a list of filter rules, each with `name`, `use` (the page's switch), `rule` and `feature` (a
column name such as `R0_DNA_total_nuc_protein`): `middle_percentiles` takes `low`/`high` as percentiles from 0
to 100, `robust_sd` takes `sds`, `between` takes `low`/`high` in the feature's own values, and `per_sample`
(optional, false when left out) judges each `sample_ID` on its own cells. `fouri.filters.saved_filters` reads
them, an empty list when either key is missing, and refuses two rules with one name. `app.labels` is a list of
label rules, each with `column` (the label's name, and the column it becomes), `use` and `rule`: a `threshold`
takes `feature`, one or two `cutoffs` and `classes`, one name more than the cut-offs (`set_on_samples` and `sds`
are the page's record of how the cut-offs were chosen; Build cell table ignores them); a `gates` rule takes `x`,
`y` and `gates`, each gate a `class`, a `shape` and `points`, [x, y] pairs in the features' own values: two
opposite corners for a `rectangle`, the outline (three or more) for a `freehand` (`x_log10` and `y_log10` are
the page's record of whether each axis was drawn on log10, a value on such an axis saved as 10 to the value
drawn; Build cell table ignores them). A threshold and a gates rule alike may hold `cells_per_well`, the page's
record of the cells per well its threshold or gates were drawn from, beside `set_on_samples`, `sds`, `x_log10` and
`y_log10`; Build cell table ignores it, and the page opens a label without it at 2,000. `fouri.labels.saved_labels`
reads them the same way and refuses two labels with one column.

## Build cell table

- Build cell table (`run.build_cell_table(exp, filters=(), labels=())`) refuses, before reading any cell data, a
  derived feature named with the suffix `_covered` or with a name `features.reserved_names` gives (the measured
  columns, every metadata column as the cell table names it, `sample_ID`, `well`, `label`, `included`). The table
  holds every metadata column of the experiment, empty for a cell whose well has no value in it. It applies the saved
  filters named in its
  `filters` setting after the derived features and the removal of the cells an artifact mask covers, so a
  filter may use a derived feature, and adds the result as the column `included`.
  `fouri.filters.keep` works out one rule on every cell left in the table by itself: the percentiles (numpy's
  linear ones) and `robust_sd`'s median and median absolute deviation (times 1.4826) come from the cells with a
  value, per `sample_ID` when `per_sample` is set (it changes nothing for `between`), both bounds are kept, and
  an empty or infinite value is never kept. `apply_filters` checks every rule before working any out, then
  returns `included` (true where every rule keeps the cell) and each rule's count of the cells it leaves out on
  its own, whatever the others do. Build cell table refuses, before writing anything, a name no saved filter
  has, a feature the table lacks, or a rule that can't be applied (unknown kind, missing field, bad bounds,
  `per_sample` without a `sample_ID` column or while a measured well has no sample ID, the message naming neither
  the wells nor the filter); it says each rule's count and the total kept. With no names every cell is included and
  nothing is said about filters. `fouri.app.rules.kept_cells` returns the per-sample refusal as for any rule it
  cannot apply; the Filters page shows the refusal on that rule, and Explore states that the filter can't be
  applied.
- Then Build cell table applies the saved labels named in its `labels` setting (`fouri.labels`) to every cell,
  included or not, each as a column named as the label's `column`: a category with the classes in saved order,
  every one listed even with no cell in it, and no value for a cell in no class. `label_cells` splits a
  threshold as `features.threshold_labels` does: with one cut-off, below it the first class and at or above it
  the second; with two, below the lower the first, from the lower to the upper both kept the second, above the
  upper the third. Gates are tried in saved order and a cell takes the first that holds it: a rectangle holds
  the cells between its corners on both axes, both bounds kept, a freehand gate those inside its outline as
  matplotlib's `Path` finds them; gates with one class name form one class. An empty or infinite value gives
  no class. `apply_labels` checks every rule before working any out; Build cell table refuses, before writing
  anything, a name no saved label has, a feature the table lacks, a label named as a column the table already
  has, or a rule that can't be applied (unknown kind, missing field, no cut-off or more than two, classes not
  one more than the cut-offs, no gate, an unknown shape, a rectangle without two corners, a freehand gate with
  fewer than three points, a point that isn't two finite numbers); it says each label's cells per class and in
  no class. Given no names, `named_filters` and `named_labels` return no rules without reading the saved ones,
  so a mistake in saved rules stops only a run that names some. The run record's settings name the filters and
  labels applied.

## Threshold helpers for the app

- For the app: `features.suggest_cutoffs` (Otsu, two-cut Otsu, the valley of the smoothed curve, on cells
  within `sds` SD of the mean, 3 by default; `middle_values`, `curve_range` and `plot_threshold_histogram`
  take the same `sds`), `features.threshold_labels(values, cutoffs, classes)` (the classes are the label's
  names; `fouri.labels` uses it) and `plots.plot_threshold_histogram` (plotly; the cut-off lines are its only
  shapes, so a page can make every shape draggable, and the Otsu–valley band is a trace).
- `plot_threshold_histogram` draws `bins` bars across the opening x range, `bins` one of `BIN_COUNTS` (16, 32,
  64, 128, 256, 512 and 1,024), `DEFAULT_BINS` (256) by default; any other value is refused with `ValueError`
  before the values are read. A slider under the x axis title holds a step per count of `BIN_COUNTS`, labeled
  with the count and opening on the step of `bins` (readout `Bins: 256`); each step restyles, in the browser,
  only the histogram trace's `xbins.size`, to the opening range's width over the count. The suggested
  cut-offs are computed on fixed bins (`_OTSU_BINS`, 1,024) and the kernel density estimate, never on `bins`,
  so the suggestion lines, the band and the subtitle stay as drawn at every step. Each trace has a uid of ASCII
  letters, digits and hyphens alone: `cells` for the histogram, `otsu-valley-gap` for the band, and each
  suggestion trace the method's entry in `SUGGESTION_UIDS` (`otsu`, `otsu-2-cut`, `valley`). On each redraw
  plotly.js 4.1's `Plots.cleanPlot` joins the uid of each trace leaving the figure into the CSS selector `.cb`
  followed by the uid; a uid making no valid selector (a comma, a colon) raises `SyntaxError` and leaves the plot
  half redrawn until the page is reloaded.
- The Labels page draws its threshold histogram and suggestions, and its gates scatter and guide lines, from
  `fouri.features.stratified_rows(wells, shown, cap)`: every well with a shown cell (a cell shown with a finite
  value of the feature, or drawable on both axes as set) gives the smaller of Cells per well (2,000 by default,
  `DEFAULT_CELLS_PER_WELL`) and the smallest such well's count, drawn at random with seed 0 (`STRATA_SEED`), one
  generator drawing the wells in plate order; a well with no shown cell is left out and named under the plot, and a
  well of a sample not chosen is neither drawn nor named. The cells line says the count per well; the class shares
  and counts still come from every shown cell.
- The Labels page moves a cut line along x only, whether the line or either end was dragged: the relayout's
  `shapes[i].x0`, or `shapes[i].x1` when the relayout has no `x0` for that index (a drag of the top end), gives
  the new cut-off, and the redraw stands the line vertical at the plot's full height; until the release plotly
  draws the line where the mouse moves it. A relayout giving neither for any index (a zoom) changes no cut-off.
- The Labels page reads `plotly_restyle` on the threshold histogram. A slider step's `xbins.size` sets the page's
  bin count to the count of the slider step whose size is nearest, and the stored figure's bar width and slider
  position to that step. A legend click's `visible` adds each suggestion clicked, mapped back from the trace's uid
  through `SUGGESTION_UIDS`, to the page's hidden suggestions (`legendonly` or false) or removes it (true), a list
  of values applied to the trace indices in turn, cycling; the band's and the histogram's indices are passed over.
  The bin count and the hidden suggestions are kept while the page is open, across cut-line moves, features, labels
  and the color mode, and every histogram drawn takes the bin count as `bins` and the hidden suggestions as
  `legendonly`; the page opened again draws 256 bars with every suggestion shown. While Otsu or Valley is hidden,
  the band is hidden and the subtitle's part `Otsu and valley … apart` is left out; a click that hides or shows the
  band sends only the band's visibility and the subtitle, through `run_plot_method`'s `restyle` and `relayout`, the
  zoom kept and the figure not recomputed. The histogram's legend does not isolate: `legend.itemdoubleclick` is
  `toggle`, so a double-click toggles that entry alone, reported as a single click is. A chosen cut-off hidden
  through the cut-off's legend entry is not kept: plotly reports that click as `plotly_update`, which NiceGUI 4.0.0
  does not forward, and the next redraw shows the line again.
- The gates scatter (`fouri.app.gate_figures.gate_figure`) gives each trace a uid of ASCII letters, digits and
  hyphens alone: `class-` followed by the hex of the class name's UTF-8 bytes for each class (`class-4731` for
  `G1`), `no-class` for the cells in no gate, `guide-x` and `guide-y` for the Otsu lines. The layout's `uirevision`
  (`x|y|log_x|log_y`) keeps each legend choice by trace uid across redraws on the same axes: a class or guide line
  hidden stays hidden when a gate is added, renamed or deleted, and a renamed class is shown again.
