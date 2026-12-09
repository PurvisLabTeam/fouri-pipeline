# fouri.viewers

Read with the root `CLAUDE.md` when a file under `src/fouri/viewers/` is read.

- Hand-work viewers live in `fouri/viewers/`. `base.BaseViewer` (abstract) opens napari with a docked panel: well and
  round dropdowns, a ▲▼◀▶ pad, the viewer's own tools, Undo and Save, and a shortcut list; it binds the keys in
  `KeyboardShortcuts` (Up/Down round, Left/Right well, Shift for first/last, Ctrl+Z, Shift+S; napari 0.9 already uses
  Ctrl+S and most bare letters) and shows prompts in the canvas text overlay. Subclasses fill hooks (`_build_layers`,
  `_tool_widgets`, `_round_choices`, `_load_well`, `_load_round`, `save`, `undo`, `_extra_keys`, whose keys replace the
  base keys of the same name), and may fill `_extra_shortcuts` (lines added to the shortcut list), `_extra_pickers`
  (dropdowns placed under Round), `_step_vertical` (the ▲▼ buttons; a round step by default), `_navigation_shortcuts`
  (the shortcut list's key lines), `_start_round` (the round to open on when none is asked for; the first round offered
  by default) and `_unsaved_rounds` (the rounds with unsaved edits; none by default). Before a well switch (arrows, pad
  or dropdown) and before its window closes, the base frame asks Save, Discard or Cancel when `_unsaved_rounds` names
  any, naming them; a round switch shows no question, except in a viewer with `asks_on_round_switch` set (the alignment
  viewer). After Save or Discard on closing, the editor closes the window itself, so napari's own close question
  doesn't follow (napari's Ctrl+W and Ctrl+Q still ask theirs first). When Save is chosen and the save raises, the
  rounds stay unsaved and the switch or the close does not happen: the window stays open, with the reason in the prompt
  (`Not saved: <reason>. The window stays open.` on closing). A well or round switch that raises any error while
  loading leaves the old one on screen, picker and editor both, and puts the reason in the prompt.
  `alignment.AlignmentViewer` checks Align rounds'
  transforms and aligns rounds by hand: it starts each round from its saved transform or from none (a round beyond the
  saved transforms file, added after Align rounds ran, has none), clicks snap to cell
  centers, Fit (Shift+F) needs 3 pairs with two clicks a third of the image apart. A Fit made since the round's last
  Save or load and not saved counts the round shown as unsaved (`unsaved_fit`), so a well switch, a round switch, a
  change of Start from and closing the window show the Save, Discard or Cancel question; Cancel keeps the Fit (and puts
  Start from back), and Discard drops the Fit. Save of a round beyond the file adds unaligned rows up to it
  (`align.save_manual_transform`). A round the viewer
  doesn't offer (the anchor, or one the well lacks) opens its first round instead, with the reason in the prompt.
  `segmentation.SegmentationViewer` checks and corrects the segmentation masks of every round, opening on the anchor:
  each of the round's channels is an image layer in gray, napari's default (`R2 DNA`), DNA shown to start, the signals
  shown and a colormap chosen for a signal kept across round and well switches, under the round's masks drawn as cyan
  and green outlines 2 px wide or, with `Masks` set to `Fill` in the panel, as a fill at 0.5 opacity, paintable in both
  (`R2 masks`, one Labels layer per round, each with its own Undo, emptied when a well opens), each channel's contrast
  opening at its 1st and 99.5th percentiles, its slider ranging over the image's own minimum to maximum. In the pan tool (the default) or the pick tool a click selects a cell and
  Shift+click adds or removes one, drawn white in the `selected cells` layer; a drag pans, and Escape or a click on the
  background clears the selection (in the paint, fill and polygon tools Escape stays napari's own). Delete deletes the
  selected cells, Shift+M merges them into the first one's number when they form one group touching at a side or a
  corner, Shift+N paints a new cell with the next free number, and the brush and eraser widen and trim cells. An undo
  (Ctrl+Z) or a redo (Ctrl+Shift+Z, both bound by the editor on each round's masks layer) marks the round as edited,
  after a Save included, so Save writes the round again and leaving shows the question. Save writes every round edited
  through `io.write_tiff`, first keeping each one's Cellpose original; when the write fails, a Cellpose original copied
  by that Save is removed and the error is shown. `artifacts.ArtifactViewer` is the editor for painting artifact masks
  by hand on every round of the well, opening on the anchor: per channel of the round shown, an image layer in gray,
  napari's default (`R2 CyclinD1`), the painted artifacts (`R2 CyclinD1 artifacts`, one number per artifact, a red fill
  at 0.5 opacity; one Labels layer and one Undo history per channel of each round, emptied when a well opens) and the
  final mask drawn as a red 2 px outline (`R2 CyclinD1 grown`). The edited channel, the one painted, is chosen in a
  `Channel` dropdown under Round, with Up and Down (Shift for the first and last channel) and the ▲▼ buttons; Page Up
  and Page Down switch rounds (Shift for the first and last round) and Left and Right wells, the shortcut list saying
  so. Only the edited channel's three layers are shown. On a round or well switch the same signal stays chosen when the
  new round has it, else the alignment channel is chosen; the alignment channel is chosen at opening. napari's layer
  list and new-layer buttons are hidden (the viewer buttons, home included, stay), and the edited channel's artifacts
  layer is kept active: any other layer made active, by napari's Ctrl+Up or Ctrl+Down included, is replaced by it, so
  napari's own paint, fill, erase and polygon tools (keys P, F, E, 3; Z for pan) always show in the layer controls. The
  panel's `Colormap` sets the edited channel's image colormap, kept per signal across round and well switches (gray at
  first), and `Contrast` its contrast limits, each image opening at its 1st and 99.5th percentiles, the slider ranging over the
  image's own minimum to maximum. Three read-only
  layers are kept across round and well switches: `other channels`, the union of the round's other channels' final
  masks as a red 2 px outline at 0.5 opacity, shown whichever channels are shown and redrawn when one of them regrows
  or the edited channel changes; `cells`, the anchor's nuclei after `clear_border` moved into the round shown, as cyan
  outlines 2 px wide or, with `Cells` set to `Fill` in the panel, as a fill at 0.4 opacity (`Off` hides the layer), and
  none when the count line gives a reason (the count still uses each nucleus and its ring); `other rounds`, the union
  of every other round's channels' final masks as saved, moved into the round shown through both rounds' transforms by
  way of the anchor's frame (nearest pixel), as an orange 2 px outline rebuilt on a round switch and after a Save; the
  `Other masks` checkbox shows or hides `other channels` and `other rounds` together. A line in the panel names the
  rounds left out of `other rounds`: `Other rounds' masks not drawn for R3 (not aligned) and R5 (masks file can't be
  read).`, ending ` Run Align rounds on B02.` when a round named is not aligned, `Other rounds' masks not drawn: B02
  has no alignment. Run Align rounds on B02.` without a transforms file and `Other rounds' masks not drawn: R2 is not
  aligned. Run Align rounds on B02.` when the round shown is not aligned; a round with no `.npz` adds no mask and is
  not named, and with no round left out the line is hidden. Click, Shift+click, drag and Escape select as in the
  segmentation editor; Delete deletes the selected artifacts. A paint, fill or polygon tool paints with the next free
  number, one above the channel's highest. napari 0.9 emits a Labels layer's paint event once per stroke, at the
  mouse's release, and once per polygon, when it closes; the editor then numbers the stroke: its pixels touching no
  artifact keep the number (or take the next free one when the number already belongs to an artifact not touched by the
  stroke); touching one artifact, 8-connected (at an edge or a corner), they take its number; touching several, all
  merge into the lowest number, which keeps its spread and pad. The renumbering is appended to the stroke's own undo
  item, so one Undo (Ctrl+Z) removes the stroke with its numbering and one Redo (Ctrl+Shift+Z) restores both. A new
  artifact starts at spread 0 and pad 0, whatever its channel's values in the `.json`; one joining an artifact takes
  that artifact's values. Rectangle and Ellipse, the panel's only tool buttons, add a Shapes layer named `shapes` and
  make it active, the edited channel unchanged; the shape finished is filled into the edited channel's artifacts as
  painted pixels (`Shapes.to_masks`, cut at the image's border with no error) and numbered as a stroke, the `shapes`
  layer is removed, and the edited channel's artifacts layer is active again in the tool it had. A `shapes` layer left
  without a shape is removed when another layer is selected, and on a round or well switch. A polygon, rectangle or
  ellipse is kept as drawn, no fit applied, and its artifact (the one it joined, when it touches one) becomes the
  selected artifact, so one press of Fit to signal fits that artifact; one Undo removes the shape with its numbering.
  The prompt of a selection reads `Selected artifact 5 in DNA. Shift+click more, Delete to delete them, move Spread and
  Pad, or press Fit to signal.` Fit to signal (tooltip `Keeps the pixels more than 3 noise widths above the local
  background.`) fits the selected artifacts of the edited channel, or with none selected every artifact of the edited
  channel, in one undo item; an artifact losing every pixel is left unchanged and named (`Fitted artifacts 2, 5 in
  CyclinD1 to the signal. Artifact 7 has no pixel above the local background and is unchanged.`;
  `CyclinD1 has no artifacts to fit.`). Spread (0–6) grows an artifact into the touching 4-connected regions of pixels
  more than 7 − spread noise widths above the local background (`artifacts.excess_over_background`,
  `artifacts.grow_artifacts`; 0 grows no region) and Pad (0–20 px) dilates the grown artifact; both set the selected
  artifacts, or with none selected every artifact of the round shown in every channel, leaving each channel's own
  spread and pad as its `.json` has them. Each artifact keeps its own spread and pad. Smallest artifact kept (px),
  from 0 to 200, excludes smaller painted artifacts from the final mask; each round keeps its own, saved in the `.json` as `min_size`
  beside `edited` and read when the round opens (25 when absent, as in a `.json` written by Find artifacts); the slider
  shows the round shown's, and a change regrows the round shown and marks it unsaved (`_unsaved_rounds` compares the
  size with the saved one); a `min_size` other than a whole number from 0 to 200 refuses the round as an unreadable
  `.json`. Each artifact of the round shown keeps its own final mask (`_grow_artifact`: `artifacts.grow_artifacts` for
  one artifact, the artifact's bright regions labeled in a window widened until the regions lie inside the window); an
  edit rebuilds only the artifacts changed by the edit, read from the edit's undo item (numbering, Fit to signal,
  Delete, Undo and Redo included), then the channel's final mask, its outline and the count within the changed region,
  and sends only that region to napari (`_show_region`, napari's partial Labels refresh);
  `test_partial_regrow_matches_the_full_one` holds the final mask equal to `grow_artifacts` on the whole channel. The
  `selected artifacts` layer is left untouched while no artifact is selected. On a 13,736 px image (B02's DNA tiled 2
  by 2) a stroke takes about 11 ms from the write to the drawn outline, 1.5 s in v1.0.0. This relies on napari 0.9's
  Labels internals (`_undo_history`, `_redo_history`, `_slice.image.view`, `_raw_to_displayed`,
  `_accumulate_updated_slice`, `_partial_labels_refresh`), to check when napari is upgraded. The line under the sliders
  counts the anchor's cells left after `clear_border` with a nucleus or ring (Measure cells' default width and gap)
  touching, once moved into a round, that round's final mask in any channel: the round shown as grown now, the other
  rounds as saved. Without a transform for a round, anchor labels, or usable masks files in another round, the line
  gives the reason in place of the count. Save first runs any numbering and regrow still queued from the last stroke,
  so the saved final mask includes the last stroke, then writes every round edited: the `.json` with `edited` true, the
  round's `min_size`, each channel's spread and pad as its file had them and each artifact's under `artifacts`, then
  the `.npz` with `outlines_` and `final_` per channel, both through `io.atomic_write`; when the `.npz` write fails,
  the round's previous `.json` is written back, or the new one removed when the round had none, and the error is shown.
  Find artifacts never replaces such a round. A round with an `.npz` lacking outlines for a channel or holding an array
  of another shape, or with an unreadable `.json`, is refused and never written over. The panel is docked as its Qt
  widget (`panel.native`) inside a `QScrollArea`, scrolling when the window is shorter than the panel, so each editor's
  window fits a 1,080 px screen: napari resets a docked magicgui panel's dropdowns whenever a layer is added, removed
  or renamed, which would empty the round list. The alignment editor, its window titled `Manual alignment`, no
  longer uses Affinder, whose 0.5.0 calls `viewer._canvas_size`, removed in napari 0.9.
- `python -m fouri.viewers alignment --config <experiment.json> --well B02 [--round R2]` opens one viewer as
  its own program (the names are `EDITORS` in `viewers/__main__.py`: `alignment`, `segmentation` and `artifacts`) and waits until its window closes, as the
  app's Review page will start it: exit code 0 when the window is closed, 2 for an unknown editor or a well not
  in the experiment, 1 when the viewer can't be opened (no experiment.json, a well whose files won't load).
