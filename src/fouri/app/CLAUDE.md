# fouri.app

Read with the root `CLAUDE.md` when a file under `src/fouri/app/` is read.

## Install, update and shortcuts

Lab members install the app by the README's steps; there is no installer and no setup script. uv and git are
installed first: the README's requirements name uv and link uv's documentation, with no command installing uv; Git for
Windows is installed by the user or IT, the README naming git only before its Linux and macOS steps. On Windows, in
PowerShell:

```powershell
git clone https://github.com/PurvisLabTeam/fouri-pipeline "$env:LOCALAPPDATA\fouri-pipeline"
cd "$env:LOCALAPPDATA\fouri-pipeline"
uv sync
uv run fouri-shortcuts
uv run fouri-update
```

On Linux and macOS (git on macOS from `xcode-select --install`):

```bash
git clone https://github.com/PurvisLabTeam/fouri-pipeline ~/.local/share/fouri-pipeline
cd ~/.local/share/fouri-pipeline
uv sync
uv run fouri-shortcuts
uv run fouri-update
```

To update, the app offers each newer release at start, or `uv run fouri-update` runs in the clone's directory
(`$env:LOCALAPPDATA\fouri-pipeline` on Windows, `~/.local/share/fouri-pipeline` on Linux and macOS; the copy's steps
are in the root `CLAUDE.md`, under the commands). `fouri/app/updates.py` holds the app's check: `find_offer(clone)`
runs `installed_release` and, for a clone at a release tag only, `newest_release`, both in a worker thread within
`GIT_TIMEOUT` (30 s), and gives `Offer(installed, newest)` when the newest release is higher, else None, on any error
and at the limit too; a clone on `main` or on a branch reads no remote. `fouri.app.state.find_update`, registered with
`app.on_startup`, sets `STATE.offer` from `find_offer(CLONE)`, `CLONE` being the clone holding `fouri`. `page_frame`
checks every second, on every page, for `STATE.offer` set and `STATE.offer_answered` false, and then opens the question
on that page: `Update available`, `A new version of fouri-pipeline (v1.1.0) is available.` over `Current version: v1.0.0.`, a
`Release notes` link to the release's page (`fouri.update.REPOSITORY` + `/releases/tag/` + the tag) in a new tab, Not
now and Update. Closing the dialog, by Not now or otherwise, sets `offer_answered`, and no page asks again until the
next start. Update is disabled while `run_going()`, its tooltip then reading `Cannot update while a run is in
progress.` (the tooltip sits on a `div` around the button, with `no-parent-event` while Update is enabled). Update
calls `start_update(CLONE, wait_for=os.getpid(), report=<app-data>/update.json, reopen=True)`, clears
`app.native.main_window`, so the native window closes with the app without its quit confirmation, and then calls
`app.shutdown()`; when `start_update` raises `OSError`, Update shows `Update not started: <reason>.` and keeps the app
open. `fouri.app.main` reads `read_outcome(<app-data>/update.json)` into `STATE.outcome` before `ui.run`, the file
deleted, a file that is not a JSON object of the four text keys deleted too; the first page built shows the outcome's
notification and clears `STATE.outcome`: `Updated from v1.0.0 to v1.1.0.`, `Already at v1.1.0, the newest release.`, or
the outcome's error, kept until closed. Every version the app shows carries its `v` (`v1.1.0`). The foot of the left
drawer shows `fouri-pipeline v1.0.0` (`shell.VERSION_LINE`, the version read with `importlib.metadata`).

`fouri-shortcuts` (`fouri.app.shortcuts`, a `[project.scripts]` console command) makes the 4i Pipeline shortcuts to
the launcher of the clone the command runs from (`.venv\Scripts\fouri-pipeline.exe` on Windows,
`.venv/bin/fouri-pipeline` on Linux and macOS), with the clone as working directory, replacing any already there:
`4i Pipeline.lnk` in the Start menu's Programs and on the Desktop on Windows, both directories found through
WScript.Shell (pywin32, a dependency on Windows only); `4i Pipeline.desktop` in `$XDG_DATA_HOME/applications` and in
the directory `xdg-user-dir DESKTOP` gives on Linux, the Desktop copy executable and marked trusted with `gio`;
`~/Applications/4i Pipeline.app` and a symbolic link to the bundle on the Desktop on macOS. The menu directory is
created when missing, a Desktop directory never; with no Desktop directory on Linux only the menu entry is written.
The command exits 1, writing no shortcut, on any other system or when the launcher is missing (`uv sync` writes it).

The lab's icon is in `src/fouri/app/icons/`, made once and committed: `fouri-pipeline.ico` (7 images, 16 to 256 px)
is the `.lnk`'s icon and the app's favicon in both modes on Windows (`ui.run(favicon=…)` in `fouri.app.main`), which
NiceGUI's native window sets on its title bar and taskbar button; `fouri-pipeline.png` (256 px) is the desktop
entry's `Icon=` on Linux and any other system, the app's favicon in both modes on every system but Windows and, in the
native window on Linux, pywebview's window icon (`app.native.start_args["icon"]`); `fouri-pipeline.icns` (made from
the `.ico` with Pillow) is copied into the bundle's `Contents/Resources/` and named in `CFBundleIconFile` on macOS,
and is the Dock icon of the app opened from the bundle; `fouri.app.main` sets no icon on macOS.
`fouri.app.shortcuts.icon_file` gives this system's file, found from `fouri/app/`'s own directory.

## Experiment page

- New experiment (`fouri.experiment_setup.new_config`) writes experiment.json in a results folder, which it creates when
  missing: every well with ND2 files, each with `sample_ID` 1 and no other metadata, `DEFAULT_CONDITION_COLUMNS`,
  `anchor_round` 0, the folder's name as `experiment_key` and the paths written as the page writes them (below). It
  refuses a folder that already has an experiment.json, an ND2 folder with no well's files, or an info_exp.csv that
  exists and can't be read. With no file at the info_exp.csv path, it writes one after experiment.json from
  `experiment_setup.rounds_from_nd2` (root `CLAUDE.md`, the inputs bullet), the rounds read before any file is
  written, so an ND2 file that can't be read refuses with `Not created: <reason>` and no file written. The box's
  tooltip reads `Left empty: info_exp.csv in the results directory, written from the ND2 files when missing`.
  `fouri/experiment_setup.py` holds what the page and `python -m fouri.run new` share and imports no NiceGUI:
  `new_config`, `path_entry`, `same_path`, `in_full`, `blank`, `as_sample_id`, `fill_sample_ids`, `split_wells`,
  `imported_rows`, `conditions_in`, `SAMPLE_ID`, `rounds_from_nd2` and Import CSV's two checks (`whole_id`,
  `import_refusal`, `CELL_PAGE_NAMES`, `PAGE_NAME`, `IMPORT_ID`, `RENAME_IN_CSV`); it imports `CONDITION`,
  `PLATE_ROW` and `PLATE_COLUMN` from `fouri.app.cells`, which imports no NiceGUI either.
- The rounds card is an AG Grid of the rounds: a Round column (`round_name`, holding the row-drag handle) and a column
  per channel (fields `c1`, `c2`, … with the channel as header), every cell editable, rows dragged into order
  (`rowDragManaged`), a selection column. Add round adds an empty row at the end; Delete round deletes the round
  ticked in the selection column and is disabled while none is ticked (`selectionChanged`, then
  `get_selected_rows`); the New channel box with Add channel refuses an empty name (`Name the channel.`) and a name
  already a channel (`There is already a channel "FITC".`). Each of these, and Save, first reads the rows back from the
  browser in display order (`get_client_data(method="filtered_sorted")`). The card is drawn whenever the rounds are
  read from info_exp.csv or, with no file at its path, from `rounds_from_nd2`, unsaved, whether or not the anchor
  round is one of them and whether or not the plate can be read; the anchor round is marked `(anchor)` only when it
  is one of the rows. With no file, the plate's place shows `No info_exp.csv at <path>. The rounds below are read from
  the ND2 files and not saved yet: type the antibody in each channel, then Save.`, the summary line says `from the ND2
  files`, and the derived-features card receives no rounds. An info_exp.csv that exists and can't be read keeps the
  message in the plate's place and no table. Save to info_exp.csv refuses, in order: an empty round name, a repeated
  round name, an empty or repeated channel, a round with no signal, a signal named twice in one round, a table with
  no round at `anchor_round`'s position, and, while the ND2 directory holds a well's files (`wells_in_data`), a round
  name no directory matches by `Round_<name>_` and a signal under a channel the first ND2 file (by name) of the first
  matching directory lacks. It then calls `changed_wells(exp, info=table)` and, when it names a well, shows a question, each
  well on its own line with its changed rounds (`B02: R1, R2`), Cancel writing no file; then writes through
  `io.write_info_file`, warns once of every round without `DNA` (`R1 and R3 have no DNA signal. …`), says `Saved
  info_exp.csv. The previous version is in info_exp.csv.bak.` (or `Saved info_exp.csv.` when there was none) and
  opens the experiment again from the file written.
- The details card (`wells.save_details`) writes `experiment_key`, `experiment_name`, `cell_type`, `passage`,
  `date_completed` and `notes`. The wells card (`wells.save_wells`) writes `well_list`, `well_metadata`
  (`metadata.table_to_config`) and `condition_columns`, and is refused while `check_metadata` finds an error or the
  table lists a well twice (`B02 is listed twice.`). The standard three keep their Condition ticks whatever their
  values; an added column with no value in any well is saved in neither. With no ND2 files found, wells can be removed
  but not added, and the two ND2 checks are skipped. Import CSV replaces only the CSV's own columns for the wells it
  lists (`experiment_setup.imported_rows`), a blank `sample_ID` cell read as no ID, so Save fills it as for any well
  without one. Before reading the CSV's values it refuses a new column named as one the cell pages use, a derived
  feature's name or a measured column, then calls `experiment_setup.import_refusal` for the sample IDs.
- The page keeps every sample ID already set, except one held by wells of two or more conditions (values in the
  condition columns): on Save the ID stays with the wells whose condition is unchanged since the last Save, or, when
  none or more than one of those conditions is unchanged, with the condition first in plate order, and is cleared on
  the others (`experiment_setup.split_wells` names them). The saved conditions are each well's condition values as
  experiment.json holds them, read again at Save (`wells.read_saved_conditions`); a well absent from them counts as
  changed. A sample ID may be typed in the table or imported (a whole number above 0; a cleared one counts as none). On
  Save, `experiment_setup.fill_sample_ids` gives each well with none, in plate order, the ID of the first well with the
  same condition, else one more than the largest ID in use; after the write a notification names the wells whose ID
  was split off (`Sample IDs changed: B09, C02, whose condition differs from the other wells with their ID.`).
- The derived-features section's Save refuses a name ending in `_covered`, a name `features.reserved_names` gives
  (measured columns, metadata columns as the cell table names them, `sample_ID`, `well`, `label`, `included`) whether
  or not a well is measured, and a column of the measured cells, as Build cell table does
  (`treatment: the cell table already has a column with this name.`).
- The app's Experiment page (`config_to_save` in `fouri/app/wells.py`, `path_entry` in `fouri/experiment_setup.py`;
  `config_to_save` reads experiment.json again before the paths card's keys are written over it) writes the results
  folder to the key it is read from on that PC (`mac_base_dir` on non-Windows if set, else `base_dir`), left out
  only when the same folder would be read without it (the folder holding the config, with no other key to
  take over: on non-Windows `mac_base_dir` stays while `base_dir` is set), and the ND2 folder and info_exp.csv as
  `paths.data`/`paths.info_file`, each left out when its box is empty or it is base_dir's own `data` or
  `info_exp.csv`, relative to `base_dir` when inside it, in full otherwise. A path typed without a drive or
  root is read as relative to the results folder.
- Every Browse opens the app's own picker (`fouri.app.dialogs`), in the app's window and in a browser tab: a
  listing of directories and, for a file, of the files with the suffix sought. Enter on a typed or pasted
  directory holding the file sought (`pick_file`'s `name`: experiment.json beside experiment.json, info_exp.csv
  beside each info_exp.csv box, matched without regard to case, the exact spelling first) selects that file; any
  other directory, typed or clicked, is listed. Import CSV seeks no name.

## Embedding page

- The set-up tab's ranking k box takes a whole number, 4 or more (`fouri.embedding.MIN_RANKING_K`). A k at or above
  the tab's cell count (the subsample's cells of the samples chosen, or cells per sample times samples with no
  subsample) is refused for the ranking and for Save with the step's message, rechecked on every change of the samples.

## Run page

- Before a run whose Convert images step has changed wells among those chosen (`fouri.preprocess.changed_wells`),
  the Run page shows a question naming each well's changed rounds, its hand-edited rounds and the outputs to
  delete, `This can't be undone.` in bold red, and Cancel and Delete and reconvert; Cancel starts no step, and
  Delete and reconvert starts the run with Convert images' `reconvert_changed` true.

## Choices kept between pages

The Run, Export, Models and Batch effects pages keep the choices made on them, saved or not, in `STATE.kept`
(`fouri.app.state.kept_choices(page)`, keyed `run`, `export`, `models` and `batch`), in memory only and never
written to disk. `open_experiment` empties `STATE.kept` when the file opened is not the open experiment's (another
`config_path`: the same file under another spelling, a mapped drive against its network path or other capitals on
Windows, counts as another) and keeps the choices when the same file is opened again, as after a Save. A new start
of the app begins with none.

- Run: the wells chosen, the steps ticked, each step's Overwrite and shown settings, and Parallel processes. On return
  a well no longer in the experiment is dropped, a new well is chosen, a setting no longer shown is dropped, a new
  setting is at its default, and a value no longer among a choice setting's options (a fine-tuned model deleted since)
  is at its default.
- Export: the settings Export would send, written on every change; on return the form is refilled through the
  path of Load settings (`_ExportPage.load`), which names the features and embeddings no longer present.
- Models: the wells chosen, reconciled as on the Run page, and Epochs as shown.
- Batch effects: Batch, Biology to keep and Log-transform intensities, written on every change; on return the page
  starts from the kept values before the saved set-up, a batch no longer offered falling back to `well` and a Biology to keep
  column no longer offered dropped.

## Saves of app keys

The Saves of the filters, the labels, the batch set-up and the embedding set-up write through
`fouri.app.state.save_app_value(exp, key, value)`, which reads experiment.json again, sets the one key under `app`
and saves through `save_config`; an `app` value that is not a mapping is refused with no write
(`experiment.json's app entry can't be read; nothing was saved.`).
