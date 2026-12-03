# CS224W Project: GNN Event Detection on a Real Electric Grid

Stanford CS224W, Fall 2026, Project Type 1 (Real-World Applications of GNNs)

**Authors:** Valen Wardak and Landon Choy

## What this project does

We test whether a graph neural network (GNN) that knows the wiring of a real distribution grid detects switching events better than the same model without the graph. The data is the SoCal 28-Bus dataset from Caltech: 28 buses, 22 metered, ten-second synchrophasor readings, time-varying topology, and operator-logged switch and breaker events used only for evaluation.

**The data.** The SoCal 28-Bus dataset makes this test possible on a working grid [1, 2]. It describes a Southern California distribution network with 28 buses, arranged in two normally separate radial circuits with mixed generation and loads. A bus is a point of the grid where lines, transformers and loads are joined. A meter is a device that measures the voltage and the current at one bus. The authors of the dataset placed a meter at every bus where power is fed in or drawn out [1]. While the network has 28 buses, it only has 22 meters that directly measure the voltage and the current. At the other six buses, power only passes through, and they have no meter. Our models work with the 22 meters. Each of them reports three-phase voltage and current phasors, measurements of magnitude and angle, every ten seconds. We use 751 days of readings from August 2023 to September 2025. Our models see these meters and their electrical connections as a graph.

## Links

- Colab notebook `socal_train.ipynb`, the record of every experiment: https://colab.research.google.com/drive/1LZmGPDH-w6ATtNQFHQ0aBHwSW6Sakdpe?usp=sharing
- This repository: https://github.com/valenwardak/cs224w-socal28-gnn

## Results

The record of every experiment is the Colab notebook `socal_train.ipynb`, linked above. Its Step 142 is the freeze note: it labels every group of results and checks every score file behind the final tables. The figures below are taken from the notebook's final tables (Steps 136 to 142), from the tables of the three starting points (Steps 97, 115 and 116), and from two steps added after the freeze note as supplements (Steps 143 and 144).

**Scoring version 1 was fixed on November 5, 2026, after the first test results had been seen. The primary reporting rule was completed at Step 86 with the own-slots rule.** Results scored before that date (the milestone report) are exploratory. The primary reporting count is the grid statistic with each detector scored on its own time slots and thresholds set on the quiet validation block of February 2025 (`score_grid_own.json`). The own-slots rule was chosen at Step 86, after results under the shared-slots rule had been seen. Every run in the final tables was scored under the primary count after that. Runs that had been trained and examined earlier and were scored again under it are marked as not new evidence.

**Architectures (Step 136).** Five learned models on the time-indexed meter graph, each at three random starting points: a GRU with no graph, and GCN, GAT, GraphSAGE and TAGConv. Under the primary count every model catches one of the seven scored episodes in magnitude mode and one to three in angle mode. No graph model is repeatedly better than the GRU on false alarms per day or episodes caught. The GCN raises more false alarms per day than the GRU in magnitude mode at all three starting points (0.50, 0.61 and 0.52 against 0.44, 0.48 and 0.50). GAT raises more angle false alarms per day than the GRU at all three starting points (1.23, 1.02 and 0.62 against 0.65, 0.71 and 0.41). No other difference between a graph model and the GRU repeats. Persistence raises 0.47 false alarms per day in magnitude mode and 1.56 in angle mode. The physics baseline alone caught none of the episodes it could watch.

**Per-era calibration (Steps 119 and 136, sensitivity analysis).** The alternative calibration sets the thresholds of the 2023 event blocks on the quiet block of November 2023. It changes the thresholds of the 2023 event blocks only. The 2024 event block and the 2025 quiet period keep the February 2025 calibration. In magnitude mode every one of the five learned models catches one of the seven episodes under the primary count, and one or two under the per-era count. Their false alarms per day on the event blocks rise at every starting point, from between 0.11 and 0.22 to between 0.44 and 94.6. In angle mode the direction is the opposite. Every learned model catches the same number of episodes or fewer, and its false alarms per day on the event blocks fall at every starting point (GCN: from 12.1, 29.8 and 14.4 to 9.1, 25.3 and 10.5). The ordinary GCN runs of the graph alternatives in Step 119 show the same two directions.

**Hidden-meter models (Steps 118 and 139).** A masked model forecasts one meter whose own readings are hidden from it. With the graph's connections the median angle error on the hidden meter is about 12 degrees (12.6, 12.5 and 12.1 at the three starting points for the GCN, 12.5, 12.3 and 11.8 for TAGConv). With no connections it is about 90 degrees (90.1, 90.2 and 89.6). This holds at all three starting points for both layers. The magnitude error is mixed. These forecast errors are from the January 2024 validation block, the measure fixed before any run was trained. The alarm results of the masked models on the test blocks show more time in alarm than the ordinary models and no repeated gain in episodes caught.

**The same comparison on test data (Steps 97, 115 and 116, supplementary).** The supplementary tables of the three starting points hold the hidden-meter forecast error of the GCN on the test blocks. With the graph's connections the median angle error on the quiet test period is 25.9, 21.8 and 21.2 degrees at the three starting points. With no connections it is 89.9, 90.0 and 90.1 degrees. On the event blocks it is 21.8, 21.2 and 20.4 degrees with connections against 90.0 without. The test data therefore gives the same answer as the validation block. On the quiet test period both graph alternatives have a lower median angle error than the current graph at every starting point (sender gating 18.4, 17.6 and 17.6 degrees, electrical weights 18.4, 17.9 and 17.8 degrees). The average magnitude error is lower with connections at every starting point. The median magnitude error is mixed. These statistics were added after the validation medians had been seen, so they stand beside the planned comparison and not in its place. TAGConv and the runs with random connections have no such table on the test blocks.

**Random connections (Step 143, supplementary).** A hidden-meter GCN was trained with random connections, with the same number of edges as the real graph, at three starting points. On the January 2024 validation block its median angle error is 17.3, 19.0 and 13.5 degrees. The real connections give 12.6, 12.5 and 12.1 degrees and no connections about 90 degrees. The real wiring is better than random wiring at all three starting points, and any connections are far better than none. The magnitude median is not repeated in either direction.

**Graph alternatives (Step 118).** Sender gating (a meter without usable history sends no message) and electrical edge weights (the coupling through the lines and transformers instead of 1.0) were compared with the current graph. In the ordinary task, neither graph alternative showed a repeated improvement over the current graph. In the masked task, sender gating caught more episodes at every starting point but raised more false alarms. Electrical weights reduced angle false alarms at every starting point, although the gain in episodes caught did not repeat at all three.

**Neighbor-angle input (Step 137).** Giving the GCN the difference between each meter's voltage angle and its wired neighbors' angles did not catch more episodes. Its failure analysis found that most of its magnitude alarm time under the channel statistic falls in 13 days, July 29 to August 10, 2025, on four meters.

**Case studies (Step 140).** Episode 8 (November 14, 2024, 07:09 UTC) is caught by every model at all three starting points in magnitude mode. Episode 3 (September 26, 2023) is caught in angle mode by every model, by GAT at all three starting points. The learned models missed episodes 1, 2, 4 and 7. Nearby meters had good forecast coverage in episodes 1 and 4. In episode 2, both nearby meters had forecasts in only 6 of 66 slots. In episode 7, nine of ten had forecasts in all six available slots out of 67. In the 13 days of July 29 to August 10, 2025 no change is recorded in the event table or the switch records. The readings moved: egauge_3's current channels rose from medians of 44, 41 and 31 A to 127, 119 and 117 A and returned afterward. At the same time egauge_4 delivered no readings, egauge_10 41 percent of its slots, egauge_11 and egauge_12 about 17 percent, and the physics estimator had no valid value in the whole stretch. The hidden-meter case (egauge_5 on January 14, 2024, chosen by a rule fixed in advance) shows 10.9 to 11.3 degrees median angle error with connections against 88.0 to 91.8 without, for all twelve masked runs.

**Combined detector (Step 141, exploratory).** The ordinary model and the hidden-meter model of one layer are combined slot by slot, with no new threshold. The rule "both over their thresholds in the same slot" lowers false alarms per day against the ordinary model alone at all three starting points, for both pairs and both modes (GCN, magnitude: 0.14, 0.05 and 0.22 against 0.50, 0.61 and 0.52). In magnitude mode the GCN pair catches the same episode as the ordinary model alone at all three starting points. The TAGConv pair catches it at the first starting point only. In angle mode both pairs catch fewer. The rule "either one" raises false alarms at all three starting points.

**The measures the proposal named (Step 144, supplementary).** The step reports the forecast errors RMSE and MAE, precision, recall and F1, the conformal error limits and a slot-level AUROC for the five ordinary models and persistence. In the slot-level AUROC against the quiet test period, all four graph models are above the GRU at all three starting points, in magnitude mode and in angle mode (magnitude: GRU 0.69, 0.71 and 0.71, GCN 0.76, 0.78 and 0.73). Against the other slots of the event blocks every model lies between 0.49 and 0.59. On the quiet test period the magnitude RMSE of the GCN, GAT and TAGConv is higher than the GRU's at all three starting points. On the quiet test period, GraphSAGE's angle RMSE is lower than the GRU's at all three starting points, while GCN's and GAT's are higher at all three.

**Scope.** The log contains eight episodes with 34 recorded changes. Seven episodes, containing 32 changes, were scored. Episode 6, dated February 1, 2024, was excluded because its entry gives a date without a usable time of day. All seven scored windows fall fully inside their test blocks. Every model has three training repeats. A direction counts as repeated only when it holds at all three.

## Dataset

- [1] Y. Xie, L. Werner, K. Chen, T.-L. Le, C. Ortega, S. Low. Synchrophasors and Synchrowaveforms for the Distribution Grid: The SoCal 28-Bus Dataset. arXiv:2504.06588, 2026. https://arxiv.org/abs/2504.06588
- [2] Y. Xie et al. SoCal 28-Bus Dataset. IEEE DataPort, 2026. DOI 10.21227/hsfq-fq78. https://dx.doi.org/10.21227/hsfq-fq78
- Caltech repo with the API client: https://github.com/caltech-netlab/digital-twin-dataset

The data is not stored in this repo. Each team member downloads it with the scripts here, which produce identical files and folder layout for everyone.

## Pipeline

1. Download: `main_socal.py` pulls raw phasor CSVs from the Caltech API into `data/`.
2. Preprocess: `main_preprocess.py` turns the raw files into aligned, masked Parquet tables in `data/processed/`, plus the event table and a coverage report.
3. Split: `main_splits.py` writes `splits.json` and `splits_v2.json`, the fixed train / validation / test blocks that every later script reads.
4. Physics baseline: `main_physics.py` runs a least-squares state estimator with no learning over any window or split and writes a residual per ten-second slot under `data/processed/`, one folder per run (`--out-dir`). `main_signsearch.py` tests the current directions of a configuration on training weeks. `main_physicsfeatures.py` exports the residuals of both circuit sides as `<YYYY-MM>_physics.npz` next to the feature files. `main_physicsscore.py` scores the physics baseline alone as an event detector.
5. Feature tables: `main_features.py` exports the processed tables as compact monthly files in `data/features/` for training on Colab. `main_latefeatures.py` adds the late-capture files the neighbor-angle input needs.
6. Graph: `main_graph.py` writes the grid's electrical graph to `graph.json`, which every GNN loads. `main_metergraph.py` derives the meter graph `graph_meters.json` from it, `main_metergraphs.py` writes the time-indexed meter graph `graph_meters_periods.json`, one edge set per distinct wiring over the record, and `main_electricalweights.py` writes `graph_meters_periods_pu.json`, the same graph with electrical edge weights.
7. Learned models: `main_gru.py` (no graph) and `main_gnn.py` (graph: GCN, GAT, GraphSAGE or TAGConv by `--kind`, and `main_gcn.py` runs it with the GCN default) train on Colab from `data/features/`, a graph file and a splits file, and write a residual per slot, meter, and channel. `main_maskpopulation.py` counts the targets masked forecasting can use before a masked model is trained.
8. Scoring: `main_score.py` turns any run's residuals into event-detection scores with one fixed procedure, for the model and for the persistence baseline alike.

## Step 1: get access (once per person)

Access is granted per person and tied to your GitHub account.

1. Submit the request form: https://forms.office.com/r/Ds6rKEtyTV
2. Use your own name and your own GitHub username.
3. Wait for approval. It has taken from a few hours to a few days.

## Step 2: install

```bash
git clone https://github.com/valenwardak/cs224w-socal28-gnn.git
cd cs224w-socal28-gnn
pip install -r requirements.txt
```

`dataset_api_client.py` is Caltech's client, copied unchanged from their repo. Python 3.10 or newer is required.

## Step 3: download the raw data

From inside the repo folder:

```bash
python main_socal.py
```

The first run opens a browser to sign in with GitHub and saves `dataset_api_credentials.json` next to the scripts. Never commit that file (it is in `.gitignore`).

Defaults: phasors for the 22 meters in `meters.txt` (egauge_3 through egauge_24), August 1, 2023 through September 3, 2025, into `data/`. The script requests one meter and one month at a time. If a request fails it retries, then falls back to one channel at a time, then splits the date range in half down to a single day. Rerunning skips anything already marked `DONE`. A folder that exists without `DONE` is never touched.

Options: `python main_socal.py --help`

| Option | Default | Meaning |
|--------|---------|---------|
| `--start-date` | `2023-08-01` | First day, inclusive |
| `--end-date` | `2025-09-03` | Last day, inclusive |
| `--output-dir` | `data` | Folder for downloaded data |
| `--meters-file` | `meters.txt` | One meter name per line |
| `--data-type` | `phasors` | `phasors`, `magnitudes`, or `waveforms` |
| `--channels` | `L1 L2 L3 S1 S2 S3` | Channel suffixes per meter |
| `--retries` | `2` | Retries per request |
| `--retry-wait` | `30` | Seconds between retries |
| `--min-days` | `1` | Stop splitting a failed range at this many days |

### Raw folder layout

```
data/
  egauge_3/
    2024-09-01_2024-09-30/        one month, all channels
      request.json
      phasors/
        t.csv
        egauge_3-L1.csv ...       one file per channel
      DONE
    2025-07-01_2025-07-31_L1/     fallback: one channel for the month
    _failed/                      markers for failed attempts
  ...
  missing_channels.json
  download_log.csv
```

Channels: L1, L2, L3 are the three voltage phases. S1, S2, S3 are the three current phases. egauge_17 and egauge_18 have no L3. Each CSV has columns `t, t_zero_crossing, frequency, rms`, then angle and magnitude for harmonics 0, 1, 2.

## Step 4: preprocess

Needs the `topology/` folder, which is Caltech's `sample_dataset/topology` copied into this repo (network description, breaker status files, change logs). It is committed, so a clone already has it.

```bash
python main_preprocess.py
```

Rerunning skips months already built. `--force` rebuilds. Options: `python main_preprocess.py --help`. The full run takes from twenty minutes to an hour and produces about 25 GB.

Output under `data/processed/`:

| File | Content |
|------|---------|
| `<YYYY-MM>/<meter>.parquet` | One file per meter and month. Index: ten-second UTC grid for the whole month. Columns `<meter>\|<channel>\|<value>` as float32 for values `rms, freq, ang0, mag0, ang1, mag1, ang2, mag2`, `mask\|<meter>\|<channel>` as boolean, True where a reading exists, and one column `<meter>\|toff` as float32: seconds from the slot time to the meter's exact capture time. Gaps are never filled. |
| `meters.json` | For each meter: the bus its voltages are measured on, the elements its currents are measured on, the channel-to-phase map from the network file, and whether L3 exists. |
| `events.csv` | Every logged device change with time in standard time and UTC, device, from and to status, day, episode id, and a scored flag. |
| `coverage.csv` | Per month, meter, channel: slots, slots with a reading, fraction. |

Read a table with `pandas.read_parquet`. Drop the columns you do not need; the harmonics 1 and 2 columns are kept so nobody has to rerun preprocessing to test them.

Phase angles are measured relative to each meter's own capture time. Captures on different meters start a few milliseconds apart, and at 60 Hz one millisecond is 21.6 degrees, so angles are only comparable across meters after each is shifted to the slot time: `angle_at_slot = angle - 360 * freq * toff` in degrees. Angles within one meter share one capture time and need no shift.

## Step 5: splits

```bash
python main_splits.py
```

Writes `splits.json` in the repo root and prints, per split, the days, coverage, events, and episodes it contains. `splits.json` is committed: it is the single definition of which dates are train, validation, and test, and every model and evaluation script reads it. Dates in it are inclusive calendar days in fixed Pacific Standard Time, with UTC bounds given for each block.

The split is by time blocks, fixed before any model is trained:

- test_events: each event day with a 2-day margin on both sides; November 26 to December 7, 2023 is one block.
- test_normal: April 1 to August 31, 2025, where false alarms per day are measured.
- validation: January 8 to 21, 2024 and February 3 to 16, 2025, for early stopping and conformal calibration.
- train: everything else from August 15, 2023 to September 3, 2025.

Train and validation contain no scored event. The event log is used only to define normal data and to score; the models never see a label.

### splits_v2.json: a held-out 2023 calibration block

Conformal thresholds must be set on data the model never trained on, and `splits.json` has no such block in 2023, so thresholds set on February 2025 are the only held-out ones and they transfer poorly to the 2023 episodes. `splits_v2.json`, written on November 5, 2026, reserves November 1 to 14, 2023 as a third validation block, for calibration only. It was chosen from coverage and distance to logged events alone, without looking at any residual or score: November 2023 is the best-covered month of that year (the site-wide outage ends October 27, the next event block starts November 24), and the block has 94.1 percent coverage, 20 meters, and no logged change.

```bash
python main_splits.py --splits-file splits_v2.json --validation-blocks 2024-01-08:2024-01-21 2025-02-03:2025-02-16 2023-11-01:2023-11-14
```

The three validation blocks keep their roles by position: block 0 (January 2024) is for early stopping and design, block 1 (February 2025) is the 2025 calibration block, block 2 (November 2023) is the 2023 calibration block and never chooses a model. Train loses those 14 days (525 days instead of 539); every other block is identical to `splits.json`. Training windows are built inside each block, so no window crosses into the held-out block. `splits.json` is unchanged and the runs made with it stay valid under it. A model whose thresholds come from block 2 must be trained with `--splits splits_v2.json` in a new run folder, so its scale is recomputed from the new train blocks.

## Step 6: physics baseline

A least-squares state estimator, following Caltech's bus injection model in their `code_examples/state_estimation_phasor.py`. For every ten-second slot it takes the measured voltage and current phasors and the admittance matrix of a fixed reference wiring (the normal switch state), solves for the bus voltages that best fit the circuit equations, and reports the residual: the leftover gap between the readings and the wiring, averaged over readings and expressed in percent of nominal. When a switch changes state the readings stop fitting the fixed wiring and the residual shifts. No training.

Needs `caltech_utils/`, which is Caltech's `utils` folder copied unchanged into this repo. Their `global_param.py` expects that folder to be named `utils/` and the topology to sit under `sample_dataset/`; `socal_physics.py` redirects those paths at startup, so their files are not edited.

The reference wiring, the connected component to keep, and the map from meter currents to bus injections (with the clamp sign for each) are in `physics_config.json`. The map and signs are copied from Caltech's example and cover the A-side circuit, meters 3, 7, 9, 11, 13, 15, 19, 21. Phase angles are shifted to the slot time with `toff` before use. Every angle is shifted with the meter's voltage frequency, and a reading whose own frequency estimate differs from it by more than `--freq-tolerance` (default 0.01 Hz, the same FFT bin) is dropped from that slot's equations rather than used or read as zero, for the reason given in Step 7.

First check, Caltech's normal hour (paper Section VI-A reports 0.851 percent; this code gives 0.55 percent on the same hour with two more voltage meters):

```bash
python main_physics.py --start 2024-11-14T15:00:00 --end 2024-11-14T16:00:00
```

A whole split:

```bash
python main_physics.py --split test_events
```

Options: `python main_physics.py --help`. `--solver cvxpy` (default) matches Caltech's objective, about 200 slots per second. `--solver numpy` is the plain least-squares version, much faster, for long windows. Two safeguards are off by default so the earlier runs stay reproducible. `--rank-check` computes the rank of the measurement matrix the available readings form in each slot (once per availability pattern) and marks a slot `undetermined`, with no residual, when the available readings do not uniquely determine the full circuit state. `--offset-threshold 0.5` is the capture-time filter described below.

Output under the chosen `--out-dir`, one pair of files per block:

| File | Content |
|------|---------|
| `<label>.parquet` | Per slot: `residual` (objective value), `residual_mean` (per reading, fraction), `n_voltage`, `n_current`, `status` (`ok`, `no_data`, `too_few`, `solver_failed`, and with the safeguards `undetermined`, `offset_rejected`). Slots without a residual are marked, never scored as zero. |
| `<label>.json` | Summary: scored slots, mean, median, and 99th percentile residual in percent, status counts, options used, including the filter's threshold, policy and meters when it is on. |

`checks/main_physicsdaily.py` prints one line per fixed-PST day for a folder of results (solved slots, each status count, median, p99 and max residual, terms used, event marks), and compares two folders slot by slot with `--compare`. `checks/main_physicsterms.py` breaks the residual of one day or window down by term (meter, channel, phase) and by hour, verifies the objective slot by slot, and can run both solvers on the same slots.

### Capture-time filter

Each reading carries `toff`, how long after the ten-second mark the meter captured it. Angles are rotated to the mark with the meter's frequency, which Caltech's code reports as a 1 Hz FFT bin label, not a measured grid frequency. `checks/main_anglecheck.py` (cross-meter angle agreement day by day) and `checks/main_timingcheck.py` (the alignment steps traced from the raw rows) showed that during periods when a meter's captures ran seconds late, its angles disagreed with the other meters' by tens to over a hundred degrees, while small-offset readings agreed to within a fraction of a degree. Caltech's own `align_phasors()` keeps a timestamp only when every included device captured strictly less than 0.5 s from the synchronized request time and discards the whole timestamp otherwise; our preprocessing had no such step.

`--offset-threshold 0.5` is a Caltech-inspired offset filter measured from the ten-second slot: a slot is marked `offset_rejected` when any meter the configuration uses has `toff` at or above the threshold, the whole slot, before any other test. It is an adaptation, not a reproduction, because we do not have the request times and keep the floor-based row assignment. What it removed on the A-side quiet block (April 1 to August 31, 2025): 238,537 of 1,321,920 slots, 18 percent, nearly all as the stretch July 29 to August 18 plus April 5 to 7 and July 3, 6 and 7; the median residual on the remaining slots is 0.53 percent, unchanged from before the filter on ordinary days. `checks/main_offsettriggers.py` names the meter behind each rejection: egauge_13 alone or egauge_9 alone caused 62 percent of them, and August 6 to 14 had several meters late at once. The inspected high-residual days (April 6, July 29, August 10, August 17) are removed almost entirely; about twenty other days keep large residual tails (99th percentile 17 to 34 percent) with few rejected slots, and four of them (April 27 and 28, August 24 and 25) keep medians near or above 10 percent. Those are recorded, not explained. On November 13, 2024, the filter rejects 1,797 of 8,640 slots, mostly involving egauge_7's late captures. Neither logged open-switch interval has a solved physics value: its slots are rejected, missing data, or undetermined (`checks/main_eventoverlap.py`). A per-meter variant of the filter (`--offset-policy per_meter`, rank check required: only the late meter's rows are dropped and the rest is solved if it still determines the state) was tested at the same threshold: it solved 844 more slots of the quiet block and none of the event intervals, where the remaining readings do not determine the state, so the whole-slot policy is the one in use. A rejected slot is lost coverage, never a low residual.

### B-side configuration

`physics_config_b.json` describes the B-side circuit (component 0 of `graph.json`, anchor `bus_1040`, 18 nodes, meters 4, 8, 10, 12, 14, 16, 20, 22) by analogy with Caltech's A-side map: the feed line at the top node and each building's own breaker at its 277 V node, with their clamp signs estimated from the analogy. `main_signsearch.py` tested those signs on two screened training weeks (January 13 to 19 and January 20 to 26, 2025, chosen for coverage and cross-meter angle agreement): every one of the 64 sign combinations is solved on identical slots, with the offset filter and rank check on, a clamp's direction counts as supported only when every combination within a factor of 1.10 of the best in both weeks agrees on it, the clamp's readings are usable on at least 80 percent of the solved slots, and its separation exceeds the run-to-run repeat difference by a factor of ten. Two separate runs gave identical results (`data/processed/physics_b_signs/`). Four breakers were supported, cb_136, cb_139, cb_141 and cb_145, all with the analogy's sign. cb_148 preferred the opposite sign in both weeks but by 7 percent, inside the margin fixed before the run, so it is unresolved. line_383 on egauge_20 had usable readings on 75 and 78 percent of slots and a median current of 3.6 A against a 1200 A rating; what those channels are clamped on, and at what scaling, is an open question.

`physics_config_b_v2.json` keeps the four supported breakers, labeled "estimated from training data", removes the two unresolved measurements without replacing them by zero-current assumptions, and leaves every voltage and zero-injection assumption unchanged; `physics_config_b.json` is kept as it was. Over both full January weeks under the filter and the rank check the two configurations solve the same 120,405 of 120,960 slots; the median residual is 0.31 percent under v2 against 0.33 under v1, which reflects the changed measurement set and is not additional evidence about the directions. The supported signs are estimates from two training weeks under the fixed reference wiring, not field verifications. Run it with `--config physics_config_b_v2.json --rank-check --offset-threshold 0.5`.

`checks/main_physics_events.py` lines the residual up against `events.csv` and prints the level before, during, and after each episode.

What it finds on the event blocks: in the runs without the safeguards, the November 13 to 14, 2024 episode (swmp_17 and cb_121, which change the feed of the whole A-side) raises the residual from 0.55 percent to 20 to 27 percent for the five and a half hours the switch is open, and the restoration brings it back within minutes. Under either timing-filter policy, neither logged open-switch interval on November 13 has a solved physics value. The earlier unfiltered response occurred during late captures, and this comparison cannot establish how much came from changed wiring versus alignment problems (`checks/main_eventoverlap.py`). The earlier 2023 A-side runs produced residuals without checking whether the available readings uniquely determined the circuit state. The subsequent rank check found insufficient information throughout these blocks, so we no longer use their low residuals as evidence about transfer behavior. The 2023 episodes are building transfers (one breaker opens, the tie breaker to the B-side closes). The B-side configuration described below was later run over the full record with the rank check and the capture-time filter on. It has no valid value in these transfer blocks either.

### Physics residuals as inputs and as a detector

`main_physicsfeatures.py` reads two folders of physics results, one per circuit side, produced month by month by `main_physics.py` with the rank check and the capture-time filter on, and writes `<YYYY-MM>_physics.npz` (`t`, `r_a`, `valid_a`, `r_b`, `valid_b`) and `physics_manifest.json` next to the feature files, with an availability table over every block of the splits file (`physics_availability.json`). A slot whose status is anything but `ok` is not valid and is never filled. No slot before September 2024 had a valid physics residual, so the physics residual has no value in the 2023 event blocks, the January 2024 design block and the November 2023 calibration block. From September 2024 on about 82 percent of the quiet period and 98 percent of the February 2025 calibration block have a value.

```bash
python main_physicsfeatures.py --physics-a data/processed/physics_feature_a --physics-b data/processed/physics_feature_b
```

`main_physicsscore.py` scores the physics baseline alone as an event detector under the alarm rules of the learned models, with the functions of `socal_score.py` reused: one conformal threshold per side at level alpha on the February 2025 calibration block, an alarm when a side's residual is over its threshold, the same joining of alarm slots, episode windows, one-to-one matching, sensitivity exclusion and bootstrap. Three detectors are reported: side A, side B, and either side. It writes `score_physics.json`, and with `--exclude` the sensitivity file `score_physics_sens.json`.

```bash
python main_physicsscore.py --physics-dir data/features
python main_physicsscore.py --physics-dir data/features --exclude 2025-07-29T00:00 2025-08-11T00:00 --out score_physics_sens.json
```


## Step 7: feature tables for training

Training runs on Google Colab, so the data has to fit on Google Drive and load fast. `main_features.py` reads the Parquet tables and writes one compressed file per month holding only what the models use, in fixed-order dense arrays. The Parquet tables stay the authoritative data.

```bash
python main_features.py
```

Rerunning skips months already written. `--force` rebuilds. `--keep-harmonics` adds harmonics 1 and 2. Options: `python main_features.py --help`. The full run takes about an hour. A full month is about 130 MB, the whole period 2.9 GB.

Output under `data/features/`:

| File | Content |
|------|---------|
| `<YYYY-MM>.npz` | Arrays for the month. `t` int64 (T,) slot start in seconds since 1970 UTC. `rms` float16 (T, M, C) magnitude in volts or amps. `ang` float32 (T, M, C) fundamental angle in degrees at the slot time, NaN where rejected. `freq` float32 (T, M) hertz, from the meter's voltage channels. `mask` bool (T, M, C) True where a reading exists. `angle_ok` bool (T, M, C) True where the angle passed the checks. With `--keep-harmonics` also `mag1, ang1, mag2, ang2`. T is slots in the month, M the 22 meters in `meters.txt` order, C the six channels L1 L2 L3 S1 S2 S3. |
| `manifest.json` | Meter order, channel order, array names, units, dtypes, the alignment rule, and the format version. Read it instead of guessing. |
| `build_log.csv` | Per month: slots, meters with files, size, spot-check errors against the Parquet, frequency disagreements, share of readings with a usable angle. |

Precision: magnitudes are float16, about three and a half significant digits, so a 9,526 volt reading is kept to within 4 volts. Angles and frequency are float32. Convert to float32 before arithmetic. Models should turn angles into cos and sin, since degrees wrap at 180.

Angle validity: Caltech's frequency estimate takes the strongest peak in each channel's spectrum. On current channels carrying only a few amps that peak can land a bin or two away from 60 Hz, and the angle reported there is the phase of the wrong component. The export aligns every angle with the meter's voltage frequency, accepts it only when the channel's own frequency agrees within 0.01 Hz (the same FFT bin), and stores rejected angles as NaN with `angle_ok` False. The rms and the presence mask are untouched. From October 2024 on, 98 percent of readings keep their angle. From August 2023 to July 2024 only 78 to 84 percent do, so the first year has far more small-current channels, which is noted but not yet explained. `angle_ok` means passed the checks, not certified accurate.

For Colab: upload `data/features/` to Google Drive once, and at the start of each session copy the month files to the local disk before training. Reading training windows through the Drive mount is slow.

### Late-capture files for the neighbor-angle input

`main_latefeatures.py` reads the capture offsets from the processed tables and writes `<YYYY-MM>_late.npz` (`t`, `late`: per slot and meter, whether the capture was 0.5 s or more late) and `late_manifest.json` next to the feature files. The neighbor-angle input of `main_gnn.py --angdiff-dir` needs them, since late captures gave poor angle agreement across meters. The script also prints where the input is available, per block and per meter. `checks/main_latealigncheck.py` checks the files against the processed tables.

```bash
python main_latefeatures.py --features-dir data/features --processed-dir data/processed
```


## Step 8: the graph

The GNNs need the grid's wiring as a graph. The physics baseline already builds it with Caltech's topology code, so `main_graph.py` saves that graph once to `graph.json` in the repo root, and every model loads the file instead of rebuilding the graph. It is the whole grid at the reference time in `physics_config.json`, every connected component, nothing pruned.

```bash
python main_graph.py
python checks/main_graphcheck.py
```

`graph.json` is committed. Rerun `main_graph.py` only if the reference time changes. It holds:

| Key | Content |
|-----|---------|
| `nodes` | List in index order. Each node is a set of buses joined by closed zero-impedance elements, with the bus names, the nominal voltage per bus, and a connected-component id (0 is the largest). |
| `edges` | Lines and transformers with impedance. Each has `source` and `target` node indices, the element name and type, the 6x6 admittance block (`Y_real`, `Y_imag`, rows and columns ordered end1 a b c, end2 a b c), and `admittance_abs`, one scalar weight for models that take a single number per edge. |
| `meters` | For each meter: `node` index, `voltage_bus`, `current_elements`, the channel-to-phase map, and the clamp rating per current channel. Use `node` to place each meter's readings on the graph. |

What is in it: 43 nodes, 33 edges (15 lines, 18 transformers), 22 meters all placed. Component 0 (18 nodes) is the B-side with meters 4, 8, 10, 12, 14, 16, 18, 20, 22. Component 1 (13 nodes) is the A-side with meters 3, 7, 9, 11, 13, 15, 17, 19, 21. Components 2 and 3 hold meters 5, 6, 23 and 24. Six buses have no impedance edge. `checks/main_graphcheck.py` verifies the file (edge ends valid, admittances positive, every meter on a node containing its bus, the A-side nodes from the physics config present) and draws it to `graph.png`, colored by component, lines solid and transformers dashed, metered nodes labeled.

The GRU baseline does not use the graph. Each meter forecasts from its own history, which is what makes it the no-graph comparison.

### The meter graph

24 of the 43 nodes carry no meter, and they sit between the metered ones. A reach check on `graph.json` found that with one GCN layer 13 of the 22 meters receive nothing from any other meter, only the learned vectors of unmetered nodes. For eleven of the 22 meters, the nearest meter on a different physical node is three hops away. egauge_24 cannot reach another meter at all. A model that must predict a hidden meter from its neighbors needs those neighbors one hop away, so `main_metergraph.py` writes a second graph, `graph_meters.json`, from `graph.json` without changing it:

```bash
python main_metergraph.py
python checks/main_metergraphcheck.py --manifest data/features/manifest.json
```

One node per meter, 22 in meter-number order. An edge joins two meters that share a physical node or whose physical nodes are joined by a path with only unmetered nodes in between; the search stops at the first metered node it reaches, so the meter graph keeps the order of the wiring instead of joining every meter in a component to every other. Every edge has `admittance_abs` 1.0 (binary) and records the physical path it came from (`hops`, `path_nodes`, `path_elements`), so an electrical weight can be added later. The file keeps the layout of `graph.json`, so `main_gcn.py --graph graph_meters.json` trains on it with no other change.

What is in it: 22 nodes, 36 edges. The A-side has 9 meters and 19 edges, the B-side 9 meters and 14 edges, meters 5, 6, 23 form a triangle, and egauge_24 is alone in its component and has no edge, so a model predicting meters from their neighbors has nothing to predict it from. Edges by physical hops: 3 at 0 (meters sharing a node), 3 at 1, 5 at 2, 17 at 3, 8 at 4. `checks/main_metergraphcheck.py` verifies the file against `graph.json` (one node per meter, every edge's path real and passing only unmetered nodes, the counts above, egauge_24 the only isolated meter, and the training code's loaders accept it) and draws it to `graph_meters.png`. `graph_meters.json` is committed.

### The time-indexed meter graph

`graph.json` and `graph_meters.json` are snapshots at one reference time (November 14, 2024, 07:00 standard time), the normal switch state. A topology audit on November 7, 2026 (`checks/main_topologyaudit.py`, all checks passed) compared that snapshot with the wiring Caltech's topology code gives at every switch change in `topology/parameter_timeseries/`. The switch records are step functions in the meters' fixed Pacific Standard Time, each state applying from its logged time inclusive, which the audit verified for all 32 scored changes. The fixed graph is correct for the reference time and for most of the record, but the wiring differs during the 2023 building transfers (the September and November to December 2023 event blocks and the September 20 to 23, 2023 train block), for five and a half hours on November 13, 2024, and everywhere before February 1, 2024, when the breakers of egauge_3 and egauge_4 were open. Counting only edges between meters that reported in the month, the meter graph differs from the snapshot for 491 hours, 2.7 percent of the record, and in none of the validation, calibration, or quiet blocks. The full wiring still differs there: January 2024 and November 2023 fall in the period before February 2024 and use graph 1, not graph 0, through edges to meters that were not yet reporting, and those edges still take part in message passing. The audit writes its period table to `topology_periods.csv` with `--csv`; the file is not committed and is regenerated by rerunning the audit.

`main_metergraphs.py` therefore writes `graph_meters_periods.json`: the same 22 meter nodes in the same order throughout, one meter edge set per distinct wiring, and the half-open periods each was in force, cut at every group of simultaneous switch changes and built with Caltech's code at each period's midpoint. Graph 0 is the reference wiring and equals `graph_meters.json`. Each period also records every meter's merged bus set and component in that period. Nothing in `graph.json` or `graph_meters.json` changes.

```bash
python main_metergraphs.py
python checks/main_metergraphscheck.py --rebuild
```

What is in it: 10 distinct meter graphs over 16 periods from August 1, 2023 to September 4, 2025. Graph 0 (36 edges) is in force for 13,939 hours, all after February 1, 2024. Graph 1 (27 edges) is the pre-February-2024 record outside the transfers, 3,930 hours, and covers the January 2024 design block, the November 2023 calibration block, and four of the 2023 train blocks. Graph 3 (28 edges) is the September 2023 transfer and the September 20 to 23 train block; graph 4 (39 edges) the November to December 2023 transfer; graphs 6 to 9 the November 13, 2024 operations (5.5 hours in total); graphs 2 and 5 are short transition states. `checks/main_metergraphscheck.py` verifies the file: nodes and graph 0 against `graph_meters.json`, periods contiguous and half-open over the record, UTC bounds, every switch change opening exactly one period, the time lookup at every boundary, the timing rule on the slot grid around every switch, the graphs in force over every split block, and with `--rebuild` every period's graph against a fresh build.

How a model uses it: a window's graph is the one in force at its last history slot, the target time minus the horizon. With a one-slot horizon and a switch at slot t, the window with target t has a history ending at t minus 10 seconds and uses the old graph; the window with target t plus 10 seconds has a history ending at t and uses the new graph. No window is built with wiring it could not yet have seen, assuming each switch state is known from its recorded time; the checks establish the timestamp rule, not how quickly a real operator log would report a change. `main_gcn.py --graph graph_meters_periods.json` turns this on: the data side attaches to every window the period holding its last history slot (a time outside every period raises), the model holds every edge set and passes messages over each example's own graph within a batch, with no edge between examples and the GCN normalization recomputed on every call, and the run records `graph_selection: last_history_slot`, so a checkpoint from a fixed-graph run is refused. The `--edges random` control draws a random edge set with the same edge count for each graph, restarting the generator from the same seed each time, so two graphs with equal edge counts receive the same random edges; `--edges none` empties every set. A fixed graph file runs exactly as before, with the same tensors and checkpoint layout. `checks/main_dynamicgraphcheck.py` verifies the integration: window selection on the real slot grid around every switch and month boundary, mixed-graph batches against per-example inference, equality with the fixed-graph model on graph 0, no stale normalization between edge sets, edge assembly per example, checkpoint compatibility, and the refusals. All of its checks and a two-epoch smoke test on September 2023 passed on November 7, 2026. Runs made with the fixed graphs stay valid as fixed-reference baselines.

### Electrical edge weights

`graph_meters_periods.json` gives every edge the weight 1.0. `main_electricalweights.py` writes `graph_meters_periods_pu.json`, the same nodes, edge sets and periods, with each edge's weight set to how strongly the two meters are coupled through the lines and transformers between them, computed from the admittance blocks of `graph.json` per period and scaled so the largest weight is 1. The report it prints is in `graph_meters_periods_pu_report.csv`. `checks/main_electricalcheck.py` tests the construction and `checks/main_weighteddelivery.py` checks that the model receives the weights.

```bash
python main_electricalweights.py
python checks/main_electricalcheck.py
```


## Step 9: learned models

Helper modules and thin main scripts. `socal_modeldata.py` is the data side: it reads the monthly feature files, checks them against `manifest.json`, cuts them to the blocks in the splits file, computes the per-channel scale from the train blocks (95th percentile of valid magnitudes, with a floor from the clamp ratings in `graph.json`, and the bus nominal voltage or a tenth of the clamp rating for a channel with no train readings), builds the model input (scaled magnitude, cos and sin of the angle, two validity flags per channel), and makes training windows. `socal_models.py` is the model side: the models, the persistence baseline, the loss, the training loop with checkpoints, and the scoring output. `socal_sendergate.py`, `socal_maskpolicy.py`, `socal_angdiff.py` and `socal_electricalweights.py` hold the rules of the four options described below.

Models:

- Persistence: the forecast is the last valid reading. No parameters. Every learned model is compared with it.
- GRU (`main_gru.py`): one GRU shared by all meters with a learned meter embedding. Each meter forecasts its next reading from its own ten-minute history. No graph.
- Graph models (`main_gnn.py --kind gcn|gat|sage|tag`, or `main_gcn.py` for the GCN): the same GRU encodes every meter's history, the states are placed on the nodes of the graph file (meters sharing a node are averaged, nodes without a meter get one learned vector), one message-passing layer passes messages along the edges, and a head reads each meter's own state together with its node's state. GCN uses the edge weight in its normalization. GAT (`--heads`, default 4) uses attention over the neighbors with the edge weight as a one-number edge feature. GraphSAGE takes the mean of the neighbors and ignores the weights. TAGConv (`--tag-hops`, 3 in the project's runs) lets a message travel several edges in one layer. `--edges true|random|none` and `--edge-weights admittance|binary` are the topology ablation. All kinds share the encoder, head, loss, data path and checkpoint rules. The run records the kind, so a resume with another kind is refused.

Options tested in the project, each off by default:

- `--sender-gate`: a meter without usable history (the `--max-gap` rule on the history) sends no message in that window. It keeps its own state and still receives messages. `checks/main_sendergate.py` tests the rule.
- `--masked --mask-policy available_neighbor`: the masked objective, described below. The policy hides a meter only when its target is valid and at least one neighbor has usable history in the window. `legacy` is the rule of the first masked trial on the fixed graph.
- `--angdiff-dir <features folder>`: the neighbor-angle input. For each meter and physical phase the model receives cos and sin of the difference between the meter's own voltage angle and the circular mean of its wired neighbors' angles on the same phase, with a validity flag. Needs the late-capture files of `main_latefeatures.py`. `checks/main_angdiffcheck.py` tests the calculation.
- `--physics-dir <features folder>`: four physics input features from `<YYYY-MM>_physics.npz`. The option exists and is tested (`checks/main_physicsinputcheck.py`); no run in the final tables uses it.

Every ordinary model forecasts the change from the last valid reading (`--predict-delta`, default on): the head's output is added to the persistence forecast, and the head starts at zero weights so the first forecast is persistence itself. The loss is squared error on the scaled magnitude plus `--angle-weight` times squared error on (cos, sin), each over its own valid targets. A window is dropped when its history holds a run of `--max-gap` absent slots (default 12, two minutes). Validation block 0 (January 2024) is for early stopping and design choices; block 1 (February 2025) is reserved for calibration and never chooses a model.

The runs in the final tables, all with `--splits splits_v2.json --angle-weight 0.01 --epochs 20`, at seeds 0, 1 and 2 (run names end in nothing, `_s1` and `_s2`):

| Run name | Command |
|---|---|
| `gru_v2_aw001` | `main_gru.py --graph graph_meters_periods.json --batch-size 1408` (64 time slots of 22 meters, the same work as a graph batch of 64, and the graph file gives only the clamp ratings behind the scale) |
| `gcn_dyn_aw001` | `main_gnn.py --kind gcn --graph graph_meters_periods.json` |
| `gat_dyn_aw001` | `main_gnn.py --kind gat --graph graph_meters_periods.json` |
| `sage_dyn_aw001` | `main_gnn.py --kind sage --graph graph_meters_periods.json` |
| `tag_dyn_aw001` | `main_gnn.py --kind tag --tag-hops 3 --graph graph_meters_periods.json` |
| `gcn_dyn_none` | `main_gnn.py --kind gcn --graph graph_meters_periods.json --edges none` |
| `gcn_dyn_gate_aw001` | `main_gnn.py --kind gcn --graph graph_meters_periods.json --sender-gate` |
| `gcn_dynpu_aw001` | `main_gnn.py --kind gcn --graph graph_meters_periods_pu.json` |
| `gcn_dyn_aw001_ang` | `main_gnn.py --kind gcn --graph graph_meters_periods.json --angdiff-dir <features folder>` |
| `gcn_mask_dyn_aw001` | `main_gnn.py --kind gcn --graph graph_meters_periods.json --masked --mask-policy available_neighbor` |
| `gcn_mask_none_aw001` | the same with `--edges none` |
| `gcn_mask_gate_aw001` | the same with `--sender-gate` |
| `gcn_mask_pu_aw001` | the same on `graph_meters_periods_pu.json` |
| `tag_mask_dyn_aw001` | `main_gnn.py --kind tag --tag-hops 3 --graph graph_meters_periods.json --masked --mask-policy available_neighbor` |
| `tag_mask_none_aw001` | the same with `--edges none` |
| `gcn_mask_rand_aw001` | the GCN masked run with `--edges random` (Step 143, added after the freeze note) |

Use a different `--run-name` for each seed and option: a rerun into an existing run folder with different options is refused by the checkpoint check. The notebook cells that trained these runs pass `--features-dir`, `--out-dir`, `--seed` and `--run-name` and check the saved options of every run afterwards.

Smoke test on one month: add `--train-months 2024-10 --epochs 2 --hidden 16`. Options: `--help`. Needs `torch`, and `torch_geometric` for the graph models.

Output under `data/processed/models/<run_name>/` (on Colab, under the `--out-dir` folder on Drive):

| File | Content |
|------|---------|
| `scale.json` | The per-channel scale, the train counts behind it, and which channels used the nominal fallback. |
| `checkpoint.pt` | Last epoch: weights, optimizer, options, progress, random states. A rerun with the same options resumes from it; with different options it refuses. |
| `checkpoint_best.pt` | Weights of the best validation epoch. |
| `train_log.txt` | One line per epoch and everything printed. |
| `<split>_<label>.parquet` | Residuals per slot: columns `<meter>\|<channel>\|<name>` for `mag_res` (scaled units), `ang_res` (degrees, 0 to 180), `mag_valid`, `ang_valid`, and the same four with the prefix `pers_` for persistence. Index `t_utc`. Slots without a usable window are absent, never zero. |
| `<split>_<label>.json` | Summary: slots, median and 99th percentile residuals, persistence median, options. |

Training runs on Google Colab with a GPU: download the shared features folder, clone the repo, `pip install torch_geometric`, and run the commands above with `--features-dir /content/features --out-dir <a Drive folder>` so checkpoints survive a disconnect. The graph models batch time slots (every meter at once) and the GRU batches meters, so the same `--batch-size` means different work; the defaults (64 and 512) are set accordingly.

### The masked objective

Added November 5, 2026 on the TA's suggestion. The forecasters above ask how different a meter is from its own past. The masked model asks how different it is from what its neighbors say it should be: in training one meter per window is hidden (its whole history zeroed in the input, with a learned mask vector added to its encoder state so a mask is not mistaken for an outage) and forecast from its neighbors through the graph, with the loss on that meter alone and no persistence to lean on. At validation and scoring every maskable meter is hidden in turn, and the residual files keep the standard layout, so `main_score.py` scores a masked run like any other. On the time-indexed graph the `available_neighbor` policy hides a meter only when at least one neighbor has usable history in that window; `main_maskpopulation.py` counts how many targets that leaves per block and period.

```bash
python main_gnn.py --kind gcn --run-name gcn_mask_dyn_aw001 --masked --mask-policy available_neighbor --graph graph_meters_periods.json --splits splits_v2.json --angle-weight 0.01
python checks/main_maskedleakcheck.py --run-dir data/processed/models/gcn_mask_dyn_aw001 --graph graph_meters_periods.json --features-dir data/features --splits splits_v2.json --split validation
```

`checks/main_maskedleakcheck.py` confirms on a trained run that the hidden meter's own history cannot reach its forecast and that a neighbor's history can (for a run with `--edges none` it reports that the neighbor response is not applicable). `checks/main_maskcheck.py` is the same test for the fixed graphs. `checks/main_maskedtimeline.py` tests masked forecasting on the time-indexed graph before training. `checks/main_maskalarmcheck.py` locates a run's quiet-block exceedances under its frozen thresholds by month, meter, and the number of neighbors with a valid persistence residual in the slot.

Result: see Results above. The hidden-meter forecast of the angle is far better with connections than without, at every starting point and for both layers. The masked models' alarm results show more time in alarm than the ordinary models.


## Step 10: scoring

```bash
python main_score.py --run-dir data/processed/models/gcn_dyn_aw001 --statistic grid --no-common --out score_grid_own.json
```

One fixed procedure for every run, model and persistence alike, in `socal_score.py`:

1. Calibrate on validation block 1 (February 2025): per meter and channel, the conformal threshold at level `--alpha` (default 1e-4) is the rank `k = ceil((n+1)(1-alpha))` among the block's valid residuals, magnitude and angle separately. A channel with no residuals, or too few for the level, gets no threshold and never fires; those channels are listed.
2. Detect on the test blocks. Two statistics exist. The channel statistic (`--statistic channel`): a channel fires when its residual exceeds its threshold (`--modes mag`, `ang`, or `both`), a slot's score is the number of distinct meters with a firing channel, and the slot is an alarm when at least `--min-meters` (default 2) fire and the slot is monitored. The grid statistic (`--statistic grid`): each channel's residual is divided by a reference scale from validation block 0 (its 99th percentile there, with a floor), the maximum over a meter's channels is the meter score, the second-largest meter score among the available meters is the slot's score, and one threshold on that score is calibrated on block 1.
3. Merge alarm slots within `--merge-slots` (default 6, one minute) into alarm episodes.
4. Match against the logged episodes in `events.csv`: an episode is detected when an alarm episode starts between `--before-minutes` (1) before its first scored change and `--after-minutes` (10) after its last; matching is one to one; delay is alarm start minus first change. Only episodes whose window lies inside a scored block count; episodes only partly covered are excluded from alarms and monitored time and listed.
5. Count: unmatched alarm episodes are false alarms, per monitored day, pooled and per split (the quiet block is the clean measure). Precision, recall, F1 over episodes, delay among detected, a bootstrap interval for recall (`--n-boot`, `--seed`), alarm-slot fraction and merged-span summaries per split.
6. Persistence is calibrated and scored from its own columns by the same steps. With `--common` (the script's default) both are scored only on the slots where both are valid. With `--no-common` each is scored on its own valid slots.

Output: a score file in the run folder with every setting, threshold, coverage, per-block count, per-episode result, and the unmatched alarms. These are residual-only detections: a silent meter produces no residual and no alarm here.

**Which file is which.** A run can hold these files. Step 142 lists the files each run holds.

| File | Statistic | Slots | Role |
|---|---|---|---|
| `score_grid_own.json` | grid | own | the primary reporting count |
| `score_own.json` | channel | own | shown beside it |
| `score_grid.json` | grid | shared with persistence | shown beside it |
| `score.json` | channel | shared with persistence | the main result before the freeze, and the rule of the failure analysis (Step 137) |
| `score_grid_own_sens.json` and the three others with `_sens` | as above | as above | without July 29 to August 10, 2025 (sensitivity analysis) |
| `score_grid_own_era.json` and the three others with `_era` | as above | as above | per-era thresholds (sensitivity analysis, scoring version 2) |

Scoring version 1, both statistics and the settings above, was fixed on November 5, 2026, after the first test results had been seen. The primary reporting rule was completed at Step 86. The grid statistic was introduced as exploratory in Step 15 and became the primary reporting count for everything scored after the freeze. The own-slots rule became part of the primary count at Step 86, after results under the shared-slots rule had been seen. Both facts are stated in the freeze note (Step 142). `--restrict-common` limits both statistics to the channels that have both a threshold and a reference.

### Sensitivity analysis without July 29 to August 10, 2025

The quiet block holds 13 days in which the readings of egauge_3 changed and several meters stopped reporting (see Results). On the course staff's guidance the period stays in the primary count, and its effect is reported separately. `--exclude START END` (naive times are fixed Pacific Standard Time) removes the interval from monitoring and alarms before alarm slots are joined, keeps every threshold and reference of the full-period scoring, and writes to its own file. `--primary` names the saved full-period file the sensitivity result must agree with on every protected value. `checks/main_senscompare.py` compares the two files and `checks/main_exclusioncheck.py` is the regression test of the option.

```bash
python main_score.py --run-dir <run> --statistic grid --no-common --exclude 2025-07-29T00:00 2025-08-11T00:00 --primary <run>/score_grid_own.json --out score_grid_own_sens.json
```


### Scoring version 2: per-era calibration

Defined November 6, 2026, before any run was scored under it. Version 1 calibrates every test block on February 2025, which is held out but far from the 2023 episodes. Version 2 calibrates each test block on a held-out quiet block of its own era, through `--era-calib PREFIX=CALIB_LABEL` rules, and writes to its own file:

```bash
python main_score.py --run-dir <run> --statistic grid --no-common --era-calib test_events_2023=validation_2023-11-01_2023-11-14 --out score_grid_own_era.json
```

| Test block | Calibration block |
|---|---|
| September 15 to 19, 2023; September 24 to 28, 2023; November 24 to December 9, 2023 | November 1 to 14, 2023 (validation block 2 of `splits_v2.json`) |
| November 11 to 15, 2024 | February 3 to 16, 2025 (no held-out 2024 quiet block exists; January 2024 is the design block) |
| April 1 to August 31, 2025 (quiet) | February 3 to 16, 2025, unchanged |

Thresholds, and the grid threshold, are computed once per calibration block and applied to the test blocks assigned to it; the grid references stay on the design block. Each test block must match exactly one rule or fall to the default; two matching rules raise, and a rule that matches nothing is reported. Every calibration block is checked against the run's training blocks, read from the block's own summary file, and an overlap raises, so version 2 only applies to runs trained with `splits_v2.json`. The output records the version and its date, the calibration block of every test block, and for every calibration block its thresholds, counts, coverage, excluded channels, and the training-split identity. Two caveats stated in the output: version 2 is retrospective, since November 2023 follows the September 2023 events and February 2025 follows the November 2024 events, so it does not show calibration that would have been available at deployment; and the quiet block's result under version 2 is the version-1 result reused as a reference, not another evaluation, so its exposure and alarm counts are never added across versions. Version 1 results are kept unchanged.

### Coverage check

The scoring reports each threshold's coverage on the block that set it, where the conformal rank fixes it near 1 minus alpha. `checks/main_coveragecheck.py` measures the empirical non-exceedance rate on every block a run has residuals for, under the thresholds and calibration mapping saved in the run's score files, which it first recomputes and verifies. It keeps three roles apart and never pools across them: the calibration block (in-sample), the design block (early stopping and grid references), and held-out blocks. Validation, event and quiet blocks are reported in separate tables with exceedance and opportunity counts beside every rate, inside and outside the scored episode windows, by month, and for the channels with the lowest coverage. Nothing is rescored.

```bash
python checks/main_coveragecheck.py --run-dir data/processed/models/gcn_full_aw001
```

## The notebook

`socal_train.ipynb` is the Colab notebook of the project (see Links). It is kept on Colab and is not stored in this repo. It holds every step in order, from the first checks to the freeze note and the three steps after it, each as a text cell that says why the step is needed and a code cell that runs it and stops on the first failed check.

The notebook has four sections. Each section and each subsection opens with a text cell that says what it is for and lists its steps.

| Section | Title | Steps |
|---|---|---|
| I | Overview and Setup | 1 to 4 |
| II | Exploratory Experiments | 5 to 68 |
| II.A | First Models and First Scoring on the Fixed Graph | 5 to 25 |
| II.B | The Time-Indexed Meter Graph | 26 to 44 |
| II.C | Physics Inputs | 45 to 52 |
| II.D | Neighbor-Angle Input | 53 to 68 |
| III | Main Experiments | 69 to 138 |
| III.A | Checks on the Graph, the Data and the 13 Days | 69 to 80 |
| III.B | Graph Alternatives Experiment | 81 to 119 |
| III.C | Baselines and Architecture Comparison | 120 to 138 |
| IV | Final Results and Closing of the Record | 139 to 145 |
| IV.A | Final Results | 139 to 141 |
| IV.B | Closing Record and Supplements | 142 to 145 |

The steps that matter most for reading the results:

| Step | What it does |
|---|---|
| 86 | Reads back the scoring settings of the earlier runs. The own-slots rule becomes part of the primary count here. |
| 88 to 93, 100 to 111 | Train the masked, sender-gating and electrical-weight runs at three starting points. |
| 97, 115, 116 | The tables of each of the three starting points (graph alternatives), with the supplementary forecast errors on the test blocks. |
| 118 | The three starting points side by side (graph alternatives). |
| 120 to 133 | Train the GRU, GAT, GraphSAGE and TAGConv runs at the remaining starting points. |
| 134A to 134D | Score the fifteen runs of the architecture comparison: full period, without the period, per era. |
| 135 | Score the physics baseline alone. |
| 136 | The architecture comparison in tables and charts. |
| 137 | Failure analysis of the neighbor-angle input: when and where it raises false alarms. |
| 138A to 138F | Train and score the masked TAGConv with no connections. |
| 139 | The masked models side by side. |
| 140A to 140C | Case studies: the seven recorded episodes, the 13 days of summer 2025, one hidden meter on one day. |
| 141 | The combined detector (exploratory). |
| 142 | The freeze note: the label of every group of results, the decisions and whether results had been seen, and a check of every score file behind the final tables. |
| 143 | The hidden-meter GCN with random connections at three starting points, beside real and no connections (supplementary). |
| 144 | The measures the proposal named: RMSE, MAE, precision, recall, F1, error limits and slot-level AUROC (supplementary). |
| 145 | Thirteen pictures of the data, the method and the test with random wiring, for the write-up. |

Every table the notebook writes goes to the `diagnostics` folder next to the runs as a CSV with the date in its name, and every chart as a PNG.

On December 3, 2026 the messages of some commits were corrected. Git gives a corrected commit a new identifier. The files of each commit are unchanged. The notebook printed the identifiers of that time. The table gives the present identifier of each.

| Printed in the notebook | Present identifier | Commit |
|---|---|---|
| `25a6b52` | `e4d5536` | Add delivery check for the weighted meter graph |
| `4a91070` | `4e2c97d` | Add masked forecasting on the time-indexed graph |
| `365037a` | `71b56f9` | Add leakage test for masked runs on the time-indexed graph |
| `071a4a5` | `593b990` | Add TAGConv layer |
| `33d27f7` | `45c8409` | Add the figures file read by Step 116 |
| `9e9c093` | `3f13f46` | Add scoring of the physics baseline alone |

## Data facts the code relies on

Established by the scripts in `checks/`, which can be rerun with `--data-dir ../data`, and by the coverage report:

- Meter timestamps are fixed Pacific Standard Time all year, no daylight saving shift (`main_dst.py`: 15 of 15 clock-change nights show normal row counts).
- All meter clocks agree to within one ten-second reading (`main_clocks.py`: 20 meters stop at 17:52:10 on November 13, 2024).
- The operator log uses the same time base as the meters (`main_clocks.py`: 14 meters stop at 14:04:10 on September 17, 2023, logged 14:04:17). UTC is therefore time plus 8 hours for readings and log alike.
- egauge_1 and egauge_2 are not in the network file and are excluded. egauge_23 and egauge_24 are in it and are downloaded.
- Meters present over time: egauge_3 and 4 report from September 2024 only; egauge_15 stops after September 2024; egauge_23 stops after June 2024. So 20 meters report in each year, not the same 20.
- Phase labels for egauge_13, 14, 15, 20 follow the network file, not the L1 L2 L3 order. `meters.json` carries the map.
- February 1, 2024 is logged at exactly 00:00:00, which we read as a date without a time of day, so it cannot be given a matching window and is not scored. Nothing is visible in the readings at that time. That leaves 32 changes on 5 days in 7 episodes.
- September 26, 2023 shows large current steps one hour before the logged times on several meters. The logged times for that day are unverified against the readings.
- Site-wide outages: September 28 to October 27, 2023; July 18 to September 4, 2024; October 30 to November 6 and December 12 to 22, 2024. August 2025 has meter-specific gaps on egauge_4, 10, 11, 12, 14, 16.
- Captures land about 36 milliseconds after each ten-second boundary on a typical meter (median `toff`), with rare captures up to a full slot late. Some meters run seconds late for days at a time (egauge_13 on nearly every slot from July 29 to August 18, 2025, with medians near 9.5 s on the inspected days; egauge_9 on April 5 to 7 and July 5 to 7, 2025; egauge_7 on November 13, 2024), and during those periods their aligned angles disagree with the other meters' (`main_anglecheck.py`, `main_timingcheck.py`, `main_offsettriggers.py`). The raw frequency column is `60.0` on every traced voltage reading, a 1 Hz FFT bin label by Caltech's `phasor_utils.py`, and Caltech's own alignment discards a timestamp when any device captured 0.5 s or more from the request time.
- Voltage channels always agree on frequency within a meter. Current channels carrying a few amps (egauge_6 at 4.5 A on 55 to 71 percent of slots, egauge_18 and egauge_20 on 2 to 10 percent, egauge_16 rarely) report a frequency 1 to 4 Hz off, a wrong FFT bin, and their angles on those slots are not usable (`main_freqcheck.py`, September 2024).
- Float16 magnitudes in the feature files have a spacing of 0.25 V near 277 V, so a rounding error of up to about 0.125 V there; voltage readings are often identical from one slot to the next, and persistence's median voltage residual is exactly zero.
- The angle from one slot to the next rotates by tens of degrees, since the grid frequency is never exactly 60 Hz and ten seconds of a small offset is a large angle. Persistence's median angle residual is about 47 degrees; the learned models' is about 11.
- From July 29, 2025, egauge_3's current ran at 115 to 135 A against a usual 45 A until August 11, and egauge_20's at 42 A against a usual 4 to 7 A for a shorter time, both starting together, with readings present, angles accepted, and frequency normal (`main_channelcheck.py`). The cause is not logged. In the inspected GCN windows (`main_forecastcheck.py`), the forecasts pulled the elevated current toward its usual level, producing larger residuals than persistence. The cause of the sustained current change is not established.

## Appendix: Repository Files

Every file of the repository, with what it does. The first table holds the files and folders of the root folder. The second table holds the check scripts of the `checks/` folder, one row per script.

### Files and folders of the root folder

| File | Purpose |
|------|---------|
| `main_socal.py` | Download main script |
| `socal_download.py` | Download helper functions |
| `dataset_api_client.py` | Caltech's API client, unchanged |
| `main_preprocess.py` | Preprocessing main script |
| `socal_preprocess.py` | Preprocessing helper functions |
| `main_splits.py` | Writes `splits.json` or `splits_v2.json` and reports each split |
| `splits.json` | The fixed train / validation / test blocks |
| `splits_v2.json` | The same with November 1 to 14, 2023 held out as a 2023 calibration block |
| `main_physics.py` | Physics baseline main script |
| `socal_physics.py` | Physics baseline helper functions |
| `physics_config.json` | Reference wiring, kept component, injection map and signs for the A-side physics baseline |
| `physics_config_b.json` | The B-side configuration with signs estimated from the A-side analogy, kept for reproducibility |
| `physics_config_b_v2.json` | The B-side configuration after the sign test: four supported breakers, two measurements excluded |
| `main_physicsfeatures.py` | Exports the physics residuals of both sides as `<YYYY-MM>_physics.npz` next to the feature files, with the availability table |
| `socal_physicsfeatures.py` | Physics feature export helper functions |
| `main_physicsscore.py` | Scores the physics baseline alone as an event detector, under the alarm rules of the models |
| `socal_physicsscore.py` | Physics scoring helper functions, built on `socal_score.py` |
| `main_signsearch.py` | Tests every sign combination of a configuration's current measurements on training weeks, with usable-count, repeatability and rank safeguards |
| `caltech_utils/` | Caltech's `utils` folder, unchanged: graph and admittance code |
| `caltech_utils/global_param.py` | Caltech's global settings, unchanged: the folder paths of the dataset and shared constants |
| `caltech_utils/math_utils.py` | Caltech's matrix helpers, unchanged: block matrices, permutations and the Kron reduction of an admittance matrix |
| `caltech_utils/phasor_utils.py` | Caltech's phasor code, unchanged: zero crossings, RMS, frequency and harmonics by FFT, and the alignment of phasors across meters |
| `caltech_utils/topology.py` | Caltech's network code, unchanged: reads the network files, builds the graph and the electrical graph, and computes the admittance matrices of lines and transformers |
| `caltech_utils/utils.py` | Caltech's general helpers, unchanged: reading and writing time series as CSV and Parquet files, and table utilities |
| `main_features.py` | Feature export main script |
| `socal_features.py` | Feature export helper functions |
| `main_latefeatures.py` | Writes the late-capture files `<YYYY-MM>_late.npz` the neighbor-angle input needs, and prints where the input is available |
| `socal_angdiff.py` | Neighbor angle difference helper functions, shared by the model and by `main_latefeatures.py` |
| `main_graph.py` | Writes `graph.json` |
| `graph.json` | The grid's electrical graph: nodes, edges with admittance, meter placement |
| `graph.png` | Drawing of `graph.json` from the check script |
| `socal_metergraph.py` | Meter graph helper functions: paths through unmetered nodes |
| `main_metergraph.py` | Writes `graph_meters.json` from `graph.json` |
| `graph_meters.json` | The meter graph: one node per meter, binary edges with their physical paths |
| `graph_meters.png` | Drawing of `graph_meters.json` from the check script |
| `main_metergraphs.py` | Writes `graph_meters_periods.json`, the time-indexed meter graph |
| `graph_meters_periods.json` | One meter edge set per distinct wiring and the periods each was in force |
| `main_electricalweights.py` | Writes `graph_meters_periods_pu.json`, the time-indexed meter graph with electrical edge weights |
| `socal_electricalweights.py` | Electrical edge weight helper functions |
| `graph_meters_periods_pu.json` | The time-indexed meter graph with electrical edge weights |
| `graph_meters_periods_pu_report.csv` | The report printed when the weighted graph was built |
| `socal_modeldata.py` | Model data side: feature loading, scale, inputs, windows |
| `socal_models.py` | Models, persistence, loss, training loop, residual output |
| `socal_sendergate.py` | Sender gating: a meter without usable history sends no message |
| `socal_maskpolicy.py` | Which meters may be hidden in masked forecasting, window by window |
| `main_maskpopulation.py` | Counts, on the real data, the targets masked forecasting can use under the `available_neighbor` policy |
| `main_gru.py` | Train and score the no-graph GRU baseline |
| `main_gnn.py` | Train and score the graph models (GCN, GAT, GraphSAGE, TAGConv by `--kind`), with the topology ablation options, sender gating, the masked objective, the neighbor-angle and physics inputs, and the time-indexed graph |
| `main_gcn.py` | Wrapper that runs `main_gnn.py`, whose default kind is the GCN, kept so earlier commands work |
| `socal_score.py` | Event-detection scoring method |
| `main_score.py` | Score one run: model and persistence, channel or grid statistic, own or shared slots, full period or without a period, scoring version 1 or 2 |
| `meters.txt` | The 22 meters, one per line |
| `requirements.txt` | Python packages |
| `topology/` | Caltech's network description, breaker status files, change logs |
| `checks/` | The check scripts, listed one by one in the next table |
| `README.md` | This file |
| `.gitignore` | The files git leaves out of the repository, such as the downloaded data and the credentials file |

### Check scripts of the `checks/` folder

Each script is a single file, run from the root folder of the repository. The scripts read data and print results. They train no model.

| File | Purpose |
|------|---------|
| `checks/main_alarmcheck.py` | Where a run's alarms come from on a block. |
| `checks/main_angdiffcheck.py` | The neighbor angle difference input. |
| `checks/main_anglecheck.py` | Alignment reasons, within-meter phase separations, cross-meter angles against a reference, same-node pairs. |
| `checks/main_breakerdata.py` | The breaker records of egauge_3 and egauge_4 against their own measurements. |
| `checks/main_ch146.py` | Log-time check on breaker cb_146: the current of egauge_7 per minute around the logged opening and closing. |
| `checks/main_channelcheck.py` | One meter day by day: current level, data quality, residuals. |
| `checks/main_clocks.py` | Clock consistency across meters: the gap in each meter's readings nearest to known moments, against the logged time. |
| `checks/main_coveragecheck.py` | Empirical coverage of a run's saved thresholds on every scored block, roles kept apart, counts beside every rate. |
| `checks/main_dst.py` | Daylight saving check: whether the meter timestamps follow local clock time or fixed standard time. |
| `checks/main_dynamicgraphcheck.py` | The time-indexed graph integration in the training code. |
| `checks/main_electricalcheck.py` | The electrical edge weights before training. |
| `checks/main_eventoverlap.py` | Filtered against unfiltered physics results inside and outside a device's logged open-switch interval, with the late meters, dropped readings and recovered slots counted. |
| `checks/main_exclusioncheck.py` | Regression test of the sensitivity exclusion. |
| `checks/main_forecastcheck.py` | What the model forecast, in physical units, over chosen windows. |
| `checks/main_freqcheck.py` | Channel frequency against the voltage. |
| `checks/main_graphcheck.py` | Graph consistency and drawing. |
| `checks/main_graphdelivery.py` | The time-indexed graph reaches the model, on the real file and on fixtures. |
| `checks/main_islandcheck.py` | Why a meter is isolated in the meter graph. |
| `checks/main_latealigncheck.py` | The late-capture files against the processed tables. |
| `checks/main_logtime.py` | Log-time check: whether the September 2023 logged events show in the readings at the logged minute or one hour earlier. |
| `checks/main_maskalarmcheck.py` | Where a run's quiet-block exceedances come from, under its frozen thresholds. |
| `checks/main_maskcheck.py` | A masked run forecasts hidden meters from their neighbors, not from their own history. |
| `checks/main_maskedleakcheck.py` | Leakage test on a trained masked run. |
| `checks/main_maskedtimeline.py` | Masked forecasting on the time-indexed graph before training. |
| `checks/main_metergraphcheck.py` | The meter graph against `graph.json`, and that the training code loads it. |
| `checks/main_metergraphscheck.py` | The time-indexed meter graph: periods, lookup, timing rule, blocks, rebuild. |
| `checks/main_neighboravail.py` | How often a meter's neighbors have no usable history. |
| `checks/main_neighborcheck.py` | Whether a trained graph model's forecasts respond to its neighbors' histories, with an angle summary. |
| `checks/main_offsettriggers.py` | Which meter caused each slot the capture-time filter rejected, with only-trigger counts. |
| `checks/main_physics_events.py` | Physics residual against the events. |
| `checks/main_physicsdaily.py` | Physics results day by day, with folder comparison. |
| `checks/main_physicsinputcheck.py` | The safeguards around the physics inputs. |
| `checks/main_physicsterms.py` | Physics residual by term and hour, objective verified, two solvers. |
| `checks/main_residualcheck.py` | Model residual distributions against persistence per channel. |
| `checks/main_runcompare.py` | Saved runs compared before they are reused in a new comparison. |
| `checks/main_scoreview.py` | The primary and grid score files side by side. |
| `checks/main_sendergate.py` | Tests of sender gating before training. |
| `checks/main_senscompare.py` | A run's sensitivity files against its primary files. |
| `checks/main_summary.py` | Plain-language summary of one or more scored runs from their score files, with `--plot` figures: detection grid, quiet-block false alarms, delays. |
| `checks/main_timingcheck.py` | Aligned-angle deviation by capture offset, and the alignment steps traced from the raw rows. |
| `checks/main_topologyaudit.py` | The fixed graph against the switch records over the whole record. |
| `checks/main_weighteddelivery.py` | The model receives the electrical weights. |
| `checks/step116_printed_figures.json` | Run times and memory figures printed by earlier steps, read by Step 116. |
