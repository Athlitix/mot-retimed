# mot-retimed

Re-timed clocks and exit/occlusion labels for **DanceTrack** and **SportsMOT**, with the audit and probe code of

> **MOT Ground Truth Is Not Ground Truth for Dynamics: A Data Audit and a Pre-registered Identity Probe of Video Models**
> Girish Kumar Adari (Athlitix Inc.). Data4VFM Workshop at WACV 2027.
> [OpenReview](https://openreview.net/forum?id=leKWC0b8pp)

## The problem

Both benchmarks are distributed as frames at a nominal rate (DanceTrack 20 fps, SportsMOT 25 fps). Many of their
videos were converted from a higher frame rate by dropping one source frame per period, so one frame interval in
every 2, 4 or 5 is twice as long as the others. Treating the frames as evenly spaced makes every person appear
to speed up and slow down once per period, and the same cadence is present in the ground-truth boxes.

| | Sequences with a periodic drop | Periods |
|---|---|---|
| DanceTrack (train + val) | 61 of 65 | 2, 4 and 5 frames (31, 17 and 13 sequences) |
| SportsMOT (train + val) | 27 of 90 | 5 frames |

On the 13 re-timable drop-affected SportsMOT val sequences, giving a tracker the corrected clock raises HOTA by
1.2 to 1.5 points for SORT and ByteTrack with detections held fixed (pre-registered), and by 2.1 for OC-SORT
(exploratory). BoT-SORT and ARC-SORT, which compensate camera motion, do not gain. On DanceTrack no tracker gains
beyond a wrong-phase placebo.

A ground-truth "absence" also means different things in the two datasets: 377 of 385 SportsMOT val absences are
exits from the field of view, and 1,192 of 1,211 DanceTrack val absences are occlusions.

## What is here

```
retimed/
  mot_retimed.py            loader (numpy only)
  dancetrack/               CC BY 4.0
    clock_{train,val}.csv   one timestamp per frame
    sequences.csv           per-sequence audit record
    absences_{train,val}.csv  every GT absence of >= 2 frames, labelled exit or occlusion
    probe_episodes.csv      the frozen dev/test episodes of the identity probe
  sportsmot/                CC BY-NC 4.0, same files
src/, scripts/, tests/, configs/   the pipeline that produced them and the paper's numbers
prereg/                     pre-registration, amendments and frozen predictions
docs/results/               frozen result tables behind every number in the paper
```

No video, image or original annotation file of either dataset is included. The test splits are not covered.

## Use the clocks

```python
import sys; sys.path.insert(0, "retimed")
from mot_retimed import load_clock, virtual_steps

ts = load_clock("sportsmot", "val")["v_00HRwkvvjtQ_c005"]   # seconds; ts[i] is frame i + 1
dt = ts[1:] - ts[:-1]                                        # use instead of 1 / fps
velocity = (x[1:] - x[:-1]) / dt                             # any per-frame quantity x
```

To re-time a SORT-family tracker, run one extra motion-model **predict** step (no update, no output) before each
frame that follows a dropped source frame:

```python
k = virtual_steps(ts)            # k[i] extra predict steps before frame i + 1
for i, detections in enumerate(frames):
    for _ in range(k[i]):
        tracker.predict_only()   # your tracker's Kalman predict, without association
    tracker.update(detections)
```

`scripts/e14_tracker_retime.py` is the implementation used in the paper.

## File formats

**`clock_<split>.csv`**: `seq, frame, ts`. `frame` is 1-based as in the dataset; `ts` is in seconds and starts at 0.

**`sequences.csv`**, one row per sequence:

| Column | Meaning |
|---|---|
| `status` | `nominal` (no drop found, uniform clock), `retimed`, `retiming_partial`, or `retiming_refuted` |
| `drop_detected`, `period` | whether a periodic drop was found in the pixel frame differences, and its period in frames |
| `nominal_fps`, `source_fps` | the dataset's frame rate and the inferred rate before conversion |
| `phase_changes` | number of times the drop phase shifts within the sequence |
| `pixel_excess` | autocorrelation excess of the frame-difference series at the period |
| `label_excess_nominal`, `label_excess_retimed` | the same excess in GT box acceleration, before and after re-timing |

**`absences_<split>.csv`**, one row per absence of a GT identity that later returns: `label` (`exit` or
`occlusion`), `last_visible_frame`, `return_frame`, `hidden_frames`, `hidden_s` (on the re-timed clock), the last
and first boxes (`xd..hd`, `xr..hr`, pixels, xywh), and the border and frustum tests behind the label.

**`probe_episodes.csv`**: the 2,298 probe episodes with `role` (`dev` or `test`), `duration_bin`, the look-alike
candidate ids and the ambiguity tercile.

## Caveats

- **Eight SportsMOT val clips need care.** Point tracks (CoTracker3) confirm the re-timing on one broadcast, refute
  it on `v_i2_L4qquVg0` (4 clips, `retiming_refuted`) and confirm it only partly on `v_ITo3sCnpw_k` (4 clips,
  `retiming_partial`). `load_clock` returns the nominal clock for the refuted clips unless you pass `safe=False`.
  The paper excludes both broadcasts from its dynamics statistics.
- Re-timing removes most of the cadence from the labels, not all of it (median lag-5 excess 0.71 to 0.155 on
  affected SportsMOT val sequences).
- On DanceTrack the label check is clear at period 4 and blurred by annotation jitter at period 2.
- Hidden durations in the label files use the detected clock for every sequence. Durations move by at most one
  source frame between clocks.
- The exit/occlusion labels come from a border test plus a motion-propagated frustum test, not from human
  annotation.

## Reproduce

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
pytest tests/test_cadence.py tests/test_episodes.py
```

The scripts expect the datasets under `data/DanceTrack` and `data/SportsMOT` and write to `data/derived/` and
`results/`. The analysis package is named `permahorizon`, the project's working name during pre-registration;
the name is kept so that the pre-registered module paths stay valid.

| Step | Script |
|---|---|
| Frame-drop audit and re-timed clocks | `scripts/run_retime.py`, `scripts/run_cadence_controls.py` |
| Camera motion for the exit test | `scripts/run_cmc.py` |
| Absences and exit/occlusion labels | `scripts/run_census.py` |
| Tracker re-timing (needs [ARC-SORT](https://github.com/Athlitix/ARC-SORT) and its environment) | `scripts/e14_tracker_retime.py`, `scripts/e14_analyze.py` |
| Identity probe read-outs | `scripts/run_lookalike.py`, `scripts/build_packs.py`, `scripts/run_readout.py` |
| Probe statistics and tables | `scripts/analyze_ledger.py`, `scripts/analyze_ledger_by_dataset.py`, `scripts/figures/` |

The pre-registration is `prereg/PREREGISTRATION_v1.md`; each amendment is a separate dated file, and
`docs/results/disclosures.md` lists every deviation. Some comments and pre-registration files refer to internal
review notes that are not part of this release.

## Licences

| What | Licence |
|---|---|
| Code, except `third_party/` | Apache-2.0 (`LICENSE`) |
| `retimed/dancetrack/` | CC BY 4.0, following the DanceTrack annotations |
| `retimed/sportsmot/` | CC BY-NC 4.0, following SportsMOT |
| `third_party/jepa/` | CC BY-NC 4.0 (Meta's V-JEPA code; needed only for the V-JEPA probe) |
| `third_party/arcsort/` | Apache-2.0 |

## Citation

```bibtex
@inproceedings{adari2027motretimed,
  title     = {{MOT} Ground Truth Is Not Ground Truth for Dynamics: A Data Audit and a Pre-registered Identity Probe of Video Models},
  author    = {Adari, Girish Kumar},
  booktitle = {Data4VFM Workshop at WACV (non-archival)},
  year      = {2027}
}
```

Please also cite [DanceTrack](https://github.com/DanceTrack/DanceTrack) and
[SportsMOT](https://github.com/MCG-NJU/SportsMOT) when you use the derived files.
