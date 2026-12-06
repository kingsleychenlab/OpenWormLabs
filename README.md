# OpenWormLabs

Worm tracking you can check. OpenWormLabs follows every *C. elegans* worm in videos of crawling or swimming worms,
draws the tracking on the video so you can check it by eye, and compares strains.

Made by Kingsley Chen.

## Install

**Mac app** (Apple silicon, macOS 14 or newer): download `OpenWormLabs-<version>-mac-arm64.dmg` from
[Releases](https://github.com/kingsleychenlab/OpenWormLabs/releases), open it and drag OpenWormLabs into Applications. Then open it from Applications. It opens in your browser. Click its Dock icon to open the browser
again, and quit it to stop it. What you enter and what it computes are kept in the `OpenWormLabs` folder in your
home folder.

The app is not signed with an Apple Developer ID, so the first time macOS refuses to open it. Click Done, open
System Settings > Privacy & Security, click Open Anyway next to OpenWormLabs, and confirm.

**From source** (any computer with Python 3.11):

```
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

Then open the app with `.venv/bin/openwormlabs`.

## Use

Everything happens in the app, which runs on your own computer and opens in your browser. Nothing is uploaded.

1. Open the app.
2. Choose the folder that holds your videos (the Mac app shows a folder dialog; otherwise paste the folder's path).
   AVI, MP4, MOV and MKV files in it and its subfolders are listed. Videos are only read, never changed.
3. **Set up** the videos: crawling or swimming, the prep date and the strain. To set up several at once, select them
   in the list (filter the list and select all, or shift-click a range). To give the wells of a video different
   strains or to draw a scale, open the video's Setup. Nothing is taken from file or folder names, and a video that
   is not set up is not analysed.
4. Press **Run**. New videos are tracked (a few minutes each), videos whose setup changed are updated, then strains
   are compared. You can keep working while it runs.
5. For swimming videos, check the strain in each well once the wells have been found, then press Run again.
6. **Review** the tracking: click a worm to confirm or fix its head end, mark an ID switch, or mark an object that is
   not a worm. Each fix is saved as a hand label.
7. Open **Results** to compare strains.

Each video also gets quality warnings (flicker, blur, crowding, low detection) before its numbers are used.

## What it measures

- Crawling: speed, reversals, and time spent going forward, reversing, turning and paused.
- Swimming: thrash rate and share of time active.
- Both: body posture (eigenworms) and how often each behavior follows another.

Worms are summarised per video and videos per group (one strain from one prep date). Groups are the unit of the
statistics, and every result shows how many groups it rests on. Every pair of strains in an assay is compared,
with the reference strain first (`reference_strain` in `configs/pipeline.yaml`, N2 by default).

## Checking the tracking

- `.venv/bin/python -m openwormlabs.labelkit score` compares the current tracking with your review labels and
  writes `outputs/reports/review_labels.md`.
- The synthetic benchmark measures the pipeline on computer-made videos where the true answer is known:
  `python -m openwormlabs.bench tracking-eval`, `python -m openwormlabs.bench headtail-eval` and
  `python -m openwormlabs.bench_reversal TEST`. The Results page shows the outcome against the targets in
  `configs/gates.yaml`. Run `python -m openwormlabs.bench break-model` first to give the simulated videos the
  same gaps in tracking as your own tracked videos.

## Folders

| folder | holds |
|---|---|
| `src/openwormlabs` | the code: one file per pipeline stage, `app/` for the app |
| `configs` | every parameter, each with its unit and the reason for its value |
| `labels` | what you enter in the app: the video folder, the setup of each video and your review labels |
| `outputs` | everything the pipeline writes (safe to delete and re-run) |

The Mac app keeps `labels` and `outputs` in `~/OpenWormLabs`. The folders can also be set in `configs/paths.yaml` or
with `OPENWORMLABS_VIDEO_ROOT`, `OPENWORMLABS_OUTPUTS_ROOT` and `OPENWORMLABS_LABELS_ROOT` (for example on a computer
without a browser).

## Commands

```
openwormlabs                         open the app
openwormlabs run                     what Run in the app does: track new videos, update changed ones, compare
openwormlabs run [all|<video_id>]    every pipeline stage, then the analysis
openwormlabs <stage> [all|<video_id>]  one stage: roi, detect, track, skeleton, headtail, features, quality
openwormlabs analysis                compare strains over every tracked video
```

## Tests

```
.venv/bin/python -m pytest
OPENWORMLABS_E2E=1 .venv/bin/python -m pytest tests/test_app_e2e.py   # the app in a real browser (needs Chrome)
```

Tests that need pipeline results skip themselves on a computer that has none.

## Build the Mac app

On a Mac, after the source install:

```
packaging/macos/build.sh                                                  # dist/OpenWormLabs-<version>-mac-<arch>.dmg
open dist/OpenWormLabs-*.dmg
.venv/bin/python packaging/macos/check_app.py /Volumes/OpenWormLabs/OpenWormLabs.app   # the built app, end to end
```

The app is built for the processor of the Mac that builds it (Apple silicon or Intel). Users skip the Open Anyway
step only if the app is signed with an Apple Developer ID and notarized by Apple.
