# Labels

What you enter in the app. The pipeline reads these files but never writes them, and they are not part of the
repository (only this README is).

| path | holds | written by |
|---|---|---|
| `settings.json` | the video folder | the Videos page |
| `setup/<video_id>.json` | assay, prep date, strain per well, scale line | the Setup screen |
| `review/<video_id>.csv` | your fixes to the tracking: head ends, ID checks, objects that are not worms | the Review screen |

Review labels are positions in the video (frame, x, y), so they can score any later version of the pipeline:
`python -m openwormlabs.labelkit score`.
