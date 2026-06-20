# PCB Pick-and-Place

Core code for an automated PCB component detection and pick-and-place system.

## Contents
- **ML detection** — `camera_detection.py`, training notebooks, and the trained
  model (`hf-space/best-4.pt`) with an inference server (`hf-space/`).
- **Camera calibration** — `camera_calibration.npz`, `coordinate_transform.npz`,
  and `calibration_images/`.
- **Printer / gantry control** — `workflow/` (printer + Arduino control, prober)
  and `touch_detection.py`.
- **Firmware** — Arduino sketches: `bltouch_test/`, `spi_test/`, `vacuum_test/`,
  `sketch_jan26a/`.
- **Generated programs** — `component_pickup_*.gcode`.

## Setup
```bash
pip install -r requirements.txt
```

## Note
`workflow/main.py` has a hardcoded Moonraker/printer LAN address — update it for
your network before running.

## Large assets not included in this bundle
To keep the download small, two large items were left out of this initial commit:
- `hf-space/best-4.pt` — trained YOLO weights (~54 MB)
- `calibration_images/` — raw calibration photos (~50 MB); the computed results
  (`camera_calibration.npz`, `coordinate_transform.npz`) ARE included.

Add the model after creating the repo, e.g.:
```bash
cp /path/to/best-4.pt hf-space/best-4.pt
git add hf-space/best-4.pt && git commit -m "Add trained model weights"
```
