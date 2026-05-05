# DICOM Video Exporter version 2.1.1

Export a DICOM folder into one MOV video per DICOM image series. This keeps common MRI sequences such as T1, T2, FLAIR, DWI, and ADC separated by their DICOM `SeriesInstanceUID`.

## Install

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> On macOS with Homebrew Python, you may also need: `brew install python-tk`

## Desktop app

Run without arguments to open the Tkinter app:

```powershell
python dicom_video_exporter.py
```

Choose an input DICOM folder, choose an output folder, then click **Export Videos**. The app includes a **progress bar** that tracks each series and a **Cancel** button to stop the export after the current series finishes.

## Command line

Export all detected series:

```powershell
python dicom_video_exporter.py "C:\path\to\dicoms" -o "C:\path\to\videos"
```

List detected sequences without exporting:

```powershell
python dicom_video_exporter.py "C:\path\to\dicoms" --list
```

Common options:

```powershell
python dicom_video_exporter.py "C:\path\to\dicoms" -o videos --fps 8 --overwrite
python dicom_video_exporter.py "C:\path\to\dicoms" -o videos --use-dicom-window
python dicom_video_exporter.py "C:\path\to\dicoms" -o videos --clip 0.5 99.5
python dicom_video_exporter.py "C:\path\to\dicoms" -o videos --no-overlay
```

## Features

### Patient Info Overlay (default: on)

Each exported video includes a solid black info bar above the image showing patient and series metadata. The medical image itself remains completely unobstructed. The bar displays:

- **Patient name** and **Patient ID**
- **Series number**, **Series description**, **Modality**, and **Study date**
- **Institution name**

The text automatically wraps to multiple lines when the frame is too narrow. The frame height expands to fit the bar. To disable the overlay:

- **CLI**: `--no-overlay`
- **GUI**: Uncheck **Show patient info overlay**

### DICOM Window Settings (`--use-dicom-window`)

DICOM files can store **Window Center** and **Window Width** values (VOI LUT) that define how the raw pixel data should be mapped to displayable grayscale. These are set by the scanner operator or the imaging protocol to highlight specific tissue contrast (e.g. brain parenchyma, bone, lung).

- **Off (default)**: The exporter ignores these tags and normalises pixel values using percentile clipping (see below). This gives consistent results across series regardless of what window settings were saved.
- **On**: The exporter applies the stored VOI LUT before normalisation, producing output that matches what was shown on the scanner console or PACS viewer.

Use this when the DICOM window settings are important for your review (e.g. soft-tissue vs. bone windows in CT).

### Percentile Clip (`--clip LOW HIGH`)

Controls how grayscale pixel values are mapped to the 0–255 display range. Default is `1.0 99.0`, meaning the bottom 1% and top 1% of pixel values are clipped before scaling. This removes extreme outliers that would otherwise compress the useful contrast range.

- `--clip 0 100` — no clipping, use full min/max range
- `--clip 0.5 99.5` — lighter clipping
- `--clip 5 95` — aggressive clipping for higher contrast

This setting is ignored when `--use-dicom-window` is enabled and the DICOM file contains valid window values.

### Frames Per Second (`--fps`)

Sets the playback speed of the exported video. Default is `8` FPS. Lower values (e.g. `4–8`) are useful for slow scrolling through thick-slice series; higher values (e.g. `24–30`) work better for cine loops or thin-slice volumes.

### Minimum Frames (`--min-frames`)

Skip any series with fewer than this many DICOM files. Default is `2`. Set to `1` to export single-image series as a one-frame video.

### Overwrite (`--overwrite`)

By default, existing MOV files are skipped. Pass `--overwrite` to re-export and replace them.

### Recursive Scanning (default: on)

By default, all subfolders are scanned. Use `--no-recursive` to limit scanning to the top-level input folder only.

## How It Groups Videos

Each output video is one DICOM series, identified by `SeriesInstanceUID`. The filename follows the pattern:

```
{PatientName}_{InstitutionName}_{StudyDate}_{SeriesDescription}.mov
```

Each part is included only when the corresponding DICOM tag is present. Special characters are replaced with underscores.

Slices are sorted using `ImagePositionPatient` and `ImageOrientationPatient` when available, then fall back to `SliceLocation`, `InstanceNumber`, and filename.

## Notes

- MOV export uses `imageio-ffmpeg` with H.264 (`yuv420p` pixel format for broad compatibility).
- DICOM files without image pixels are skipped.
- Unsupported or unreadable DICOM files are skipped and reported in the log.
- This is intended for visual review/export, not diagnostic-quality post-processing.

