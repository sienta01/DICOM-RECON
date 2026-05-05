# DICOM Video Exporter version 2.1.1
# Author: https://github.com/sienta01
# Update Date: 2026.05.05

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import imageio.v2 as imageio
import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut


LOGGER = logging.getLogger("dicom_video_exporter")


@dataclass(frozen=True)
class DicomImageRef:
    path: Path
    series_uid: str
    series_label: str
    patient_id: str
    patient_name: str
    study_uid: str
    study_date: str
    series_number: str
    institution_name: str
    modality: str
    sort_value: float | None
    instance_number: int | None
    acquisition_time: str


@dataclass
class DicomSeries:
    uid: str
    label: str
    patient_id: str
    patient_name: str
    study_uid: str
    study_date: str
    series_number: str
    institution_name: str
    modality: str
    images: list[DicomImageRef] = field(default_factory=list)

    @property
    # filename settings
    def output_stem(self) -> str:
        parts = []
        if self.modality:
            parts.append(self.modality)
        if self.patient_name:
            parts.append(self.patient_name)
        if self.institution_name:
            parts.append(self.institution_name)
        if self.study_date:
            parts.append(format_dicom_date(self.study_date))
        parts.append(self.label or "dicom_series")
        return sanitize_filename("_".join(parts))


def sanitize_filename(value: str) -> str:
    value = re.sub(r"[^\w.\- ]+", "_", value.strip(), flags=re.ASCII)
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("._") or "dicom_series"


def get_text(ds: Dataset, name: str, default: str = "") -> str:
    value = getattr(ds, name, default)
    if value is None:
        return default
    return str(value).strip()


def get_int(ds: Dataset, name: str) -> int | None:
    value = getattr(ds, name, None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def get_float_list(ds: Dataset, name: str, expected_len: int) -> list[float] | None:
    value = getattr(ds, name, None)
    if value is None:
        return None
    try:
        result = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if len(result) != expected_len:
        return None
    return result


def slice_sort_value(ds: Dataset) -> float | None:
    position = get_float_list(ds, "ImagePositionPatient", 3)
    orientation = get_float_list(ds, "ImageOrientationPatient", 6)
    if position and orientation:
        row = np.asarray(orientation[:3], dtype=float)
        col = np.asarray(orientation[3:], dtype=float)
        normal = np.cross(row, col)
        norm = np.linalg.norm(normal)
        if norm > 0:
            return float(np.dot(np.asarray(position, dtype=float), normal / norm))

    value = getattr(ds, "SliceLocation", None)
    if value is not None:
        try:
            return float(value)
        except (TypeError, ValueError):
            pass

    instance_number = get_int(ds, "InstanceNumber")
    if instance_number is not None:
        return float(instance_number)

    return None


def sequence_label(ds: Dataset) -> str:
    candidates = [
        get_text(ds, "SeriesDescription"),
        get_text(ds, "ProtocolName"),
        get_text(ds, "SequenceName"),
        get_text(ds, "ScanningSequence"),
    ]
    return next((candidate for candidate in candidates if candidate), "DICOM Sequence")


def iter_candidate_files(input_dir: Path, recursive: bool) -> Iterable[Path]:
    if input_dir.is_file():
        yield input_dir
        return

    iterator = input_dir.rglob("*") if recursive else input_dir.glob("*")
    for path in iterator:
        if path.is_file():
            yield path


def inspect_dicom(path: Path) -> DicomImageRef | None:
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
    except (InvalidDicomError, OSError, PermissionError, ValueError) as exc:
        LOGGER.debug("Skipping %s: %s", path, exc)
        return None

    if not hasattr(ds, "Rows") or not hasattr(ds, "Columns"):
        return None

    series_uid = get_text(ds, "SeriesInstanceUID")
    if not series_uid:
        series_uid = f"NO_SERIES_UID::{path.parent}"

    study_uid = get_text(ds, "StudyInstanceUID")
    patient_id = get_text(ds, "PatientID")
    patient_name = get_text(ds, "PatientName")
    study_date = get_text(ds, "StudyDate")
    series_number = get_text(ds, "SeriesNumber")
    institution_name = get_text(ds, "InstitutionName")
    modality = get_text(ds, "Modality")

    return DicomImageRef(
        path=path,
        series_uid=series_uid,
        series_label=sequence_label(ds),
        patient_id=patient_id,
        patient_name=patient_name,
        study_uid=study_uid,
        study_date=study_date,
        series_number=series_number,
        institution_name=institution_name,
        modality=modality,
        sort_value=slice_sort_value(ds),
        instance_number=get_int(ds, "InstanceNumber"),
        acquisition_time=get_text(ds, "AcquisitionTime"),
    )


def discover_series(input_dir: Path, recursive: bool = True) -> list[DicomSeries]:
    series_by_uid: dict[str, DicomSeries] = {}

    for path in iter_candidate_files(input_dir, recursive):
        image_ref = inspect_dicom(path)
        if image_ref is None:
            continue

        series = series_by_uid.get(image_ref.series_uid)
        if series is None:
            series = DicomSeries(
                uid=image_ref.series_uid,
                label=image_ref.series_label,
                patient_id=image_ref.patient_id,
                patient_name=image_ref.patient_name,
                study_uid=image_ref.study_uid,
                study_date=image_ref.study_date,
                series_number=image_ref.series_number,
                institution_name=image_ref.institution_name,
                modality=image_ref.modality,
            )
            series_by_uid[image_ref.series_uid] = series

        series.images.append(image_ref)

    series = list(series_by_uid.values())
    for item in series:
        item.images.sort(
            key=lambda image: (
                image.sort_value is None,
                image.sort_value if image.sort_value is not None else math.inf,
                image.instance_number if image.instance_number is not None else math.inf,
                image.acquisition_time,
                str(image.path),
            )
        )

    series.sort(key=lambda item: (safe_int(item.series_number), item.label.lower(), item.uid))
    return series


def safe_int(value: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 999999


def as_frame_list(ds: Dataset, pixel_array: np.ndarray) -> list[np.ndarray]:
    samples_per_pixel = int(getattr(ds, "SamplesPerPixel", 1) or 1)

    if samples_per_pixel > 1:
        if pixel_array.ndim == 3:
            return [pixel_array]
        if pixel_array.ndim == 4:
            return [pixel_array[i] for i in range(pixel_array.shape[0])]

    if pixel_array.ndim == 2:
        return [pixel_array]
    if pixel_array.ndim == 3:
        return [pixel_array[i] for i in range(pixel_array.shape[0])]

    raise ValueError(f"Unsupported pixel shape: {pixel_array.shape}")


def load_series_frames(series: DicomSeries, use_dicom_window: bool) -> tuple[list[np.ndarray], bool]:
    frames: list[np.ndarray] = []
    is_color = False

    for image in series.images:
        try:
            ds = pydicom.dcmread(image.path, force=True)
            pixel_array = ds.pixel_array
            pixel_array = apply_modality_lut(pixel_array, ds)
            if use_dicom_window:
                pixel_array = apply_voi_lut(pixel_array, ds)
        except Exception as exc:
            LOGGER.warning("Could not decode %s: %s", image.path, exc)
            continue

        photometric = get_text(ds, "PhotometricInterpretation").upper()
        samples_per_pixel = int(getattr(ds, "SamplesPerPixel", 1) or 1)
        image_is_color = samples_per_pixel > 1
        is_color = is_color or image_is_color

        for frame in as_frame_list(ds, np.asarray(pixel_array)):
            if image_is_color:
                if frame.shape[-1] == 4:
                    frame = frame[..., :3]
                frames.append(np.asarray(frame))
            else:
                frame = np.asarray(frame, dtype=np.float32)
                if photometric == "MONOCHROME1":
                    frame = -frame
                frames.append(frame)

    return frames, is_color


def _unify_frame_shapes(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Resize all 2-D frames to the most common (height, width) via crop/pad."""
    if not frames:
        return frames

    shapes = [f.shape[:2] for f in frames]
    if len(set(shapes)) == 1:
        return frames  # already uniform

    # Pick the most common shape as target
    from collections import Counter
    target_h, target_w = Counter(shapes).most_common(1)[0][0]
    LOGGER.debug("Unifying frame shapes to (%d, %d); %d unique shapes detected",
                 target_h, target_w, len(set(shapes)))

    unified: list[np.ndarray] = []
    for frame in frames:
        h, w = frame.shape[:2]
        if (h, w) == (target_h, target_w):
            unified.append(frame)
            continue
        # Crop or zero-pad to target size
        shape = (target_h, target_w) if frame.ndim == 2 else (target_h, target_w, frame.shape[2])
        new = np.zeros(shape, dtype=frame.dtype)
        copy_h = min(h, target_h)
        copy_w = min(w, target_w)
        new[:copy_h, :copy_w] = frame[:copy_h, :copy_w]
        unified.append(new)
    return unified


def normalize_grayscale_frames(frames: list[np.ndarray], percentile_clip: tuple[float, float]) -> list[np.ndarray]:
    if not frames:
        return []

    frames = _unify_frame_shapes(frames)
    stack = np.stack([np.asarray(frame, dtype=np.float32) for frame in frames], axis=0)
    lower, upper = np.percentile(stack[np.isfinite(stack)], percentile_clip)
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        lower = float(np.nanmin(stack))
        upper = float(np.nanmax(stack))
    if upper <= lower:
        upper = lower + 1.0

    stack = np.clip((stack - lower) / (upper - lower), 0.0, 1.0)
    stack = (stack * 255.0).round().astype(np.uint8)
    return [np.repeat(frame[..., None], 3, axis=2) for frame in stack]


def normalize_color_frames(frames: list[np.ndarray]) -> list[np.ndarray]:
    normalized: list[np.ndarray] = []
    for frame in frames:
        frame = np.asarray(frame)
        if frame.ndim == 2:
            frame = np.repeat(frame[..., None], 3, axis=2)
        if frame.dtype == np.uint8:
            normalized.append(frame[..., :3])
            continue
        frame = frame.astype(np.float32)
        finite = frame[np.isfinite(frame)]
        if finite.size == 0:
            normalized.append(np.zeros((*frame.shape[:2], 3), dtype=np.uint8))
            continue
        low = float(np.percentile(finite, 1))
        high = float(np.percentile(finite, 99))
        if high <= low:
            high = low + 1.0
        frame = np.clip((frame - low) / (high - low), 0.0, 1.0)
        normalized.append((frame[..., :3] * 255.0).round().astype(np.uint8))
    return normalized


def ensure_video_frame_shape(frames: list[np.ndarray]) -> list[np.ndarray]:
    if not frames:
        return []

    min_height = min(frame.shape[0] for frame in frames)
    min_width = min(frame.shape[1] for frame in frames)
    min_height -= min_height % 2
    min_width -= min_width % 2
    min_height = max(min_height, 2)
    min_width = max(min_width, 2)

    result = []
    for frame in frames:
        cropped = frame[:min_height, :min_width]
        result.append(np.ascontiguousarray(cropped))
    return result


def format_dicom_date(date_str: str) -> str:
    """Format DICOM date YYYYMMDD as YYYY-MM-DD."""
    if len(date_str) == 8 and date_str.isdigit():
        return f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
    return date_str


def _load_overlay_font(frame_height: int):
    """Try to load a TrueType font scaled to the frame, with a fallback."""
    from PIL import ImageFont

    size = max(11, min(frame_height // 25, 18))
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _pack_segments(segments: list[str], sep: str, max_width: int, draw, font) -> list[str]:
    """Pack text segments into lines that fit within max_width pixels."""
    if not segments:
        return []
    lines: list[str] = []
    current = segments[0]
    for seg in segments[1:]:
        candidate = current + sep + seg
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = seg
    lines.append(current)
    return lines


def burn_overlay(frames: list[np.ndarray], series: DicomSeries) -> list[np.ndarray]:
    """Burn patient/series metadata as a text overlay onto each frame."""
    from PIL import Image, ImageDraw

    if not frames:
        return frames

    font = _load_overlay_font(frames[0].shape[0])
    pad = 6
    frame_width = frames[0].shape[1]
    max_text_width = frame_width - pad * 2

    # Use a scratch image to measure text widths
    scratch = Image.fromarray(frames[0])
    sdraw = ImageDraw.Draw(scratch)

    # Collect metadata segments grouped by category
    id_segments: list[str] = []
    if series.patient_name:
        id_segments.append(series.patient_name)
    if series.patient_id:
        id_segments.append(f"ID: {series.patient_id}")

    series_segments: list[str] = []
    if series.series_number and series.label:
        series_segments.append(f"Series {series.series_number}: {series.label}")
    elif series.label:
        series_segments.append(f"Series: {series.label}")
    if series.modality:
        series_segments.append(f"Modality: {series.modality}")
    if series.study_date:
        series_segments.append(f"Date: {format_dicom_date(series.study_date)}")

    extra_segments: list[str] = []
    if series.institution_name:
        extra_segments.append(series.institution_name)

    # Pack each group into lines that fit the frame width
    sep = "  |  "
    lines: list[str] = []
    lines.extend(_pack_segments(id_segments, sep, max_text_width, sdraw, font))
    lines.extend(_pack_segments(series_segments, sep, max_text_width, sdraw, font))
    lines.extend(_pack_segments(extra_segments, sep, max_text_width, sdraw, font))

    if not lines:
        return frames

    text = "\n".join(lines)
    bbox = sdraw.multiline_textbbox((0, 0), text, font=font)
    bar_h = (bbox[3] - bbox[1]) + pad * 2
    # Round bar height up to even number so total frame height stays even
    bar_h += bar_h % 2

    result: list[np.ndarray] = []
    for frame in frames:
        img = Image.fromarray(frame)
        new_height = img.height + bar_h
        # Ensure even dimensions for H.264 / yuv420p
        new_width = img.width + (img.width % 2)
        new_height += new_height % 2

        canvas = Image.new("RGB", (new_width, new_height), (0, 0, 0))
        cdraw = ImageDraw.Draw(canvas)
        cdraw.multiline_text((pad, pad), text, fill=(255, 255, 255), font=font)
        canvas.paste(img, (0, bar_h))
        result.append(np.asarray(canvas))

    return result


def export_series_to_video(
    series: DicomSeries,
    output_dir: Path,
    fps: float,
    overwrite: bool,
    use_dicom_window: bool,
    percentile_clip: tuple[float, float],
    overlay: bool = True,
) -> Path | None:
    output_path = output_dir / f"{series.output_stem}.mov"
    if output_path.exists() and not overwrite:
        LOGGER.info("Skipping existing output: %s", output_path)
        return output_path

    raw_frames, is_color = load_series_frames(series, use_dicom_window)
    if not raw_frames:
        LOGGER.warning("No decodable frames for %s", series.label)
        return None

    if is_color:
        frames = normalize_color_frames(raw_frames)
    else:
        frames = normalize_grayscale_frames(raw_frames, percentile_clip)
    frames = ensure_video_frame_shape(frames)
    if overlay:
        frames = burn_overlay(frames, series)

    if not frames:
        LOGGER.warning("No usable frames for %s", series.label)
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        output_path,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        format="FFMPEG",
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    ) as writer:
        for frame in frames:
            writer.append_data(frame)

    LOGGER.info("Wrote %s (%d frames)", output_path, len(frames))
    return output_path


def export_all(
    input_dir: Path,
    output_dir: Path,
    fps: float = 12.0,
    recursive: bool = True,
    overwrite: bool = False,
    use_dicom_window: bool = False,
    min_frames: int = 2,
    percentile_clip: tuple[float, float] = (1.0, 99.0),
    overlay: bool = True,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[Path]:
    series_list = discover_series(input_dir, recursive=recursive)
    exportable = [s for s in series_list if len(s.images) >= min_frames]
    exported: list[Path] = []

    LOGGER.info("Found %d DICOM series (%d exportable)", len(series_list), len(exportable))
    for skipped in series_list:
        if len(skipped.images) < min_frames:
            LOGGER.info("Skipping %s: only %d file(s)", skipped.label, len(skipped.images))

    for index, series in enumerate(exportable):
        if cancel_event and cancel_event.is_set():
            LOGGER.info("Export cancelled by user.")
            break
        if progress_callback:
            progress_callback(index, len(exportable), series.label)
        LOGGER.info("Exporting %s (%d file(s))", series.label, len(series.images))
        output = export_series_to_video(
            series=series,
            output_dir=output_dir,
            fps=fps,
            overwrite=overwrite,
            use_dicom_window=use_dicom_window,
            percentile_clip=percentile_clip,
            overlay=overlay,
        )
        if output:
            exported.append(output)

    if progress_callback:
        progress_callback(len(exportable), len(exportable), "")
    return exported


def print_series_summary(series_list: list[DicomSeries]) -> None:
    if not series_list:
        print("No DICOM image series found.")
        return

    print(f"Found {len(series_list)} DICOM image series:")
    for index, series in enumerate(series_list, start=1):
        series_number = series.series_number or "-"
        print(
            f"{index:>3}. Series {series_number:>4} | "
            f"{series.label:<40} | {len(series.images):>4} file(s)"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a DICOM folder into one MOV video per DICOM series/sequence."
    )
    parser.add_argument("input", nargs="?", type=Path, help="DICOM file or folder to scan.")
    parser.add_argument("-o", "--output", type=Path, default=Path("exported_videos"))
    parser.add_argument("--fps", type=float, default=8, help="Video frames per second.")
    parser.add_argument("--no-recursive", action="store_true", help="Only scan the top-level input folder.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing MOV files.")
    parser.add_argument(
        "--use-dicom-window",
        action="store_true",
        help="Apply DICOM VOI/window settings when present.",
    )
    parser.add_argument(
        "--clip",
        nargs=2,
        type=float,
        default=(1.0, 99.0),
        metavar=("LOW", "HIGH"),
        help="Percentile clip used for grayscale normalization.",
    )
    parser.add_argument("--min-frames", type=int, default=2)
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable the patient/series info overlay on exported frames.",
    )
    parser.add_argument("--list", action="store_true", help="List detected series without exporting.")
    parser.add_argument("--gui", action="store_true", help="Open the desktop app.")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def run_cli(args: argparse.Namespace) -> int:
    configure_logging(args.verbose)

    if args.gui or args.input is None:
        run_gui()
        return 0

    input_dir = args.input.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()

    if not input_dir.exists():
        LOGGER.error("Input path does not exist: %s", input_dir)
        return 2

    recursive = not args.no_recursive
    if args.list:
        print_series_summary(discover_series(input_dir, recursive=recursive))
        return 0

    low, high = args.clip
    if not (0 <= low < high <= 100):
        LOGGER.error("--clip must satisfy 0 <= LOW < HIGH <= 100")
        return 2

    exported = export_all(
        input_dir=input_dir,
        output_dir=output_dir,
        fps=args.fps,
        recursive=recursive,
        overwrite=args.overwrite,
        use_dicom_window=args.use_dicom_window,
        min_frames=args.min_frames,
        percentile_clip=(low, high),
        overlay=not args.no_overlay,
    )

    if not exported:
        LOGGER.warning("No videos were exported.")
        return 1

    print("Exported videos:")
    for path in exported:
        print(f"  {path}")
    return 0


class TkLogHandler(logging.Handler):
    def __init__(self, textbox):
        super().__init__()
        self.textbox = textbox

    def emit(self, record: logging.LogRecord) -> None:
        message = self.format(record)
        self.textbox.after(0, self._append, message)

    def _append(self, message: str) -> None:
        self.textbox.configure(state="normal")
        self.textbox.insert("end", message + "\n")
        self.textbox.see("end")
        self.textbox.configure(state="disabled")


def run_gui() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("DICOM Video Exporter")
    root.geometry("760x560")

    input_var = tk.StringVar()
    output_var = tk.StringVar(value=str(Path.cwd() / "exported_videos"))
    fps_var = tk.StringVar(value="8")
    recursive_var = tk.BooleanVar(value=True)
    overwrite_var = tk.BooleanVar(value=False)
    window_var = tk.BooleanVar(value=False)
    overlay_var = tk.BooleanVar(value=True)
    status_var = tk.StringVar(value="Choose a DICOM folder to begin.")
    cancel_event = threading.Event()

    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(1, weight=1)
    frame.rowconfigure(11, weight=1)

    ttk.Label(frame, text="Input").grid(row=0, column=0, sticky="w", pady=4)
    ttk.Entry(frame, textvariable=input_var).grid(row=0, column=1, sticky="ew", pady=4)
    ttk.Button(
        frame,
        text="Browse",
        command=lambda: input_var.set(filedialog.askdirectory() or input_var.get()),
    ).grid(row=0, column=2, padx=(8, 0), pady=4)

    ttk.Label(frame, text="Output").grid(row=1, column=0, sticky="w", pady=4)
    ttk.Entry(frame, textvariable=output_var).grid(row=1, column=1, sticky="ew", pady=4)
    ttk.Button(
        frame,
        text="Browse",
        command=lambda: output_var.set(filedialog.askdirectory() or output_var.get()),
    ).grid(row=1, column=2, padx=(8, 0), pady=4)

    ttk.Label(frame, text="FPS").grid(row=2, column=0, sticky="w", pady=4)
    ttk.Entry(frame, textvariable=fps_var, width=10).grid(row=2, column=1, sticky="w", pady=4)

    ttk.Checkbutton(frame, text="Scan subfolders", variable=recursive_var).grid(
        row=3, column=1, sticky="w", pady=2
    )
    ttk.Checkbutton(frame, text="Overwrite existing videos", variable=overwrite_var).grid(
        row=4, column=1, sticky="w", pady=2
    )
    ttk.Checkbutton(frame, text="Use DICOM window settings", variable=window_var).grid(
        row=5, column=1, sticky="w", pady=2
    )
    ttk.Checkbutton(frame, text="Show patient info overlay", variable=overlay_var).grid(
        row=6, column=1, sticky="w", pady=2
    )

    # --- Buttons row ---
    button_frame = ttk.Frame(frame)
    button_frame.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(10, 0))

    export_button = ttk.Button(button_frame, text="Export Videos")
    export_button.pack(side="left")

    cancel_button = ttk.Button(button_frame, text="Cancel", state="disabled")
    cancel_button.pack(side="left", padx=(8, 0))

    # --- Progress bar ---
    progress_bar = ttk.Progressbar(frame, orient="horizontal", mode="determinate")
    progress_bar.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(8, 0))

    ttk.Label(frame, textvariable=status_var).grid(
        row=9, column=0, columnspan=3, sticky="w", pady=(4, 0)
    )

    log_box = tk.Text(frame, height=14, state="disabled", wrap="word")
    log_box.grid(row=11, column=0, columnspan=3, sticky="nsew", pady=(8, 0))

    scrollbar = ttk.Scrollbar(frame, command=log_box.yview)
    scrollbar.grid(row=11, column=3, sticky="ns", pady=(8, 0))
    log_box.configure(yscrollcommand=scrollbar.set)

    gui_logger = logging.getLogger("dicom_video_exporter")
    gui_logger.handlers.clear()
    gui_logger.setLevel(logging.INFO)
    handler = TkLogHandler(log_box)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    gui_logger.addHandler(handler)

    def set_running(is_running: bool) -> None:
        export_button.configure(state="disabled" if is_running else "normal")
        cancel_button.configure(state="normal" if is_running else "disabled")
        if not is_running:
            cancel_event.clear()

    def on_progress(current: int, total: int, label: str) -> None:
        """Called from the worker thread; schedules UI update on main thread."""
        def _update() -> None:
            progress_bar["maximum"] = total
            progress_bar["value"] = current
            if current < total and label:
                status_var.set(f"Exporting ({current + 1}/{total}): {label}")
        root.after(0, _update)

    def on_cancel() -> None:
        cancel_event.set()
        status_var.set("Cancelling after current series...")
        cancel_button.configure(state="disabled")

    def start_export() -> None:
        try:
            fps = float(fps_var.get())
            if fps <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid FPS", "FPS must be a positive number.")
            return

        input_path = Path(input_var.get()).expanduser()
        output_path = Path(output_var.get()).expanduser()
        if not input_path.exists():
            messagebox.showerror("Missing input", "Choose an existing DICOM folder or file.")
            return

        progress_bar["value"] = 0
        set_running(True)
        status_var.set("Scanning DICOM files...")

        def worker() -> None:
            try:
                exported = export_all(
                    input_dir=input_path,
                    output_dir=output_path,
                    fps=fps,
                    recursive=recursive_var.get(),
                    overwrite=overwrite_var.get(),
                    use_dicom_window=window_var.get(),
                    overlay=overlay_var.get(),
                    cancel_event=cancel_event,
                    progress_callback=on_progress,
                )
                if cancel_event.is_set():
                    status = f"Cancelled. Exported {len(exported)} video(s) before stopping."
                else:
                    status = f"Done. Exported {len(exported)} video(s)."
            except Exception as exc:
                LOGGER.exception("Export failed")
                status = f"Export failed: {exc}"
            root.after(0, lambda: status_var.set(status))
            root.after(0, lambda: set_running(False))

        threading.Thread(target=worker, daemon=True).start()

    export_button.configure(command=start_export)
    cancel_button.configure(command=on_cancel)

    root.mainloop()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
