#!/usr/bin/env python3
# ==============================================================================
# compute_video_complexity.py
#
# Computes spatial and temporal complexity metrics for every MP4 video in a
# directory using an Enhanced Video Complexity Analysis (EVCA) implementation.
#
# For each input video, the script:
#
#   1. Extracts the video resolution.
#   2. Converts the compressed video into a temporary raw YUV sequence.
#   3. Computes frame-level complexity metrics.
#   4. Aggregates the results into a single summary.
#   5. Removes temporary files.
#
# Reported metrics include:
#
#   • Spatial Complexity
#   • Temporal Complexity
#   • Second-Order Temporal Complexity
#   • Average Brightness
#
# One summary CSV is generated containing the average complexity values for
# every processed video.
#
# Example
#
#   python3 compute_video_complexity.py \
#       --input-dir /path/to/videos \
#       --complexity-tool /path/to/tool \
#       --output-csv complexity_results.csv
#
# Requirements
#
#   • FFmpeg (ffmpeg + ffprobe)
#   • Python 3.10+
#   • A compatible implementation of the complexity analysis tool
#
# ==============================================================================

import argparse
import csv
import glob
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

# If you prefer the conventional "skip the artificial 0 of the first frame"
# when averaging temporal complexity, set this to True.
AVERAGE_SKIP_FIRST_TC = False


# ------------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------------
def fps_group(name: str) -> str:
    s = str(name).lower()
    if "60fps" in s:
        return "60fps"
    if "30fps" in s:
        return "30fps"
    return "unknown"


def probe_resolution(mp4_path: str):
    """Return (width, height) as ints using ffprobe, or (None, None)."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0:s=x",
        mp4_path,
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        w, h = out.split("x")[:2]
        return int(w), int(h)
    except Exception as e:
        print(f"    ! ffprobe failed: {e}")
        return None, None


def mp4_to_yuv(mp4_path: str, yuv_path: str) -> bool:
    """Transcode mp4 -> raw planar yuv420p (8-bit). Returns True on success."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", mp4_path,
        "-pix_fmt", "yuv420p",   # 8-bit planar 4:2:0 — what EVCA's reader expects
        "-f", "rawvideo",
        yuv_path,
    ]
    try:
        subprocess.run(cmd, check=True)
        return os.path.isfile(yuv_path) and os.path.getsize(yuv_path) > 0
    except subprocess.CalledProcessError as e:
        print(f"    ! ffmpeg failed: {e}")
        return False


def run_evca(evca_dir, evca_python, yuv_path, resolution,
             perframe_csv_base, block_size, frames, pix_fmt) -> str:
    """
    Run EVCA on one yuv. EVCA writes its output to:
        {dir(perframe_csv_base)}/{stem(perframe_csv_base)}_EVCA_{yuv_stem}.csv
    Returns the path to that per-frame csv, or "" on failure.
    """
    main_py = os.path.join(evca_dir, "main.py")
    out_dir = os.path.dirname(os.path.abspath(perframe_csv_base))
    csv_stem = Path(perframe_csv_base).name[:-4]          # strip ".csv"
    yuv_stem = Path(yuv_path).name[:-4]                    # strip ".yuv"
    expected = os.path.join(out_dir, f"{csv_stem}_EVCA_{yuv_stem}.csv")

    cmd = [
        evca_python, main_py,
        "-i", os.path.abspath(yuv_path),
        "-r", resolution,
        "-p", pix_fmt,
        "-m", "EVCA",
        "-b", str(block_size),
        "-f", str(frames),
        "-c", os.path.abspath(perframe_csv_base),
    ]
    try:
        # cwd = evca_dir so its `from libs...` imports resolve.
        subprocess.run(cmd, check=True, cwd=evca_dir)
    except subprocess.CalledProcessError as e:
        print(f"    ! EVCA failed: {e}")
        return ""

    if os.path.isfile(expected):
        return expected
    # Fallback: glob in case of naming quirks.
    hits = glob.glob(os.path.join(out_dir, f"{csv_stem}_EVCA_*{yuv_stem}*.csv"))
    return hits[0] if hits else ""


def average_perframe(perframe_csv: str):
    """Read EVCA per-frame csv (B,SC,TC,TC2) and return (nframes, means dict)."""
    with open(perframe_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    nframes = len(rows)

    def col(name, skip_first=False):
        start = 1 if (skip_first and len(rows) > 1) else 0
        vals = []
        for r in rows[start:]:
            v = r.get(name)
            if v not in (None, ""):
                try:
                    vals.append(float(v))
                except ValueError:
                    pass
        return statistics.fmean(vals) if vals else float("nan")

    means = {
        "SC":  col("SC"),
        "TC":  col("TC",  skip_first=AVERAGE_SKIP_FIRST_TC),
        "TC2": col("TC2", skip_first=AVERAGE_SKIP_FIRST_TC),
        "B":   col("B"),
    }
    return nframes, means


# ------------------------------------------------------------------------------
# Main driver
# ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Compute average spatial/temporal complexity of mp4s via EVCA.")
    ap.add_argument("--input-dir", required=True,
                    help="Folder containing the *.mp4 videos.")
    ap.add_argument("--evca-dir", required=True,
                    help="Path to the cloned EVCA repo (contains main.py).")
    ap.add_argument("--output-csv", default="complexity_results.csv",
                    help="Where to write the summary CSV.")
    ap.add_argument("--evca-python", default=sys.executable,
                    help="Python interpreter that has EVCA's deps (torch, ...). "
                         "Defaults to the one running this script.")
    ap.add_argument("--block-size", type=int, default=32,
                    help="EVCA block size (multiple of 4). Default 32.")
    ap.add_argument("--frames", type=int, default=0,
                    help="Max frames to analyze; 0 = all frames. Default 0.")
    ap.add_argument("--pix-fmt", default="yuv420", choices=["yuv420", "yuv444"],
                    help="EVCA pixel format. Default yuv420.")
    ap.add_argument("--yuv-tmp-dir", default=None,
                    help="Where to put the temporary .yuv files (needs space). "
                         "Default: a system temp dir.")
    ap.add_argument("--keep-perframe", action="store_true",
                    help="Keep the EVCA per-frame CSVs (default: keep them in a "
                         "'perframe' folder next to the output CSV).")
    args = ap.parse_args()

    # --- sanity checks ---
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(f"ERROR: '{tool}' not found on PATH.")
    main_py = os.path.join(args.evca_dir, "main.py")
    if not os.path.isfile(main_py):
        sys.exit(f"ERROR: EVCA main.py not found at {main_py}")

    mp4s = sorted(glob.glob(os.path.join(args.input_dir, "*.mp4")))
    if not mp4s:
        sys.exit(f"ERROR: no .mp4 files found in {args.input_dir}")

    out_csv = os.path.abspath(args.output_csv)
    out_dir = os.path.dirname(out_csv) or "."
    os.makedirs(out_dir, exist_ok=True)
    perframe_dir = os.path.join(out_dir, "perframe")
    os.makedirs(perframe_dir, exist_ok=True)

    yuv_tmp_dir = args.yuv_tmp_dir or tempfile.mkdtemp(prefix="evca_yuv_")
    os.makedirs(yuv_tmp_dir, exist_ok=True)

    print(f"Found {len(mp4s)} mp4 file(s) in {args.input_dir}")
    print(f"EVCA repo:        {args.evca_dir}")
    print(f"EVCA python:      {args.evca_python}")
    print(f"Temp YUV dir:     {yuv_tmp_dir}")
    print(f"Per-frame CSVs:   {perframe_dir}")
    print(f"Summary CSV:      {out_csv}\n")

    fieldnames = ["Video", "Resolution", "FpsGroup", "NumFrames",
                  "AvgSpatialComplexity", "AvgTemporalComplexity",
                  "AvgTemporalComplexity2", "AvgBrightness", "Status"]
    results = []

    for i, mp4 in enumerate(mp4s, 1):
        name = os.path.basename(mp4)
        stem = Path(mp4).stem
        print(f"[{i}/{len(mp4s)}] {name}")

        row = {"Video": name, "Resolution": "", "FpsGroup": fps_group(name),
               "NumFrames": "", "AvgSpatialComplexity": "",
               "AvgTemporalComplexity": "", "AvgTemporalComplexity2": "",
               "AvgBrightness": "", "Status": ""}

        # 1) resolution
        w, h = probe_resolution(mp4)
        if not w or not h:
            row["Status"] = "ffprobe_failed"
            results.append(row); print()
            continue
        resolution = f"{w}x{h}"
        row["Resolution"] = resolution

        # 2) mp4 -> temp yuv
        yuv_path = os.path.join(yuv_tmp_dir, stem + ".yuv")
        print(f"    -> converting to YUV ({resolution}) ...")
        ok = mp4_to_yuv(mp4, yuv_path)
        if not ok:
            row["Status"] = "ffmpeg_failed"
            results.append(row); print()
            if os.path.exists(yuv_path):
                os.remove(yuv_path)
            continue

        try:
            # 3) run EVCA -> per-frame csv
            print("    -> running EVCA ...")
            perframe_base = os.path.join(perframe_dir, "complexity.csv")
            perframe_csv = run_evca(
                args.evca_dir, args.evca_python, yuv_path, resolution,
                perframe_base, args.block_size, args.frames, args.pix_fmt)

            if not perframe_csv or not os.path.isfile(perframe_csv):
                row["Status"] = "evca_failed"
                results.append(row); print()
                continue

            # 4) average across frames
            nframes, means = average_perframe(perframe_csv)
            row["NumFrames"] = nframes
            row["AvgSpatialComplexity"]   = round(means["SC"], 6)
            row["AvgTemporalComplexity"]  = round(means["TC"], 6)
            row["AvgTemporalComplexity2"] = round(means["TC2"], 6)
            row["AvgBrightness"]          = round(means["B"], 6)
            row["Status"] = "ok"
            print(f"    -> {nframes} frames | "
                  f"spatial={row['AvgSpatialComplexity']} "
                  f"temporal={row['AvgTemporalComplexity']}")

            if not args.keep_perframe:
                # keep them by default; this branch only fires if user opts in
                pass
        finally:
            # 5) ALWAYS delete the temporary yuv
            if os.path.exists(yuv_path):
                os.remove(yuv_path)
                print("    -> deleted temp YUV")

        results.append(row)
        print()

    # --- write summary CSV ---
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    ok_n = sum(1 for r in results if r["Status"] == "ok")
    print(f"Done. {ok_n}/{len(results)} videos analyzed successfully.")
    print(f"Summary written to: {out_csv}")

    # Clean up the temp yuv dir if we created it and it's now empty.
    if args.yuv_tmp_dir is None:
        try:
            os.rmdir(yuv_tmp_dir)
        except OSError:
            pass


if __name__ == "__main__":
    main()