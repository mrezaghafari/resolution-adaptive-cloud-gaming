#!/bin/bash
# ==============================================================================
#  Resolution-Adaptive Streaming Framework for Cloud Gaming
#
#  Pipeline (per codec / profile / QP):
#     ENCODE  : (optionally downscale) -> compress at QP        => the "stream"
#     DECODE  : decode that compressed stream
#     UPSCALE : scale decoded frames back up to native res (per algorithm)
#     MEASURE : compare upscaled output vs the original master
#               (PSNR / SSIM via ffmpeg, VMAF via the standalone vmaf tool,
#                LPIPS via run_lpips.py) -- exactly the way the DCVC script does it.
#
#  Quality metrics are computed on RAW yuv420p YUV files (8-bit), because that
#  is what the standalone vmaf tool and run_lpips.py expect. For each video we
#  render the original master to one reference YUV once, and reuse it for every
#  codec/profile/qp/upscaler combination. The upscaled "distorted" YUV is
#  rendered per combination and deleted right after measuring.
#
#  Decode/SR timing is measured with a separate "-f null" pass (no disk write)
#  so the YUV write I/O does not pollute the latency number.
#
#  Run detached:
#     nohup ./run_SRExp.sh > srexp.console.log 2>&1 &
#  Kill everything: see startup log for the exact `kill -TERM -<PGID>` command.
# ==============================================================================
set -u
export LC_ALL=C

# ==============================================================================
# CONFIGURATION  -- edit paths here if anything differs on your machine
# ==============================================================================

# Folder that holds the 10 game clips (5x 30fps + 5x 60fps). Auto-discovered.
VIDEO_DIR="/path/to/videos"
VIDEO_EXTS=("mp4" "mkv" "mov" "y4m" "webm")     # extensions to look for

OUT_DIR="./results"
WORK_DIR="./work"
RESULTS_CSV="$OUT_DIR/experiment_qp_rd_results.csv"
LOG_FILE="$OUT_DIR/srexp_run.log"
FFMPEG_LOG="$OUT_DIR/ffmpeg_errors.log"
PID_FILE="$OUT_DIR/srexp.pid"
PGID_FILE="$OUT_DIR/srexp.pgid"

# Binaries -------------------------------------------------------------------
# Use the custom NVENC build (has h264_nvenc/hevc_nvenc, libx264/5, libvpx,
# libaom, libnpp). The system ffmpeg has no NVENC, which is why *_nvenc got
# dropped in preflight.
FFMPEG="ffmpeg"
FFPROBE="ffprobe"
# If that ffprobe doesn't exist in the build, fall back to a system ffprobe:
[ -x "$FFPROBE" ] || FFPROBE="ffprobe"

# VMAF + LPIPS tooling (taken from your DCVC script, already on this machine) -
VMAF_TOOL="/path/to/vmaf"
VMAF_MODEL="path=/path/to/vmaf_4k_v0.6.1.json"
VMAF_THREADS=8
LPIPS_SCRIPT="/path/to/run_lpips.py"
LPIPS_FRAMES=0          # 0 = use every frame; or set a cap (e.g. 300) to speed LPIPS up

# Python used to run LPIPS. LPIPS needs torch+lpips, which usually live in a
# specific env. Point this at the right interpreter, e.g.:
#   PYTHON_BIN="/home/annonymous/miniconda3/envs/lpips/bin/python"
#   PYTHON_BIN="/home/annonymous/annonymous/venvs/lpips/bin/python"
# or use conda:  PYTHON_BIN="conda run -n lpips python"
# Default is plain python3; the preflight will tell you if it can't import deps.
PYTHON_BIN="python3"

# NVENC settings (Ultra-Low Latency) -----------------------------------------
NVENC_PRESET="p1"
LOW_LATENCY=1
NVENC_LL_TUNE="ull"
NVENC_LL_OPTS=""
if [ "$LOW_LATENCY" -eq 1 ]; then
    NVENC_LL_OPTS="-tune ${NVENC_LL_TUNE} -zerolatency 1 -delay 0 -rc-lookahead 0 -bf 0"
fi

# CPU encoder speed knobs (Real-Time / Zero Latency) -------------------------
X26X_PRESET="ultrafast"
SVTAV1_PRESET="13"
VP9_CPUUSED="8"

PIXFMT="yuv420p"

# QP sweeps ------------------------------------------------------------------
QP_STEPS=(45 40 35 30 25 20)        # Native resolution
QP_STEPS_SR=(35 30 25 20 15)        # Downsample + upscale experiments

# Codec map: CodecName|Device
CODEC_CONFIGS=(
    "h264_nvenc|GPU"
    "hevc_nvenc|GPU"
    "libx264|CPU"
    "libx265|CPU"
    #"libaom-av1|CPU"     # this build has libaom (not libsvtav1)
    #"libvpx-vp9|CPU"
)

# ProfileName | LinearDownscaleFactor   (1 = native, 2 = half each side, 4 = quarter)
# Downsample/upscale targets are derived from each video's real native resolution.
PROFILES=(
    "Native|1"
    "2x_Downsample|2"
    "4x_Downsample|4"
)

ALL_UPSCALERS=("bilinear" "bicubic" "lanczos" "spline")

# ==============================================================================
# SETUP
# ==============================================================================
mkdir -p "$OUT_DIR" "$WORK_DIR"

echo $$ > "$PID_FILE"
SELF_PGID=$(ps -o pgid= -p $$ | tr -d ' ')
echo "$SELF_PGID" > "$PGID_FILE"

echo "Video,Codec,Device,Profile,TargetQP,Upscaler,ActualBitrate,EncodeTimeSec,DecodeSRTimeSec,PSNR,SSIM,VMAF,LPIPS" > "$RESULTS_CSV"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"; }
cleanup() { rm -f "$PID_FILE" "$PGID_FILE"; }
trap cleanup EXIT

# ==============================================================================
# HELPERS
# ==============================================================================
get_elapsed_time() {
    local start=$1 end=$2
    if [ -z "$start" ] || [ -z "$end" ]; then echo "NA"; return; fi
    echo "scale=3; $end - $start" | bc 2>/dev/null
}

make_even() { local v=$1; echo $(( v - (v % 2) )); }

# native pixel dimensions of a video -> sets globals NAT_W NAT_H ; echoes "WxH"
probe_dims() {
    local f=$1 dims
    dims=$($FFPROBE -v error -select_streams v:0 \
        -show_entries stream=width,height -of csv=s=x:p=0 "$f" 2>/dev/null | tr -d '\r')
    echo "$dims"
}

probe_fps() {
    local f=$1 r
    r=$($FFPROBE -v error -select_streams v:0 \
        -show_entries stream=avg_frame_rate -of csv=p=0 "$f" 2>/dev/null | tr -d '\r')
    [ -z "$r" ] && { echo "NA"; return; }
    echo "scale=2; $r" | bc 2>/dev/null
}

# number of frames in a raw yuv420p file given W and H
yuv_frame_count() {
    local f=$1 w=$2 h=$3 sz fsz
    sz=$(stat -c%s "$f" 2>/dev/null) || { echo 0; return; }
    fsz=$(( w * h * 3 / 2 ))
    [ "$fsz" -le 0 ] && { echo 0; return; }
    echo $(( sz / fsz ))
}

get_video_bitrate() {
    local filename=$1
    if [ ! -s "$filename" ]; then echo "NA"; return; fi
    local bitrate
    bitrate=$($FFPROBE -v error -select_streams v:0 \
        -show_entries stream=bit_rate -of csv=p=0 "$filename" 2>/dev/null | tr -d '\r')
    if [ -z "$bitrate" ] || [ "$bitrate" = "N/A" ] || [ "$bitrate" = "0" ]; then
        local file_bytes duration
        file_bytes=$(stat -c%s "$filename" 2>/dev/null)
        duration=$($FFPROBE -v error -show_entries format=duration \
            -of csv=p=0 "$filename" 2>/dev/null | tr -d '\r')
        if [ -z "$file_bytes" ] || [ -z "$duration" ] || [ "$duration" = "N/A" ]; then
            echo "NA"; return
        fi
        bitrate=$(echo "($file_bytes * 8) / $duration" | bc 2>/dev/null)
    fi
    [ -z "$bitrate" ] && { echo "NA"; return; }
    echo "scale=2; $bitrate/1000000" | bc 2>/dev/null
}

encoder_available() {
    $FFMPEG -hide_banner -encoders 2>/dev/null | grep -qw "$1"
}

codec_opts() {
    local codec=$1 qp=$2
    case "$codec" in
        h264_nvenc|hevc_nvenc) echo "-preset $NVENC_PRESET -rc constqp -qp $qp $NVENC_LL_OPTS" ;;
        libx264|libx265)       echo "-crf $qp -preset $X26X_PRESET -tune zerolatency" ;;
        libsvtav1)             echo "-crf $qp -preset $SVTAV1_PRESET -tune 0" ;;
        libaom-av1)            echo "-crf $qp -b:v 0 -cpu-used 8 -usage realtime" ;;
        libvpx-vp9)            echo "-crf $qp -b:v 0 -deadline realtime -cpu-used $VP9_CPUUSED" ;;
        *)                     echo "-crf $qp" ;;
    esac
}

# video filter that decodes + scales to (uw x uh) in yuv420p
get_scale_vf() {
    local engine=$1 uw=$2 uh=$3
    if [ "$engine" == "scale_npp" ]; then
        echo "hwupload_cuda,scale_npp=${uw}:${uh}:interp_algo=lanczos,hwdownload,format=${PIXFMT}"
    elif [ "$engine" == "libplacebo" ]; then
        echo "libplacebo=w=${uw}:h=${uh},format=${PIXFMT}"
    else
        echo "scale=${uw}:${uh}:flags=${engine},format=${PIXFMT}"
    fi
}

encode_stream() {
    local in_src=$1 out_file=$2 codec=$3 w=$4 h=$5 qp=$6
    local vf="scale=${w}:${h},format=${PIXFMT}"
    local opts; opts=$(codec_opts "$codec" "$qp")
    $FFMPEG -y -i "$in_src" -vf "$vf" -c:v "$codec" $opts -an "$out_file" >>"$FFMPEG_LOG" 2>&1
}

probe_codec() {
    local codec=$1 qp=30 opts
    opts=$(codec_opts "$codec" "$qp")
    $FFMPEG -hide_banner -f lavfi -i testsrc2=size=256x256:rate=30:duration=1 \
        -vf "format=${PIXFMT}" -c:v "$codec" $opts -frames:v 1 -an -f null - \
        >>"$FFMPEG_LOG" 2>&1
}

probe_upscaler() {
    local engine=$1 test_vf
    test_vf=$(get_scale_vf "$engine" 512 512)
    $FFMPEG -hide_banner -f lavfi -i testsrc2=size=256x256:rate=30:duration=1 \
        -vf "$test_vf" -frames:v 1 -f null - >>"$FFMPEG_LOG" 2>&1
}

# End-to-end self-test of the standalone vmaf tool on a tiny 2-frame YUV pair.
# Returns 0 only if the tool runs AND produces a parseable vmaf number.
probe_vmaf_tool() {
    local d=$(mktemp -d)
    local ref="$d/r.yuv" dist="$d/d.yuv" out="$d/o.csv" ok=1
    $FFMPEG -hide_banner -loglevel error -f lavfi -i testsrc2=size=128x128:rate=2:duration=1 \
        -vf "format=${PIXFMT}" -f rawvideo "$ref" 2>>"$FFMPEG_LOG"
    $FFMPEG -hide_banner -loglevel error -f lavfi -i testsrc2=size=128x128:rate=2:duration=1 \
        -vf "format=${PIXFMT}" -c:v rawvideo -f rawvideo "$dist" 2>>"$FFMPEG_LOG"
    "$VMAF_TOOL" --reference "$ref" --distorted "$dist" \
        --width 128 --height 128 --bitdepth 8 --pixel_format 420 \
        --model "$VMAF_MODEL" --threads 1 --output "$out" --csv --quiet \
        >>"$FFMPEG_LOG" 2>&1 || ok=0
    [ -s "$out" ] || ok=0
    rm -rf "$d"
    return $(( ! ok ))
}

# End-to-end self-test of LPIPS on a tiny 2-frame YUV pair.
# Catches the common "wrong python env / torch not importable" failure.
# On success, echoes the measured value; returns 0 only if a number was parsed.
probe_lpips() {
    local d; d=$(mktemp -d)
    local ref="$d/r.yuv" dist="$d/d.yuv" outv
    $FFMPEG -hide_banner -loglevel error -f lavfi -i testsrc2=size=128x128:rate=2:duration=1 \
        -vf "format=${PIXFMT}" -f rawvideo "$ref" 2>>"$FFMPEG_LOG"
    $FFMPEG -hide_banner -loglevel error -f lavfi -i mandelbrot=size=128x128:rate=2 -t 1 \
        -vf "format=${PIXFMT}" -f rawvideo "$dist" 2>>"$FFMPEG_LOG"
    local lp_out lp
    lp_out=$($PYTHON_BIN "$LPIPS_SCRIPT" --video1 "$ref" --video2 "$dist" \
        --width 128 --height 128 --frames 2 2>&1)
    lp=$(echo "$lp_out" | grep -oP 'Average LPIPS over \d+ frames:\s*\K[0-9.]+' | tail -n1)
    if [ -z "$lp" ]; then
        # surface the python error so the user can see env problems
        echo "$lp_out" | tail -n 15 >> "$FFMPEG_LOG"
        rm -rf "$d"; return 1
    fi
    rm -rf "$d"; echo "$lp"; return 0
}

# ------------------------------------------------------------------------------
# QUALITY MEASUREMENT  -- everything on raw YUV, mirroring the DCVC script.
#   args: dist_yuv  ref_yuv  W  H  N
#   sets globals: psnr_score ssim_score vmaf_score lpips_score
# ------------------------------------------------------------------------------
compute_quality() {
    local dist=$1 ref=$2 w=$3 h=$4 n=$5
    psnr_score="NA"; ssim_score="NA"; vmaf_score="NA"; lpips_score="NA"

    # ---- PSNR (ffmpeg, first input = distorted, second = reference) ----
    local psnr_out
    psnr_out=$($FFMPEG -hide_banner -nostats \
        -s "${w}x${h}" -pix_fmt "$PIXFMT" -i "$dist" \
        -s "${w}x${h}" -pix_fmt "$PIXFMT" -i "$ref" \
        -lavfi "psnr" -f null - 2>&1)
    local p; p=$(echo "$psnr_out" | grep -oP 'average:\K[0-9.]+' | tail -n1)
    [ -n "$p" ] && psnr_score="$p"

    # ---- SSIM ----
    local ssim_out
    ssim_out=$($FFMPEG -hide_banner -nostats \
        -s "${w}x${h}" -pix_fmt "$PIXFMT" -i "$dist" \
        -s "${w}x${h}" -pix_fmt "$PIXFMT" -i "$ref" \
        -lavfi "ssim" -f null - 2>&1)
    local s; s=$(echo "$ssim_out" | grep -oP 'All:\s*\K[0-9.]+' | head -n1)
    [ -n "$s" ] && ssim_score="$s"

    # ---- VMAF ----
    # Computed on the SAME two YUVs that PSNR/SSIM use, so if those are fine,
    # VMAF can only fail for environmental reasons (tool path / model path).
    if [ "$VMAF_MODE" = "tool" ]; then
        # standalone vmaf tool (DCVC-script style)
        local tmp; tmp=$(mktemp)
        "$VMAF_TOOL" --reference "$ref" --distorted "$dist" \
            --width "$w" --height "$h" --bitdepth 8 --pixel_format 420 \
            --model "$VMAF_MODEL" --threads "$VMAF_THREADS" \
            --output "$tmp" --csv --quiet 2>>"$FFMPEG_LOG" || true
        if [ -s "$tmp" ]; then
            local header vmaf_col v
            header=$(head -n1 "$tmp")
            vmaf_col=$(echo "$header" | awk -F, '{for(i=1;i<=NF;i++) if(tolower($i) ~ /vmaf/){print i; exit}}')
            [ -z "$vmaf_col" ] && vmaf_col=13
            v=$(tail -n +2 "$tmp" | awk -F, -v c="$vmaf_col" \
                '{val=$c; gsub(/"/,"",val); if(val+0==val+0){sum+=val;m++}} END{if(m>0) printf "%.6f", sum/m; else print "NA"}')
            [ -n "$v" ] && vmaf_score="$v"
        fi
        rm -f "$tmp"

    elif [ "$VMAF_MODE" = "ffmpeg" ]; then
        # fallback: ffmpeg libvmaf filter (input 0 = distorted, input 1 = reference)
        local vout v
        vout=$($FFMPEG -hide_banner -nostats \
            -s "${w}x${h}" -pix_fmt "$PIXFMT" -i "$dist" \
            -s "${w}x${h}" -pix_fmt "$PIXFMT" -i "$ref" \
            -lavfi "libvmaf=model=${VMAF_MODEL}:n_threads=${VMAF_THREADS}" \
            -f null - 2>&1)
        v=$(echo "$vout" | grep -oP 'VMAF score:\s*\K[0-9.]+' | tail -n1)
        [ -n "$v" ] && vmaf_score="$v"
    fi

    # ---- LPIPS (your python script on the two YUVs; video1=ref, video2=dist) ----
    if [ "$LPIPS_OK" -eq 1 ]; then
        local frames=$n
        if [ "$LPIPS_FRAMES" -gt 0 ] && [ "$LPIPS_FRAMES" -lt "$n" ]; then frames=$LPIPS_FRAMES; fi
        local lp_out lp
        lp_out=$($PYTHON_BIN "$LPIPS_SCRIPT" --video1 "$ref" --video2 "$dist" \
            --width "$w" --height "$h" --frames "$frames" 2>&1) || true
        lp=$(echo "$lp_out" | grep -oP 'Average LPIPS over \d+ frames:\s*\K[0-9.]+' | tail -n1)
        [ -n "$lp" ] && lpips_score="$lp"
    fi
}

# ==============================================================================
# STARTUP / SANITY
# ==============================================================================
log "=== SR Streaming Experiment starting ==="
log "Main Script PID = $$ | Process Group PGID = $SELF_PGID"
log "----------------------------------------------------------------"
log "HOW TO INTERRUPT THIS BACKGROUND NOHUP RUN:"
log "   Graceful : kill -TERM -${SELF_PGID}"
log "   Immediate: kill -KILL -${SELF_PGID}"
log "----------------------------------------------------------------"
log "NVENC preset=$NVENC_PRESET LOW_LATENCY=$LOW_LATENCY | x26x=$X26X_PRESET | pixfmt=$PIXFMT"

for bin in "$FFMPEG" "$FFPROBE"; do
    if ! command -v "$bin" >/dev/null 2>&1 && [ ! -x "$bin" ]; then
        log "FATAL: required binary not found: $bin"; exit 1
    fi
done

# VMAF mode resolution --------------------------------------------------------
# Prefer the standalone tool (DCVC-script style); fall back to ffmpeg libvmaf;
# otherwise VMAF -> NA. The model file must exist either way.
VMAF_MODE="off"
MODEL_FILE="${VMAF_MODEL#path=}"
if [ ! -f "$MODEL_FILE" ]; then
    log "WARNING: VMAF model not found at $MODEL_FILE."
fi
log "------ PREFLIGHT: VMAF ------"
if [ -x "$VMAF_TOOL" ] && [ -f "$MODEL_FILE" ] && probe_vmaf_tool; then
    VMAF_MODE="tool"
    log "  [ OK ] VMAF via standalone tool: $VMAF_TOOL"
elif [ -x "$VMAF_TOOL" ] && [ -f "$MODEL_FILE" ]; then
    log "  [WARN] vmaf tool present but self-test FAILED (see $FFMPEG_LOG). Trying ffmpeg libvmaf..."
fi
if [ "$VMAF_MODE" = "off" ]; then
    if $FFMPEG -hide_banner -filters 2>/dev/null | grep -qw libvmaf && [ -f "$MODEL_FILE" ]; then
        VMAF_MODE="ffmpeg"
        log "  [ OK ] VMAF via ffmpeg libvmaf filter (fallback)."
    else
        log "  [DROP] No working VMAF backend (tool + ffmpeg libvmaf both unavailable). VMAF -> NA."
    fi
fi

# LPIPS availability ----------------------------------------------------------
# File existence isn't enough — LPIPS needs torch+lpips in PYTHON_BIN's env.
# Run a real 2-frame self-test so a wrong environment shows up NOW, not as a
# column full of NA after hours of encoding.
LPIPS_OK=0
log "------ PREFLIGHT: LPIPS ------"
if [ ! -f "$LPIPS_SCRIPT" ]; then
    log "  [DROP] LPIPS script not found at $LPIPS_SCRIPT. LPIPS -> NA."
elif ! $PYTHON_BIN -c "pass" >/dev/null 2>&1; then
    log "  [DROP] PYTHON_BIN ('$PYTHON_BIN') is not runnable. LPIPS -> NA."
else
    lpips_test=$(probe_lpips)
    if [ -n "$lpips_test" ]; then
        LPIPS_OK=1
        log "  [ OK ] LPIPS works (self-test value=$lpips_test) via: $PYTHON_BIN"
    else
        log "  [DROP] LPIPS self-test FAILED (likely wrong python env / torch not importable)."
        log "         -> set PYTHON_BIN to your LPIPS env; see tail of $FFMPEG_LOG for the error."
    fi
fi

# ------------------------------------------------------------------------------
# DISCOVER VIDEOS
# ------------------------------------------------------------------------------
VIDEOS=()
if [ -d "$VIDEO_DIR" ]; then
    for ext in "${VIDEO_EXTS[@]}"; do
        while IFS= read -r -d '' f; do VIDEOS+=("$f"); done \
            < <(find "$VIDEO_DIR" -maxdepth 1 -type f -iname "*.${ext}" -print0 2>/dev/null | sort -z)
    done
fi
if [ "${#VIDEOS[@]}" -eq 0 ]; then
    log "FATAL: no videos found in $VIDEO_DIR"; exit 1
fi
log "Found ${#VIDEOS[@]} video(s) in $VIDEO_DIR"

# ------------------------------------------------------------------------------
# CODEC PREFLIGHT
# ------------------------------------------------------------------------------
log "------ PREFLIGHT: testing each codec with a 1-frame encode ------"
WORKING_CONFIGS=()
for config in "${CODEC_CONFIGS[@]}"; do
    IFS='|' read -r codec dev_type <<< "$config"
    if ! encoder_available "$codec"; then
        log "  [DROP] $codec ($dev_type): not present in this ffmpeg build."; continue
    fi
    if probe_codec "$codec"; then
        log "  [ OK ] $codec ($dev_type): works."; WORKING_CONFIGS+=("$config")
    else
        log "  [DROP] $codec ($dev_type): encoder present but cannot run on this machine."
    fi
done
[ "${#WORKING_CONFIGS[@]}" -eq 0 ] && { log "FATAL: no working codecs after preflight."; exit 1; }

# ------------------------------------------------------------------------------
# UPSCALER PREFLIGHT
# ------------------------------------------------------------------------------
log "------ PREFLIGHT: testing upscalers with a 1-frame pipeline ------"
UPSCALERS=()
for up in "${ALL_UPSCALERS[@]}"; do
    if probe_upscaler "$up"; then
        log "  [ OK ] Upscaler: $up supported."; UPSCALERS+=("$up")
    else
        log "  [DROP] Upscaler: $up failed validation."
    fi
done
[ "${#UPSCALERS[@]}" -eq 0 ] && { log "FATAL: no functioning scaling engine."; exit 1; }

log "Active Codecs:   ${WORKING_CONFIGS[*]}"
log "Active Scalers:  ${UPSCALERS[*]}"
log "VMAF backend: $VMAF_MODE | LPIPS: $([ $LPIPS_OK -eq 1 ] && echo yes || echo NO)"
log "----------------------------------------------------------------"

# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
for INPUT_SRC in "${VIDEOS[@]}"; do
    [ ! -f "$INPUT_SRC" ] && { log "SKIP: not found: $INPUT_SRC"; continue; }

    VIDEO_NAME=$(basename "$INPUT_SRC")
    VIDEO_TAG="${VIDEO_NAME%.*}"

    DIMS=$(probe_dims "$INPUT_SRC")
    NAT_W="${DIMS%x*}"; NAT_H="${DIMS#*x}"
    if [ -z "$NAT_W" ] || [ -z "$NAT_H" ] || [ "$NAT_W" = "$DIMS" ]; then
        log "SKIP: could not probe resolution for $VIDEO_NAME"; continue
    fi
    NAT_W=$(make_even "$NAT_W"); NAT_H=$(make_even "$NAT_H")
    FPS=$(probe_fps "$INPUT_SRC")

    log "########## $VIDEO_NAME  (native ${NAT_W}x${NAT_H} @ ${FPS}fps) ##########"

    # ---- render the reference master to ONE raw YUV (reused for all combos) ----
    REF_YUV="$WORK_DIR/ref_${VIDEO_TAG}.yuv"
    $FFMPEG -y -i "$INPUT_SRC" -vf "scale=${NAT_W}:${NAT_H},format=${PIXFMT}" \
        -f rawvideo "$REF_YUV" >>"$FFMPEG_LOG" 2>&1
    if [ ! -s "$REF_YUV" ]; then
        log "  ERROR: failed to build reference YUV for $VIDEO_NAME; skipping video."
        rm -f "$REF_YUV"; continue
    fi
    NFRAMES=$(yuv_frame_count "$REF_YUV" "$NAT_W" "$NAT_H")
    log "  reference YUV ready: $NFRAMES frames"

    for config in "${WORKING_CONFIGS[@]}"; do
        IFS='|' read -r codec dev_type <<< "$config"

        for profile in "${PROFILES[@]}"; do
            IFS='|' read -r prof_name factor <<< "$profile"

            # downsample target derived from native resolution
            dw=$(make_even $(( NAT_W / factor )))
            dh=$(make_even $(( NAT_H / factor )))
            uw=$NAT_W; uh=$NAT_H

            if [ "$prof_name" == "Native" ]; then
                CURRENT_QP_STEPS=("${QP_STEPS[@]}")
            else
                CURRENT_QP_STEPS=("${QP_STEPS_SR[@]}")
            fi

            for qp in "${CURRENT_QP_STEPS[@]}"; do

                # ------------------------------------------------------------
                # CASE 1: NATIVE BASELINE
                # ------------------------------------------------------------
                if [ "$prof_name" == "Native" ]; then
                    log "Native: $codec ($dev_type) @ QP $qp [$VIDEO_NAME]"
                    COMPRESSED="$WORK_DIR/enc_${VIDEO_TAG}_${codec}_native_qp${qp}.mp4"

                    t0=$EPOCHREALTIME
                    encode_stream "$INPUT_SRC" "$COMPRESSED" "$codec" "$dw" "$dh" "$qp"
                    rc=$?; t1=$EPOCHREALTIME
                    enc_time=$(get_elapsed_time "$t0" "$t1")

                    if [ $rc -ne 0 ] || [ ! -s "$COMPRESSED" ]; then
                        log "  ENCODE FAILED ($codec native qp$qp). See $FFMPEG_LOG."
                        echo "$VIDEO_NAME,$codec,$dev_type,$prof_name,$qp,none,NA,$enc_time,NA,NA,NA,NA,NA" >> "$RESULTS_CSV"
                        rm -f "$COMPRESSED"; continue
                    fi

                    bitrate=$(get_video_bitrate "$COMPRESSED")

                    # decode timing (no disk write)
                    t0=$EPOCHREALTIME
                    $FFMPEG -y -i "$COMPRESSED" -f null - >>"$FFMPEG_LOG" 2>&1
                    t1=$EPOCHREALTIME
                    dec_time=$(get_elapsed_time "$t0" "$t1")

                    # distorted YUV for metrics (native res, no resampling)
                    DIST_YUV="$WORK_DIR/dist_${VIDEO_TAG}_${codec}_native_qp${qp}.yuv"
                    $FFMPEG -y -i "$COMPRESSED" -vf "format=${PIXFMT}" \
                        -f rawvideo "$DIST_YUV" >>"$FFMPEG_LOG" 2>&1

                    if [ -s "$DIST_YUV" ]; then
                        compute_quality "$DIST_YUV" "$REF_YUV" "$NAT_W" "$NAT_H" "$NFRAMES"
                    else
                        psnr_score="NA"; ssim_score="NA"; vmaf_score="NA"; lpips_score="NA"
                        log "  WARN: distorted YUV empty ($codec native qp$qp)."
                    fi

                    echo "$VIDEO_NAME,$codec,$dev_type,$prof_name,$qp,none,$bitrate,$enc_time,$dec_time,$psnr_score,$ssim_score,$vmaf_score,$lpips_score" >> "$RESULTS_CSV"
                    rm -f "$COMPRESSED" "$DIST_YUV"

                # ------------------------------------------------------------
                # CASE 2: DOWNSAMPLE ENCODE -> DECODE+UPSCALE -> MEASURE
                # ------------------------------------------------------------
                else
                    log "Downsample: $codec ($dev_type) | ${dw}x${dh} | QP $qp [$VIDEO_NAME]"
                    LOWRES="$WORK_DIR/low_${VIDEO_TAG}_${codec}_${prof_name}_qp${qp}.mp4"

                    t0=$EPOCHREALTIME
                    encode_stream "$INPUT_SRC" "$LOWRES" "$codec" "$dw" "$dh" "$qp"
                    rc=$?; t1=$EPOCHREALTIME
                    enc_time=$(get_elapsed_time "$t0" "$t1")

                    if [ $rc -ne 0 ] || [ ! -s "$LOWRES" ]; then
                        log "  LOWRES ENCODE FAILED ($codec $prof_name qp$qp). See $FFMPEG_LOG."
                        for up in "${UPSCALERS[@]}"; do
                            echo "$VIDEO_NAME,$codec,$dev_type,$prof_name,$qp,$up,NA,$enc_time,NA,NA,NA,NA,NA" >> "$RESULTS_CSV"
                        done
                        rm -f "$LOWRES"; continue
                    fi

                    bitrate=$(get_video_bitrate "$LOWRES")

                    for up in "${UPSCALERS[@]}"; do
                        log "  -> decode + upscale (${up}) to ${uw}x${uh}"
                        SCALE_VF=$(get_scale_vf "$up" "$uw" "$uh")

                        # decode+upscale timing (no disk write)
                        t0=$EPOCHREALTIME
                        $FFMPEG -y -i "$LOWRES" -vf "$SCALE_VF" -f null - >>"$FFMPEG_LOG" 2>&1
                        rc=$?; t1=$EPOCHREALTIME
                        dec_sr_time=$(get_elapsed_time "$t0" "$t1")

                        if [ $rc -ne 0 ]; then
                            log "    DECODE+UPSCALE FAILED ($codec $prof_name qp$qp $up)."
                            echo "$VIDEO_NAME,$codec,$dev_type,$prof_name,$qp,$up,$bitrate,$enc_time,$dec_sr_time,NA,NA,NA,NA" >> "$RESULTS_CSV"
                            continue
                        fi

                        # upscaled distorted YUV for metrics
                        DIST_YUV="$WORK_DIR/dist_${VIDEO_TAG}_${codec}_${prof_name}_qp${qp}_${up}.yuv"
                        $FFMPEG -y -i "$LOWRES" -vf "$SCALE_VF" \
                            -f rawvideo "$DIST_YUV" >>"$FFMPEG_LOG" 2>&1

                        if [ -s "$DIST_YUV" ]; then
                            compute_quality "$DIST_YUV" "$REF_YUV" "$NAT_W" "$NAT_H" "$NFRAMES"
                        else
                            psnr_score="NA"; ssim_score="NA"; vmaf_score="NA"; lpips_score="NA"
                            log "    WARN: distorted YUV empty ($codec $prof_name qp$qp $up)."
                        fi

                        echo "$VIDEO_NAME,$codec,$dev_type,$prof_name,$qp,$up,$bitrate,$enc_time,$dec_sr_time,$psnr_score,$ssim_score,$vmaf_score,$lpips_score" >> "$RESULTS_CSV"
                        rm -f "$DIST_YUV"
                    done

                    rm -f "$LOWRES"
                fi
            done
        done
    done

    rm -f "$REF_YUV"
done

log "=============================================================================="
log "Experiment complete! Data matrix compiled in: $RESULTS_CSV"
log "=============================================================================="
