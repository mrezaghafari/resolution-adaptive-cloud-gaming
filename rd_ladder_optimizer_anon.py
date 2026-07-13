# =============================================================================
# rd_ladder_optimizer.py
#
# Constructs and evaluates objective-driven rate-distortion (RD) ladders for
# video streaming experiments.
#
# The script compares a conventional native-resolution ladder against an
# objective-driven resolution-adaptive ladder, where each operating point is
# selected to maximize a chosen quality objective under the same bitrate
# constraint.
#
# Main features
#
# • Builds native and objective-driven RD ladders
# • Computes Bjøntegaard (BD) metrics between ladders
# • Identifies bitrate regions where the optimal representation changes
# • Generates publication-ready RD plots
# • Exports the selected operating points and summary tables
# • Reports average encoding and decoding complexity
#
# Outputs
#
# • RD plots
# • RD operating-point tables
# • BD-Rate and BD-Quality summaries
# • Bitrate transition analysis
#
# The implementation is designed for reproducible evaluation of adaptive video
# streaming strategies across multiple codecs, quality metrics, and content
# types.
# =============================================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bjontegaard as bj   # BD engine (same settings as the validated reference)

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
#  CONFIG
# ----------------------------------------------------------------------------
REAL_FILE = "experiment_qp_rd_evca_results.csv"
OBJECTIVE = "PSNR"          # <-- the objective
OUTDIR    = "outputs"
os.makedirs(OUTDIR, exist_ok=True)

METRICS   = ["PSNR", "SSIM", "VMAF", "LPIPS"]
DIRECTION = {"VMAF": +1, "PSNR": +1, "SSIM": +1, "LPIPS": -1}   # +1 higher=better
DIR_LABEL = {"PSNR": "up higher=better", "SSIM": "up higher=better",
             "VMAF": "up higher=better", "LPIPS": "down lower=better"}

KEY = ["Video", "Codec", "Profile", "TargetQP", "Upscaler"]

# BD engine settings
BD_METHOD      = "pchip"
BD_MIN_OVERLAP = 0
BD_MIN_POINTS  = 2          # pchip's real minimum (was an over-strict 4)

# names of the two enc/dec time columns appended after the LPIPS BD columns
COL_ENC = "Avg EncTime vs Native (%, +added/-reduced)"
COL_DEC = "Avg DecTime vs Native (%, +added/-reduced)"

# colours / styles
C_NAT  = "#000000"
C_HAND = "#1565C0"
C_HAND_EDGE = "#0D3B66"


# ----------------------------------------------------------------------------
#  LOAD / HELPERS
# ----------------------------------------------------------------------------
def _find_time_cols(df):
    cols = df.columns.tolist(); low = [c.lower() for c in cols]
    enc = next((cols[i] for i, l in enumerate(low)
                if ("enc" in l or "encod" in l) and "time" in l), None)
    dec = next((cols[i] for i, l in enumerate(low)
                if ("dec" in l or "decod" in l) and "time" in l), None)
    print(f"\n  [Time columns]  encode={enc!r}  decode={dec!r}")
    return enc, dec


def load_csv(path):
    df = pd.read_csv(path)
    miss = set(KEY + ["AvgSpatialComplexity", "AvgBrightness", "ActualBitrate"] + METRICS) - set(df.columns)
    if miss:
        raise ValueError(f"{path} missing columns: {miss}")
    df = df.copy()
    df["factor"] = df["Profile"].map({"Native": 1, "2x_Downsample": 2, "4x_Downsample": 4})
    for c in ["ActualBitrate", "TargetQP"] + METRICS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["ActualBitrate", OBJECTIVE]).reset_index(drop=True)

    def parse_fps(v):
        s = str(v).lower()
        return "60fps" if "60fps" in s else "30fps" if "30fps" in s else "unknown"
    df["FpsGroup"] = df["Video"].map(parse_fps)
    return df


def short_name(v):
    return str(v).split("_")[0]

def factor_label(f):
    return {1: "1x", 2: "2x", 4: "4x"}.get(int(f), f"{f}x")

def is_native_point(profile, factor):
    return (int(factor) == 1) and (str(profile) == "Native")

def best_row(frame, col, metric):
    idx = frame[col].idxmax() if DIRECTION[metric] > 0 else frame[col].idxmin()
    return frame.loc[idx]

def is_better(new, old, metric):
    return (new > old) if DIRECTION[metric] > 0 else (new < old)

def cfg_label(profile, factor, upscaler, qp):
    """Compact label for a chosen config, e.g. '4x·realesrgan·q40' or 'native·q36'."""
    if is_native_point(profile, factor):
        return f"native·q{int(qp)}"
    return f"{factor_label(factor)}·{str(upscaler)}·q{int(qp)}"

def _time(src, col):
    if col and pd.notna(src.get(col)):
        return float(src[col])
    return np.nan


# ----------------------------------------------------------------------------
#  BUILD THE TWO CURVES  (wide format: one row per game/codec/curve/rung, all
#  metrics as columns, plus the chosen config + times)
# ----------------------------------------------------------------------------
def _mk_row(v, k, fps, curve, rung, budget, src, enc_col, dec_col):
    d = dict(
        Video=v, Codec=k, FpsGroup=fps, curve=curve, rung=int(rung),
        budget_bitrate=float(budget), bitrate=float(src["ActualBitrate"]),
        Source=("Native" if is_native_point(src["Profile"], src["factor"]) else "Upscaled"),
        Profile=src["Profile"], factor=int(src["factor"]),
        Upscaler=src["Upscaler"], TargetQP=int(src["TargetQP"]),
        EncTime=_time(src, enc_col), DecTime=_time(src, dec_col))
    for m in METRICS:
        d[m] = float(src[m])
    return d


def build_points(real, enc_col, dec_col):
    """Native ladder + a SINGLE Adaptive ladder chosen by the OBJECTIVE.

    At each native-bitrate budget B (rung), among every config with measured
    bitrate <= B, pick the one with the best OBJECTIVE. Because the feasible set
    only grows with B, this per-budget best is automatically monotonic in the
    objective -- it is the objective's operating hull. All metrics are then
    recorded from that one chosen config.
    """
    rows = []
    for (v, k), g in real.groupby(["Video", "Codec"]):
        g = g.reset_index(drop=True)
        nat = g[g.Profile == "Native"].sort_values("ActualBitrate").reset_index(drop=True)
        if nat.empty:
            continue
        fps = g["FpsGroup"].iloc[0]

        for rung, (_, nrow) in enumerate(nat.iterrows(), start=1):
            B = nrow["ActualBitrate"]
            feas = g[g["ActualBitrate"] <= B + 1e-9]
            ch = best_row(feas, OBJECTIVE, OBJECTIVE)     # maximise objective within budget

            rows.append(_mk_row(v, k, fps, "Native",      rung, B, nrow, enc_col, dec_col))
            rows.append(_mk_row(v, k, fps, "Adaptive", rung, B, ch,   enc_col, dec_col))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
#  BD-RATE / BD-QUALITY  (bjontegaard / pchip)
# ----------------------------------------------------------------------------
def _clean_rd(rate, quality):
    """Valid, strictly monotonic (rate, quality) with quality oriented HIGHER=better.
    pchip needs strictly increasing inputs, so drop non-finite / rate<=0, collapse
    duplicate bitrates (keep best quality), and drop dominated points (this is the
    monotonic RD hull used for BD; for a non-objective metric it prunes the points
    where the ladder is worst)."""
    rate = np.asarray(rate, float); quality = np.asarray(quality, float)
    ok = np.isfinite(rate) & np.isfinite(quality) & (rate > 0)
    rate, quality = rate[ok], quality[ok]
    if rate.size == 0:
        return rate, quality
    order = np.argsort(rate); rate, quality = rate[order], quality[order]
    rk, qk = [], []
    for r, q in zip(rate, quality):
        if rk and r <= rk[-1] + 1e-9:
            if q > qk[-1]:
                qk[-1] = q
            continue
        if qk and q <= qk[-1] + 1e-12:
            continue
        rk.append(r); qk.append(q)
    return np.asarray(rk, float), np.asarray(qk, float)


def _bd(rate_a, met_a, rate_b, met_b, direction):
    """BD of curve B (test=Adaptive) vs A (anchor=Native).
    Returns (bd_rate, bd_quality, note):
      * bd_rate<0 => B saves bitrate at equal quality; bd_quality in natural units;
      * note is '' on a clean success, or a short human-readable reason/warning
        (empty cells are never silent).
    The point counts of the two hulls may differ (a non-objective metric prunes
    to fewer points); require_matching_points=False lets pchip handle that."""
    sgn = 1.0 if direction > 0 else -1.0
    ra, qa = _clean_rd(rate_a, sgn * np.asarray(met_a, float))
    rb, qb = _clean_rd(rate_b, sgn * np.asarray(met_b, float))

    if len(ra) < BD_MIN_POINTS or len(rb) < BD_MIN_POINTS:
        return np.nan, np.nan, f"too few monotonic points (anchor={len(ra)}, test={len(rb)})"
    try:
        bdr = bj.bd_rate(ra, qa, rb, qb, method=BD_METHOD,
                         min_overlap=BD_MIN_OVERLAP, require_matching_points=False)
        bdq = bj.bd_psnr(ra, qa, rb, qb, method=BD_METHOD,
                         min_overlap=BD_MIN_OVERLAP, require_matching_points=False)
    except Exception as e:
        return np.nan, np.nan, f"bjontegaard error: {e}"

    note = ""
    if len(ra) < 4 or len(rb) < 4:
        note = (f"short hull (anchor={len(ra)}, test={len(rb)} monotonic pts) "
                f"-> metric non-monotonic vs objective={OBJECTIVE}")
    return bdr, sgn * bdq, note


def _hand_config_seq(hd):
    """Distinct configs the Adaptive ladder used, in bitrate order, as a string.
    This is exactly the set of choices the BD numbers are computed from."""
    seq, prev = [], None
    for _, r in hd.sort_values("bitrate").iterrows():
        lab = cfg_label(r.Profile, r.factor, r.Upscaler, r.TargetQP)
        if lab != prev:
            seq.append(f"{r.bitrate:.2f}Mbps:{lab}")
            prev = lab
    return " -> ".join(seq)


def _avg_time_pct(nat, hd):
    """Rate-by-rate (per rung) PERCENTAGE change of Adaptive vs Native time,
    averaged over rungs:  mean_r [ (hand_r - nat_r) / nat_r * 100 ].
    Positive => Adaptive ADDS time vs native; negative => REDUCES it.
    Rungs where the native time is missing or zero are skipped."""
    mg = pd.merge(nat[["rung", "EncTime", "DecTime"]],
                  hd[["rung", "EncTime", "DecTime"]],
                  on="rung", suffixes=("_nat", "_hand"))
    if mg.empty:
        return np.nan, np.nan

    def pct(col):
        base = mg[f"{col}_nat"].to_numpy(dtype=float)
        test = mg[f"{col}_hand"].to_numpy(dtype=float)
        good = np.isfinite(base) & np.isfinite(test) & (base != 0.0)
        if not good.any():
            return np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            p = (test[good] - base[good]) / base[good] * 100.0
        return float(np.mean(p))

    return pct("EncTime"), pct("DecTime")


def bd_table(points, fps_group):
    """BD-Rate / BD-Quality of Adaptive vs Native for every metric, read from
    the SAME points that are plotted, plus the mean % enc/dec time vs native.
    Any curve that could not be computed cleanly is reported in [BD notes]."""
    sub = points if fps_group == "All_FPS" else points[points.FpsGroup == fps_group]
    rows, notes = [], []
    for (v, k), g in sub.groupby(["Video", "Codec"]):
        nat = g[g.curve == "Native"].sort_values("rung")
        hd  = g[g.curve == "Adaptive"].sort_values("rung")
        row = {"Game": short_name(v), "Codec": k,
               "Hand_configs (low->high bitrate)": _hand_config_seq(hd)}
        for m in METRICS:
            bdr, bdq, note = _bd(nat.bitrate, nat[m], hd.bitrate, hd[m], DIRECTION[m])
            row[f"BD-Rate {m} (%)"] = round(bdr, 2) if np.isfinite(bdr) else np.nan
            row[f"BD-Qual {m}"]     = round(bdq, 4) if np.isfinite(bdq) else np.nan
            if note:
                notes.append(f"{short_name(v)}/{k}/{m}: {note}")
        # two columns after LPIPS: mean per-rung enc/dec time change vs native (%)
        p_enc, p_dec = _avg_time_pct(nat, hd)
        row[COL_ENC] = round(p_enc, 2) if np.isfinite(p_enc) else np.nan
        row[COL_DEC] = round(p_dec, 2) if np.isfinite(p_dec) else np.nan
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    bd = pd.DataFrame(rows)
    num = [c for c in bd.columns if c.startswith("BD-")] + [COL_ENC, COL_DEC]
    avg = {}
    for c in num:
        val = bd[c].mean()
        avg[c] = round(val, 4) if c.startswith("BD-Qual") else round(val, 2)
    avg.update({"Game": "AVERAGE", "Codec": "ALL", "Hand_configs (low->high bitrate)": ""})
    bd = pd.concat([bd, pd.DataFrame([avg])], ignore_index=True)
    bd.to_csv(os.path.join(OUTDIR, f"bd_native_vs_Adaptive_{fps_group}.csv"), index=False)

    if notes and fps_group == "All_FPS":
        print(f"\n[BD notes | {fps_group}] BD computed on the monotonic hull for "
              f"these (game/codec/metric):")
        for n in notes:
            print("   -", n)
    return bd


# ----------------------------------------------------------------------------
#  RD-POINTS CSV  (the exact plotted points, wide, with config + times)
# ----------------------------------------------------------------------------
def write_points_csv(points):
    out = points.copy()
    out["Game"] = out.Video.map(short_name)
    out["Resolution_factor"] = out.factor.map(factor_label)
    out["Config"] = [cfg_label(p, f, u, q) for p, f, u, q in
                     zip(out.Profile, out.factor, out.Upscaler, out.TargetQP)]
    cols = ["Game", "Codec", "FpsGroup", "curve", "Source", "rung", "budget_bitrate",
            "bitrate", "Profile", "Resolution_factor", "Upscaler", "TargetQP", "Config",
            "PSNR", "SSIM", "VMAF", "LPIPS", "EncTime", "DecTime"]
    out = out[cols].sort_values(["FpsGroup", "Game", "Codec", "curve", "rung"])
    p = os.path.join(OUTDIR, "rd_points_native_vs_Adaptive.csv")
    out.round(4).to_csv(p, index=False)
    return p


# ----------------------------------------------------------------------------
#  SWITCH BANDWIDTH  (where the ladder changes native <-> resolution-adaptive)
# ----------------------------------------------------------------------------
def _switch_info(hd):
    """Given the Adaptive rows for ONE (game, codec), locate the bitrate at
    which the ladder switches between resolution-adaptive (upscaled) and native.

    Returns a dict with:
      Pattern            - 'Adaptive->Native' (typical: adaptive at low bitrate,
                           native above), 'Native only', 'Adaptive only', or
                           'Mixed (n switches)' if it flips more than once;
      Switch_Mbps        - representative crossover bitrate = midpoint between the
                           highest adaptive point and the first native point above
                           it (NaN if there is no single native/adaptive boundary);
      AdaptiveUpTo_Mbps  - highest bitrate that still uses an upscaled config;
      NativeFrom_Mbps    - lowest bitrate from which native is used (above adaptive);
      AdaptiveResolutions- which downsample factors the adaptive region used.
    """
    g = hd.sort_values("bitrate")
    src = g.Source.tolist()
    br  = [float(x) for x in g.bitrate.tolist()]
    fac = g.factor.tolist()

    up_br  = [b for b, s in zip(br, src) if s == "Upscaled"]
    nat_br = [b for b, s in zip(br, src) if s == "Native"]
    up_to = max(up_br) if up_br else np.nan
    nat_from = np.nan
    switch = np.nan

    if up_br and nat_br:
        nat_above = [b for b in nat_br if b > up_to]
        nat_from = min(nat_above) if nat_above else np.nan
        flips = sum(1 for i in range(1, len(src)) if src[i] != src[i - 1])
        pattern = ("Adaptive->Native" if (flips == 1 and src[0] == "Upscaled")
                   else f"Mixed ({flips} switches)")
        if np.isfinite(nat_from):
            switch = 0.5 * (up_to + nat_from)
    elif up_br:
        pattern = "Adaptive only"
    elif nat_br:
        pattern = "Native only"
    else:
        pattern = "n/a"

    adaptive_res = ",".join(sorted({factor_label(f) for f, s in zip(fac, src) if s == "Upscaled"},
                                   key=lambda x: int(x[:-1]))) or "-"
    return dict(Pattern=pattern, Switch_Mbps=switch, AdaptiveUpTo_Mbps=up_to,
                NativeFrom_Mbps=nat_from, AdaptiveResolutions=adaptive_res)


def switch_bandwidth_table(points):
    """Per (game, codec) bitrate where the ladder switches native <-> adaptive."""
    rows = []
    hdall = points[points.curve == "Adaptive"]
    for (v, k), g in hdall.groupby(["Video", "Codec"]):
        info = _switch_info(g)
        rows.append(dict(
            Game=short_name(v), Codec=k, FpsGroup=g.FpsGroup.iloc[0],
            Pattern=info["Pattern"],
            Switch_Mbps=round(info["Switch_Mbps"], 2) if np.isfinite(info["Switch_Mbps"]) else np.nan,
            AdaptiveUpTo_Mbps=round(info["AdaptiveUpTo_Mbps"], 2) if np.isfinite(info["AdaptiveUpTo_Mbps"]) else np.nan,
            NativeFrom_Mbps=round(info["NativeFrom_Mbps"], 2) if np.isfinite(info["NativeFrom_Mbps"]) else np.nan,
            AdaptiveResolutions=info["AdaptiveResolutions"]))
    df = pd.DataFrame(rows).sort_values(["Game", "Codec"]).reset_index(drop=True)
    df.to_csv(os.path.join(OUTDIR, "switch_bandwidth_per_game.csv"), index=False)
    return df


# ----------------------------------------------------------------------------
#  PLOT  (Native vs Adaptive, chosen config annotated on each point)
# ----------------------------------------------------------------------------
def plot_native_vs_hand(points, video, codec):
    d = points[(points.Video == video) & (points.Codec == codec)]
    if d.empty:
        return None
    nat = d[d.curve == "Native"].sort_values("bitrate")
    hd  = d[d.curve == "Adaptive"].sort_values("bitrate")

    sw = _switch_info(hd)
    swx, lo, hi = sw["Switch_Mbps"], sw["AdaptiveUpTo_Mbps"], sw["NativeFrom_Mbps"]

    fig, axes = plt.subplots(1, 4, figsize=(6.5 * 4, 6))
    for i, (ax, m) in enumerate(zip(axes, METRICS)):
        # crossover band + switch line (adaptive below / native above)
        if np.isfinite(lo) and np.isfinite(hi):
            ax.axvspan(lo, hi, color="#FB8C00", alpha=0.12, zorder=1)
        if np.isfinite(swx):
            ax.axvline(swx, color="#E65100", ls=":", lw=1.4, zorder=2,
                       label=(f"switch to native (~{swx:.1f} Mbps)" if i == 0 else None))
        ax.plot(nat.bitrate, nat[m], "o-", color=C_NAT, lw=2.4, ms=7,
                label="Native", zorder=5)
        ax.plot(hd.bitrate, hd[m], "--", color=C_HAND, lw=1.9, zorder=4,
                label="Adaptive (obj=%s)" % OBJECTIVE)
        up = hd[hd.Source == "Upscaled"]; nv = hd[hd.Source == "Native"]
        if not up.empty:
            ax.scatter(up.bitrate, up[m], marker="s", s=60, facecolor=C_HAND,
                       edgecolor=C_HAND_EDGE, linewidths=1.0, zorder=6,
                       label="Adaptive: upscaled")
        if not nv.empty:
            ax.scatter(nv.bitrate, nv[m], marker="s", s=60, facecolor="white",
                       edgecolor=C_HAND, linewidths=1.4, zorder=6,
                       label="Adaptive: native")
        prev = None
        for _, r in hd.iterrows():
            lab = cfg_label(r.Profile, r.factor, r.Upscaler, r.TargetQP)
            if lab != prev:
                ax.annotate(lab, (r.bitrate, r[m]), textcoords="offset points",
                            xytext=(5, 6), fontsize=6.5, color=C_HAND_EDGE)
                prev = lab
        ax.set_xlabel("Bitrate (Mbps)", fontsize=9)
        ax.set_ylabel(m, fontsize=9)
        ax.set_title(f"{m}  -  {DIR_LABEL[m]}", fontsize=10)
        ax.grid(True, alpha=0.25); ax.tick_params(labelsize=8)

    h, l = axes[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    axes[0].legend(uniq.values(), uniq.keys(), fontsize=8, loc="best")
    sw_txt = (f"  |  switch ~{swx:.1f} Mbps (adaptive below / native above)"
              if np.isfinite(swx) else f"  |  {sw['Pattern']}")
    fig.suptitle(f"Native vs Adaptive (Adaptive maximises {OBJECTIVE})  |  "
                 f"{short_name(video)}  |  {codec}{sw_txt}",
                 fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    p = os.path.join(OUTDIR, f"RD_{short_name(video)}_{codec}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig)
    return p


def _pp(df, title):
    print(f"\n{'='*100}\n  {title}\n{'='*100}")
    with pd.option_context("display.max_columns", None, "display.width", 240,
                           "display.float_format", "{:.3f}".format):
        print(df.to_string(index=False))


# ----------------------------------------------------------------------------
#  MAIN
# ----------------------------------------------------------------------------
def main():
    real = load_csv(REAL_FILE)
    enc_col, dec_col = _find_time_cols(real)

    print(f"\nBuilding ONE Adaptive ladder per (game, codec), chosen by "
          f"maximising the objective = {OBJECTIVE}.")
    print("All metrics (PSNR/SSIM/VMAF/LPIPS) are read off that same chosen config,")
    print("so the plots, the RD-points CSV, and the BD tables are all consistent.\n")

    points = build_points(real, enc_col, dec_col)
    rcsv = write_points_csv(points)

    # per (game, codec) bandwidth where the ladder switches native <-> adaptive
    sw_df = switch_bandwidth_table(points)
    if not sw_df.empty:
        _pp(sw_df, "Switch bandwidth (adaptive below / native above) per game & codec")

    for group in ["30fps", "60fps", "All_FPS"]:
        bd = bd_table(points, group)
        if group == "All_FPS" and not bd.empty:
            _pp(bd, "BD-Rate (%) / BD-Quality  |  Adaptive vs Native  |  All_FPS "
                    "(read from the Adaptive rows of the RD-points CSV)")

    for v, k in points[["Video", "Codec"]].drop_duplicates().values:
        plot_native_vs_hand(points, v, k)

    print(f"\nRD points (plotted curves + chosen config + enc/dec time): {rcsv}")
    print(f"BD tables: {OUTDIR}/bd_native_vs_Adaptive_<group>.csv")
    print(f"Switch bandwidth: {OUTDIR}/switch_bandwidth_per_game.csv")
    print(f"Plots:     {OUTDIR}/RD_<game>_<codec>.png")
    print("\nConsistency: the Adaptive rows in the RD-points CSV ARE the points "
          "plotted in blue,\nand the BD numbers are computed from exactly those rows "
          "(anchor=Native rows), on each curve's monotonic RD hull.")
    print(f"\nAll outputs in ./{OUTDIR}/")


if __name__ == "__main__":
    main()