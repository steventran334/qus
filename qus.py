"""
qus_app.py — Streamlit app for Vevo 2100 QUS + nanobubble destruction analysis.

Run with:   streamlit run qus_app.py

Backend is qus_pipeline.py (must be in the same folder). The app:
  1. Browse a data folder, list acquisitions (one per .iq.bmode).
  2. Show B-mode and contrast frames; draw a polygon ROI on either.
  3. Apply each ROI per-acquisition, OR draw once and apply to all powers.
  4. Run per-frame QUS trajectories + Porter-2006 destruction kinetics.
  5. View trajectory overlays, destruction summary, and a results table.

QUS results are validated for B-MODE only (matched to MATLAB to ~1%). The
contrast view is for visualization / ROI placement; contrast QUS is not yet
validated and is not computed here.
"""

import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath

import qus_pipeline as qp
import qus_video as qv

try:
    from streamlit_drawable_canvas import st_canvas
    HAVE_CANVAS = True
except ImportError:
    HAVE_CANVAS = False

# --------------------------------------------------------------------------- #
#  Page setup + light, deliberate styling (lab instrument, not a landing page)
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="QUS · Nanobubble Destruction", layout="wide")

st.markdown("""
<style>
  h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; letter-spacing:-0.5px; }
  .metric-card { background:#f6f8fa; border:1px solid #d0d7de; border-radius:8px;
                 padding:14px 16px; color:#1f2328; }
  .accent { color:#0f7b6c; font-weight:600; }
  .muted  { color:#57606a; font-size:0.85rem; }
  .stDataFrame { font-family:'IBM Plex Mono', monospace; }
</style>
""", unsafe_allow_html=True)

st.title("QUS · Nanobubble Destruction")
st.markdown("<span class='muted'>Vevo 2100 quantitative ultrasound — per-frame "
            "trajectories and acoustic destruction kinetics. "
            "<span class='accent'>B-mode QUS validated against MATLAB to ~1%.</span></span>",
            unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
#  Session state
# --------------------------------------------------------------------------- #
ss = st.session_state
ss.setdefault("rois", {})          # {label: vertices list}
ss.setdefault("results", {})       # {label: result dict}
ss.setdefault("shared_roi", None)  # vertices used for all powers


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def list_acquisitions(folder):
    """Return list of (label, bmode_path) for every .iq.bmode in folder.
    Not cached: listing is instant, and a cached listing goes stale when files
    are copied into the folder after the app first looked at it."""
    folder = Path(folder)
    out = []
    for b in sorted(folder.glob("*.iq.bmode")):
        out.append((b.stem.replace(".iq", ""), str(b)))
    return out


@st.cache_data(show_spinner=False)
def bmode_image(bmode_path, iframe=1):
    """Reconstruct one frame -> (LCI dB image, contrast LCI or None, extent)."""
    param = qp.parse_vsi_xml(str(bmode_path).replace(".iq.bmode", ".iq.xml"))
    I, Q = qp.read_bmode_iq(bmode_path, param, iframe)
    RF, LatD, AxD = qp.reconstruct_rf(I, Q, param)
    _, LCI = qp.compute_sa_lci(RF)
    extent = [LatD[0], LatD[-1], AxD[-1], AxD[0]]

    # contrast (if present) — display only
    cpath = str(bmode_path).replace(".iq.bmode", ".iq.contrast")
    contrast = None
    if Path(cpath).exists():
        try:
            # contrast uses the same line geometry; reconstruct frame 1 for display
            Ic, Qc = qp.read_bmode_iq(cpath, param, iframe)  # same layout
            RFc, _, _ = qp.reconstruct_rf(Ic, Qc, param)
            _, contrast = qp.compute_sa_lci(RFc)
        except Exception:
            contrast = None
    return LCI, contrast, extent, RF.shape


def short_label(lbl):
    """'2026-05-29-15-24-58_NBs 4p-2026-05-29-14-25-10_1' -> 'NBs 4p'."""
    import re
    m = re.match(r"^\d{4}(?:-\d{2}){5}_(.+?)-\d{4}(?:-\d{2}){5}(?:_\d+)?$", lbl)
    return m.group(1) if m else lbl


def roi_extent(mask, extent):
    """Axial / lateral range (mm) covered by a mask on the RF grid."""
    rows, cols = mask.shape
    r = np.where(mask.any(axis=1))[0]; c = np.where(mask.any(axis=0))[0]
    if not len(r):
        return None
    lat0, lat1, ax1, ax0 = extent
    ax_mm = lambda i: ax0 + (ax1 - ax0) * i / (rows - 1)
    lat_mm = lambda j: lat0 + (lat1 - lat0) * j / (cols - 1)
    return {"ax": (ax_mm(r[0]), ax_mm(r[-1])), "lat": (lat_mm(c[0]), lat_mm(c[-1])),
            "npix": int(mask.sum())}


def roi_preview_fig(LCI, extent, mask, title=""):
    """B-mode in mm with the ROI mask shaded and outlined."""
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.imshow(LCI, cmap="gray", vmin=-60, vmax=0, aspect="auto", extent=extent)
    ax.imshow(np.ma.masked_where(~mask, mask.astype(float)), cmap="winter", alpha=0.18,
              vmin=0, vmax=1, aspect="auto", extent=extent, interpolation="nearest")
    rows, cols = mask.shape
    xs = np.linspace(extent[0], extent[1], cols); ys = np.linspace(extent[3], extent[2], rows)
    ax.contour(xs, ys, mask.astype(float), levels=[0.5], colors="#00a88f", linewidths=1.8)
    e = roi_extent(mask, extent)
    if e:
        for v in e["ax"]:
            ax.axhline(v, color="#f2a600", lw=1, ls="--")
        for v in e["lat"]:
            ax.axvline(v, color="#f2a600", lw=1, ls="--")
    ax.set_xlabel("Lateral (mm)"); ax.set_ylabel("Axial (mm)")
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def show_roi_preview(LCI, extent, mask, title):
    e = roi_extent(mask, extent)
    p1, p2 = st.columns([3, 2])
    with p1:
        fig = roi_preview_fig(LCI, extent, mask, title)
        st.pyplot(fig); plt.close(fig)
    with p2:
        if e:
            st.metric("Axial range", f"{e['ax'][0]:.2f} – {e['ax'][1]:.2f} mm",
                      f"{e['ax'][1] - e['ax'][0]:.2f} mm deep", delta_color="off")
            st.metric("Lateral range", f"{e['lat'][0]:.2f} – {e['lat'][1]:.2f} mm",
                      f"{e['lat'][1] - e['lat'][0]:.2f} mm wide", delta_color="off")
            st.metric("Mask size", f"{e['npix']:,} px",
                      f"{100 * e['npix'] / mask.size:.0f}% of the image", delta_color="off")
        else:
            st.warning("The ROI covers no pixels.")


def lci_to_uint8(LCI, vmin=-60, vmax=0):
    """Map a dB image to 0-255 grayscale for canvas background."""
    img = np.clip(LCI, vmin, vmax)
    img = (img - vmin) / (vmax - vmin) * 255
    return np.nan_to_num(img).astype(np.uint8)


QUS_PARAMS = {"us_core": "QUS amplitude (a.u.)",
              "SS": "Spectral slope (dB/MHz)",
              "MBF": "Midband fit (dB)",
              "YINT": "Y-intercept (dB)"}


def read_pressure_sync(raw, od_nm=600.0, half_nm=2.0):
    """Read the OD recording for the overlay -> DataFrame(elapsed_s, pressure_kPa, OD600).

    Accepts either a spectro.m pressure *_sync*.csv (elapsed_s, pressure_kPa, OD600)
    or a spectro.m *_abs.csv (Clock_time, Elapsed_s, IntTime, NumAvg, one column per
    wavelength); for the latter OD600 is the mean absorbance over od_nm +/- half_nm
    and pressure_kPa is NaN (no pressure logged)."""
    import pandas as pd
    df = pd.read_csv(io.BytesIO(raw))
    if "Elapsed_s" in df.columns and "OD600" not in df.columns:
        meta = {"Clock_time", "Elapsed_s", "IntTime", "NumAvg"}
        wl_cols = [c for c in df.columns if c not in meta]
        wl = np.array([float(c) for c in wl_cols])
        sel = np.abs(wl - od_nm) <= half_nm
        if not sel.any():
            sel = np.abs(wl - od_nm) == np.abs(wl - od_nm).min()
        od = df[[c for c, k in zip(wl_cols, sel) if k]].to_numpy(float).mean(axis=1)
        return pd.DataFrame({"elapsed_s": df["Elapsed_s"].to_numpy(float),
                             "pressure_kPa": np.nan, "OD600": od}).dropna(subset=["OD600"])
    cols = {c.lower().strip(): c for c in df.columns}
    need = ["elapsed_s", "pressure_kpa", "od600"]
    missing = [n for n in need if n not in cols]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    df = df[[cols[n] for n in need]].dropna()
    df.columns = ["elapsed_s", "pressure_kPa", "OD600"]
    return df


def overlay_figure(frames, t_s, y, ylabel, sync, offset_s=0.0, title=""):
    """QUS parameter (left axis) + OD600 (right axis) vs frame, with applied
    pressure on a top axis aligned to the same frames. Vevo t = 0 is taken as
    pressure elapsed_s = 0 (+ offset_s)."""
    frames = np.asarray(frames); t_s = np.asarray(t_s, float) - t_s[0]
    dt = float(np.median(np.diff(t_s)))
    p_frame = (sync["elapsed_s"].to_numpy() + offset_s) / dt + 1
    od = sync["OD600"].to_numpy(); pk = sync["pressure_kPa"].to_numpy(float)
    has_p = np.isfinite(pk).any()
    f_end = p_frame[-1]
    od_c = "#2b6cb0"
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.weight": "bold", "axes.labelweight": "bold",
                         "axes.titleweight": "bold"}):
        fig, ax = plt.subplots(figsize=(8, 5))
        if f_end < frames[-1]:
            ax.axvspan(f_end, frames[-1], color="0.9", zorder=0)
            ax.axvline(f_end, color="0.4", ls=":", lw=1.5)
        ax.plot(frames, y, color="k", lw=1.5, label=ylabel.split(" (")[0])
        ax.set_xlabel("Frame"); ax.set_ylabel(ylabel); ax.set_xlim(frames[0], frames[-1])
        ax2 = ax.twinx()
        ax2.plot(p_frame, od, color=od_c, lw=2, ls="--", label="OD600")
        ax2.set_ylabel("OD600", color=od_c)
        ax2.set_ylim(0, max(1.05, float(np.nanmax(od)) * 1.05))
        ax2.tick_params(axis="y", colors=od_c)
        axes_ = [ax, ax2]
        if has_p:
            top = ax.secondary_xaxis("top")
            step = 50 if np.nanmax(pk) <= 400 else 100
            kt = [k for k in np.arange(0, np.nanmax(pk) + 1, step)]
            if np.nanmax(pk) - kt[-1] > step * 0.3:
                kt.append(round(float(np.nanmax(pk))))
            top.set_xticks(np.interp(kt, pk, p_frame), labels=[f"{k:g}" for k in kt])
            top.set_xlabel("Applied pressure (kPa)")
            axes_.append(top)
        for a in axes_:
            for s in a.spines.values():
                s.set_linewidth(2)
            a.tick_params(direction="out", width=2, length=6, labelsize=11)
        ax2.spines["right"].set_color(od_c)
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        if f_end < frames[-1]:
            h1 = h1 + [plt.Rectangle((0, 0), 1, 1, color="0.9")]
            l1 = l1 + ["after sweep" if has_p else "after OD recording"]
        ax.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(1.14, 1), frameon=False)
        if title:
            ax.set_title(title, pad=12)
        fig.tight_layout()
    return fig


def rf_grid(bmode_path):
    """(axial mm per row, lateral mm per column) of an acquisition's RF grid,
    read from its .iq.xml (matches reconstruct_rf without reconstructing)."""
    p = qp.parse_vsi_xml(str(bmode_path).replace(".iq.bmode", ".iq.xml"))
    rows = int(p["BmodeNumSamples"]) * (8 if p["BmodeQuad2x"] else 16)
    cols = int(p["BmodeNumFocalZones"] * p["BmodeNumLines"])
    return (np.linspace(p["BmodeDepthOffset"], p["BmodeDepth"], rows),
            np.linspace(0, p["BmodeWidth"], cols))


def roi_poly_mm(roi):
    """Saved ROI -> polygon in (lateral mm, axial mm), using the extent of the
    acquisition it was drawn on."""
    dw, dh = roi["disp"]
    lat0, lat1, ax1, ax0 = roi["extent"]
    v = np.asarray(roi["vertices"], float)
    return np.column_stack([lat0 + v[:, 0] / dw * (lat1 - lat0),
                            ax0 + v[:, 1] / dh * (ax1 - ax0)])


def roi_mask_for(roi, bmode_path):
    """Rasterize a saved ROI onto one acquisition's own RF grid, in mm, so a
    shared ROI stays at the same depth even when imaging depth/width differ."""
    ax_mm, lat_mm = rf_grid(bmode_path)
    if "extent" not in roi:                       # ROI saved by an older version
        if tuple(roi["shape"]) != (len(ax_mm), len(lat_mm)):
            raise ValueError("this ROI was saved before ROIs were stored in mm and the "
                             "acquisition's image size differs; redraw the ROI")
        return polygon_to_mask(roi["vertices"], roi["shape"], *roi["disp"])
    path = MplPath(roi_poly_mm(roi))
    LL, AA = np.meshgrid(lat_mm, ax_mm)
    return path.contains_points(np.column_stack([LL.ravel(), AA.ravel()])).reshape(AA.shape)


def polygon_to_mask(vertices, shape, canvas_w, canvas_h):
    """Rasterize polygon (canvas pixel coords) onto the RF grid (shape = rows,cols).
    Matches MATLAB roipoly: point-in-polygon fill on the image grid."""
    rows, cols = shape
    # canvas coords are in display pixels; scale to RF grid
    sx = cols / canvas_w
    sy = rows / canvas_h
    verts = np.array([[v[0] * sx, v[1] * sy] for v in vertices])
    path = MplPath(verts)
    yy, xx = np.mgrid[0:rows, 0:cols]
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    mask = path.contains_points(pts).reshape(rows, cols)
    return mask


# --------------------------------------------------------------------------- #
#  Sidebar — data + reference selection
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Data")
    data_folder = st.text_input("Experiment folder",
                                value=str(Path.home() / "Documents" / "QUS_python" /
                                          "data" / "2026-06-26 - test"))
    roi_folder = st.text_input("ROI / reference folder",
                               value=str(Path(data_folder) / "260626_ROI"))
    ref_file = st.text_input("Reference .mat",
                             value="Zus_MS250_bmode_30dB_ref.mat")

    st.divider()
    st.header("ROI mode")
    roi_mode = st.radio("Apply ROI", ["Per-acquisition", "One ROI for all powers"],
                        help="Per-acquisition: draw a separate ROI on each well "
                             "(use when gels differ per power). Shared: draw once, "
                             "apply to all.")

    st.divider()
    n_frames = st.number_input("Frames to process (0 = all)", 0, 1000, 0)
    n_frames = None if n_frames == 0 else int(n_frames)

# load acquisitions + reference
try:
    acqs = list_acquisitions(data_folder)
    ref = qp.load_reference(Path(roi_folder) / ref_file)
    ref_ok = True
except Exception as e:
    st.error(f"Could not load data/reference: {e}")
    acqs, ref_ok = [], False

if not HAVE_CANVAS:
    st.warning("`streamlit-drawable-canvas` not installed. Run: "
               "`pip install streamlit-drawable-canvas`  — then restart the app. "
               "Polygon drawing is disabled until then.")

# --------------------------------------------------------------------------- #
#  Tabs
# --------------------------------------------------------------------------- #
tab_roi, tab_run, tab_results = st.tabs(["1 · Draw ROIs", "2 · Run QUS", "3 · Results"])

# ---- Tab 1: ROI drawing -------------------------------------------------- #
with tab_roi:
    if not acqs:
        st.info("Point the sidebar at a folder containing .iq.bmode files.")
    else:
        labels = [a[0] for a in acqs]
        # friendly short labels (e.g. the power token if present)
        sel = st.selectbox("Acquisition", labels, format_func=short_label)
        bmode_path = dict(acqs)[sel]

        LCI, contrast, extent, rf_shape = bmode_image(bmode_path)
        bg = lci_to_uint8(LCI)

        view = st.radio("Draw on", ["B-mode", "Contrast"] if contrast is not None else ["B-mode"],
                        horizontal=True)
        img = bg if view == "B-mode" else lci_to_uint8(contrast)

        # show both side by side for reference
        c1, c2 = st.columns(2)
        with c1:
            st.caption("B-mode (QUS computed here)")
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(LCI, cmap="gray", vmin=-60, vmax=0, aspect="auto", extent=extent)
            ax.set_xlabel("lateral (mm)"); ax.set_ylabel("axial (mm)")
            st.pyplot(fig); plt.close(fig)
        with c2:
            if contrast is not None:
                st.caption("Contrast (display only)")
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.imshow(contrast, cmap="inferno", vmin=-60, vmax=0, aspect="auto", extent=extent)
                ax.set_xlabel("lateral (mm)"); ax.set_ylabel("axial (mm)")
                st.pyplot(fig); plt.close(fig)
            else:
                st.caption("No contrast file for this acquisition.")

        st.markdown("**Draw polygon** — click vertices, double-click / close to finish.")
        if HAVE_CANVAS:
            from PIL import Image
            disp_h, disp_w = 360, 540
            bg_img = Image.fromarray(img).resize((disp_w, disp_h))
            canvas = st_canvas(
                fill_color="rgba(78,201,176,0.25)",
                stroke_color="#4ec9b0", stroke_width=2,
                background_image=bg_img, height=disp_h, width=disp_w,
                drawing_mode="polygon", key=f"canvas_{sel}_{view}",
            )
            if canvas.json_data and canvas.json_data["objects"]:
                obj = canvas.json_data["objects"][-1]
                if obj["type"] == "path":
                    pts = [(p[1], p[2]) for p in obj["path"] if len(p) >= 3]
                elif "points" in obj:
                    pts = [(p["x"], p["y"]) for p in obj["points"]]
                else:
                    pts = []
                if len(pts) >= 3:
                    st.markdown("**ROI preview** (drawn polygon, not yet saved)")
                    show_roi_preview(LCI, extent, polygon_to_mask(pts, rf_shape, disp_w, disp_h),
                                     short_label(sel))
                    if st.button("Save this ROI"):
                        mask = polygon_to_mask(pts, rf_shape, disp_w, disp_h)
                        ss.rois[sel] = {"vertices": pts, "shape": rf_shape,
                                        "disp": (disp_w, disp_h), "npix": int(mask.sum()),
                                        "extent": list(extent), "drawn_on": sel}
                        if roi_mode == "One ROI for all powers":
                            ss.shared_roi = ss.rois[sel]
                        st.success(f"ROI saved for {sel[:40]} — {int(mask.sum())} pixels"
                                   + (" (shared with all powers)" if roi_mode.startswith("One") else ""))

        # show saved ROIs
        if ss.rois:
            st.divider()
            applied = (ss.shared_roi if (roi_mode.startswith("One") and ss.shared_roi)
                       else ss.rois.get(sel))
            if applied:
                st.markdown(f"**ROI that will be used for {short_label(sel)}**"
                            + (" (shared ROI)" if roi_mode.startswith("One") else ""))
                try:
                    show_roi_preview(LCI, extent, roi_mask_for(applied, bmode_path),
                                     short_label(sel))
                except ValueError as e:
                    st.warning(f"Can't apply this ROI to {short_label(sel)}: {e}.")
            st.caption("Saved ROIs")
            for lbl, r in ss.rois.items():
                rng = ""
                if "extent" in r:
                    pm = roi_poly_mm(r)
                    rng = (f" — axial {pm[:, 1].min():.2f}–{pm[:, 1].max():.2f} mm, "
                           f"lateral {pm[:, 0].min():.2f}–{pm[:, 0].max():.2f} mm")
                st.write(f"• {short_label(lbl)} — {r['npix']:,} px{rng}")


# ---- Tab 2: run -------------------------------------------------------- #
with tab_run:
    if not acqs or not ref_ok:
        st.info("Load data and a reference first.")
    elif not ss.rois and ss.shared_roi is None:
        st.info("Draw at least one ROI in tab 1.")
    else:
        ready = {}
        for lbl, path in acqs:
            roi = ss.shared_roi if (roi_mode.startswith("One") and ss.shared_roi) else ss.rois.get(lbl)
            if roi:
                ready[lbl] = (path, roi)
        missing = [short_label(l) for l, _ in acqs if l not in ready]
        chosen = st.multiselect(
            "Acquisitions to process", list(ready), default=list(ready),
            key="run_sel_" + str(abs(hash(tuple(ready)))),   # reset when the ROI set changes
            format_func=short_label,
            help="Only acquisitions with an ROI are listed. Remove any you don't want to run.")
        if missing:
            st.caption("No ROI yet (draw one in tab 1 to add): " + ", ".join(missing))
        done = [short_label(l) for l in chosen if l in ss.results]
        if done:
            st.caption("Already processed (will be re-run): " + ", ".join(done))
        to_run = [(l, *ready[l]) for l in chosen]

        if st.button(f"Run QUS on {len(to_run)} selected", type="primary",
                     disabled=not to_run):
            prog = st.progress(0.0, text="Starting…")
            n_run = len(to_run)
            for i, (lbl, path, roi) in enumerate(to_run):
                try:
                    mask = roi_mask_for(roi, path)
                except ValueError as e:
                    st.error(f"{short_label(lbl)}: {e}. Skipped.")
                    continue

                def _tick(fr, fmax, i=i, lbl=lbl):
                    if fr % 5 and fr != fmax:
                        return
                    prog.progress(min((i + fr / fmax) / n_run, 1.0),
                                  text=f"Run {i + 1}/{n_run} · frame {fr}/{fmax} · {lbl[:45]}")

                traj = qp.run_qus_trajectory(path, mask, ref, n_frames=n_frames, progress=False,
                                             callback=_tick)
                times = qp.read_frame_times(path)[:len(traj["us_core"])]
                dest = qp.quantify_destruction(traj["us_core"], times, label=lbl)
                ss.results[lbl] = {"traj": traj, "times": times, "destruction": dest,
                                   "path": path, "roi": roi}
                prog.progress((i + 1) / len(to_run))
            prog.progress(1.0, text=f"Done · {n_run} acquisitions")
            st.success(f"Processed {len(to_run)} acquisitions.")


# ---- Tab 3: results ---------------------------------------------------- #
with tab_results:
    if not ss.results:
        st.info("Run QUS in tab 2 to see results.")
    else:
        labels = list(ss.results.keys())

        # summary metrics row
        st.subheader("Destruction summary")
        cols = st.columns(len(labels))
        for col, lbl in zip(cols, labels):
            d = ss.results[lbl]["destruction"]
            kstr = f"{d['k']:.3f} s⁻¹" if not np.isnan(d["k"]) else "—"
            col.markdown(f"<div class='metric-card'><b>{lbl[:18]}</b><br>"
                         f"<span class='muted'>peak→end loss</span><br>"
                         f"<span style='font-size:1.6rem' class='accent'>{d['pct_drop']:.1f}%</span><br>"
                         f"<span class='muted'>k = {kstr}</span></div>",
                         unsafe_allow_html=True)

        # trajectory overlay
        st.subheader("QUS trajectories")
        keys = [("us_core", "ROI backscatter"), ("MBF", "Midband fit (dB)"),
                ("SS", "Spectral slope (dB/MHz)"), ("YINT", "Y-intercept (dB)")]
        fig, ax = plt.subplots(2, 2, figsize=(12, 7))
        for lbl in labels:
            t = ss.results[lbl]["traj"]
            for j, (k, ttl) in enumerate(keys):
                ax.flat[j].plot(t["frames"], t[k], alpha=0.8, label=lbl[:14])
        for j, (k, ttl) in enumerate(keys):
            ax.flat[j].set_title(ttl); ax.flat[j].set_xlabel("frame")
            ax.flat[j].grid(alpha=0.3); ax.flat[j].legend(fontsize=7)
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

        # destruction fits
        st.subheader("Destruction kinetics")
        c1, c2 = st.columns(2)
        with c1:
            fig, axx = plt.subplots(figsize=(6, 4.5))
            for lbl in labels:
                d = ss.results[lbl]["destruction"]
                axx.plot(d["t_decay"], d["y_decay"], ".", ms=3, alpha=0.35)
                if not np.isnan(d["k"]):
                    tt = np.linspace(0, d["t_decay"][-1], 200)
                    axx.plot(tt, qp._exp_decay(tt, d["A"], d["k"], d["N"]),
                             "-", lw=2, label=f"{lbl[:12]} k={d['k']:.3f}")
            axx.set_xlabel("time since peak (s)"); axx.set_ylabel("normalized backscatter")
            axx.legend(fontsize=7); axx.grid(alpha=0.3)
            st.pyplot(fig); plt.close(fig)
        with c2:
            fig, axx = plt.subplots(figsize=(6, 4.5))
            drops = [ss.results[l]["destruction"]["pct_drop"] for l in labels]
            axx.bar(range(len(labels)), drops, color="#4ec9b0")
            axx.set_xticks(range(len(labels)))
            axx.set_xticklabels([l[:10] for l in labels], rotation=30, ha="right", fontsize=7)
            axx.set_ylabel("% backscatter lost"); axx.set_title("Destruction extent")
            axx.grid(alpha=0.3, axis="y")
            st.pyplot(fig); plt.close(fig)

        # table + download
        st.subheader("Results table")
        import pandas as pd
        rows = []
        for lbl in labels:
            d = ss.results[lbl]["destruction"]
            rows.append({"acquisition": lbl, "peak_frame": d["peak_frame"],
                         "peak_val": round(d["peak_val"], 1),
                         "pct_drop": round(d["pct_drop"], 1),
                         "k_per_s": round(d["k"], 4) if not np.isnan(d["k"]) else None,
                         "k_err": round(d["k_err"], 4) if not np.isnan(d["k_err"]) else None,
                         "note": d["note"]})
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
        st.download_button("Download results CSV", df.to_csv(index=False),
                           "qus_destruction_results.csv", "text/csv")

        # QUS + OD600 overlay (pressurization runs)
        st.subheader("QUS + OD600 overlay")
        st.markdown("<span class='muted'>For pressurization runs: upload the spectro.m "
                    "<code>*_sync*.csv</code> (elapsed_s, pressure_kPa, OD600) recorded with "
                    "this acquisition. Vevo t = 0 is taken as pressure elapsed_s = 0; use the "
                    "offset if they were not started together.</span>",
                    unsafe_allow_html=True)
        oc1, oc2, oc3 = st.columns([2, 1, 1])
        ov_lbl = oc1.selectbox("Acquisition", labels, key="ov_acq", format_func=short_label)
        ov_par = oc2.selectbox("QUS parameter", list(QUS_PARAMS), key="ov_par",
                               format_func=lambda k: QUS_PARAMS[k].split(" (")[0])
        ov_off = oc3.number_input("Pressure offset (s)", value=0.0, step=0.2, key="ov_off",
                                  help="Added to the pressure elapsed_s. Positive = the pressure "
                                       "sweep started after the Vevo acquisition.")
        oc4, oc5 = st.columns([2, 2])
        ov_delta = oc4.checkbox("Plot as change from baseline", key="ov_delta",
                                value=ov_par != "us_core",
                                help="Subtracts the mean of the first N frames.")
        ov_nb = oc5.number_input("Baseline frames", 1, 200, 25, key="ov_nb",
                                 disabled=not ov_delta)
        sync_up = st.file_uploader("Pressure sync CSV or spectro _abs.csv", type=["csv"],
                                   key="ov_sync",
                                   help="*_sync*.csv from a pressure run, or the _abs.csv from "
                                        "spectro.m (OD600 = 598-602 nm mean; no pressure axis).")

        tr = ss.results[ov_lbl]["traj"]
        times = np.asarray(ss.results[ov_lbl]["times"], float)
        n = min(len(tr["frames"]), len(times))
        fr_, t_ = tr["frames"][:n], times[:n] - times[0]
        traj_df = pd.DataFrame({"frame": fr_, "t_s": np.round(t_, 4),
                                **{k: tr[k][:n] for k in QUS_PARAMS}})
        if sync_up is None:
            st.info("Upload the pressure sync CSV (or the spectro _abs.csv) to draw the overlay.")
        else:
            try:
                sync = read_pressure_sync(sync_up.getvalue())
            except Exception as e:
                st.error(f"Could not read the sync CSV: {e}")
                sync = None
            if sync is not None:
                y = np.asarray(tr[ov_par][:n], float)
                ylab = QUS_PARAMS[ov_par]
                if ov_delta:
                    y = y - y[:int(ov_nb)].mean()
                    ylab = "Δ " + ylab[0].lower() + ylab[1:]
                fig = overlay_figure(fr_, t_, y, ylab, sync, ov_off, title=ov_lbl[:60])
                st.pyplot(fig)
                png, svg = io.BytesIO(), io.BytesIO()
                fig.savefig(png, format="png", dpi=300, bbox_inches="tight")
                fig.savefig(svg, format="svg", bbox_inches="tight")
                plt.close(fig)
                stem = f"{ov_lbl[:40]}_{ov_par}_od600_overlay"
                d1, d2 = st.columns(2)
                d1.download_button("Overlay (PNG, 300 dpi)", png.getvalue(), f"{stem}.png",
                                   "image/png")
                d2.download_button("Overlay (SVG)", svg.getvalue(), f"{stem}.svg",
                                   "image/svg+xml")

                # review video: B-mode frame + overlay with a moving cursor
                st.markdown("**Review video**")
                res = ss.results[ov_lbl]
                bpath = res.get("path") or dict(acqs).get(ov_lbl)
                v1, v2 = st.columns([1, 2])
                speed = v1.select_slider("Playback speed", [1.0, 2.0, 4.0, 8.0], value=4.0,
                                         key="ov_speed", format_func=lambda x: f"{x:g}×")
                vkey = (ov_lbl, ov_par, bool(ov_delta), int(ov_nb), float(ov_off), speed,
                        sync_up.name)
                if not bpath or not Path(bpath).exists():
                    st.info("The .iq.bmode for this run isn't in the experiment folder, so the "
                            "B-mode video can't be made.")
                elif v2.button("Render review video", key="ov_render"):
                    import tempfile
                    vprog = st.progress(0.0, text="Rendering…")
                    param = qp.parse_vsi_xml(str(bpath).replace(".iq.bmode", ".iq.xml"))
                    with tempfile.TemporaryDirectory() as td:
                        out = Path(td) / "review.mp4"
                        qv.render_overlay_video(
                            bpath, fr_, t_, y, ylab, sync, out, offset_s=ov_off,
                            roi_mm=qv.roi_vertices_mm(res.get("roi"), param),
                            title=ov_lbl[:60], speed=speed,
                            progress=lambda i, n: vprog.progress(
                                i / n, text=f"Rendering frame {i}/{n}"))
                        ss["ov_video"] = (vkey, out.read_bytes())
                    vprog.progress(1.0, text="Done")
                vid = ss.get("ov_video")
                if vid and vid[0] == vkey:
                    st.video(vid[1])
                    st.download_button("Review video (MP4)", vid[1], f"{stem}_review.mp4",
                                       "video/mp4")
                elif vid:
                    st.caption("Settings changed since the last render. Render again to update.")
        st.download_button("Per-frame QUS trajectory (CSV, for videosync)",
                           traj_df.to_csv(index=False),
                           f"{ov_lbl[:40]}_qus_trajectory.csv", "text/csv",
                           help="frame, t_s (from Vevo frame clock, 0 = first frame), "
                                "us_core, SS, MBF, YINT. Upload this to the videosync app "
                                "to add the QUS + OD600 pane.")
