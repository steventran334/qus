"""
qus_video.py
============
Render a review video for one pressurization run: B-mode frame (left, ROI
outlined) next to the QUS + OD600 overlay (right) with a cursor that follows
the frame. Written as H.264 MP4 through imageio-ffmpeg.

Timing: Vevo frame times (t_s, 0 = first frame) drive the video. The pressure
sweep is placed with elapsed_s + offset_s on the same clock, as in the overlay
figure.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

import qus_pipeline as qp

OD_C = "#2b6cb0"


def bmode_db_frames(bmode_path, param, n_frames, dyn_range=60.0):
    """Log-compressed IQ envelope per frame (samples x lines), dB relative to
    the brightest pixel of frame 1, so brightness changes across frames are kept."""
    I, Q = qp.read_bmode_iq(bmode_path, param, 1)
    ref = np.abs(I + 1j * Q).max() or 1.0
    for fr in range(1, n_frames + 1):
        if fr > 1:
            I, Q = qp.read_bmode_iq(bmode_path, param, fr)
        env = np.abs(I + 1j * Q)
        with np.errstate(divide="ignore"):
            db = 20 * np.log10(env / ref)
        yield np.clip(np.nan_to_num(db, neginf=-dyn_range), -dyn_range, 0)


def render_overlay_video(bmode_path, frames, t_s, y, ylabel, sync, out_path,
                         offset_s=0.0, roi_mm=None, title="", speed=1.0,
                         progress=None):
    """Write the review MP4. Returns the output path.

    frames, t_s, y : per-frame QUS trajectory (t_s in s, 0 = first frame)
    sync           : DataFrame with elapsed_s, pressure_kPa, OD600
    roi_mm         : optional (N, 2) array of ROI polygon vertices (lateral mm, depth mm)
    speed          : playback speed relative to real time
    progress       : optional callback(i, n)
    """
    import imageio_ffmpeg

    param = qp.parse_vsi_xml(str(bmode_path).replace(".iq.bmode", ".iq.xml"))
    frames = np.asarray(frames); t_s = np.asarray(t_s, float); y = np.asarray(y, float)
    n = len(frames)
    dt = float(np.median(np.diff(t_s)))
    fps = max(1.0, speed / dt)

    t_od = sync["elapsed_s"].to_numpy(float) + offset_s
    od = sync["OD600"].to_numpy(float); pk = sync["pressure_kPa"].to_numpy(float)
    has_p = np.isfinite(pk).any()
    t_end = t_od[-1]
    ext = [0, param["BmodeWidth"], param["BmodeDepth"], param["BmodeDepthOffset"]]

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.weight": "bold", "axes.labelweight": "bold"})
    fig = plt.figure(figsize=(12.8, 5.4), dpi=100)   # 1280 x 540 px (even)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.6], wspace=0.28,
                          left=0.06, right=0.93, top=0.82, bottom=0.22)
    axb = fig.add_subplot(gs[0]); ax = fig.add_subplot(gs[1])

    gen = bmode_db_frames(bmode_path, param, n)
    im = axb.imshow(next(gen), cmap="gray", vmin=-60, vmax=0, aspect="auto", extent=ext)
    if roi_mm is not None and len(roi_mm) >= 3:
        rp = np.vstack([roi_mm, roi_mm[:1]])
        axb.plot(rp[:, 0], rp[:, 1], color="#ffd400", lw=1.5)
    axb.set_xlabel("Lateral (mm)"); axb.set_ylabel("Depth (mm)")
    axb.set_title("B-mode", fontsize=11)
    label = axb.text(0.0, 1.13, "", transform=axb.transAxes, fontsize=11, va="bottom")

    xmax = max(t_s[-1], t_end)
    if t_end < xmax:
        ax.axvspan(t_end, xmax, color="0.9", zorder=0)
    ax.plot(t_s, y, color="k", lw=1.4, label=ylabel.split(" (")[0])
    ax.set_xlim(0, xmax); ax.set_xlabel("Time (s)"); ax.set_ylabel(ylabel)
    ax2 = ax.twinx()
    ax2.plot(t_od, od, color=OD_C, lw=2, ls="--", label="OD600")
    ax2.set_ylim(0, max(1.05, float(od.max()) * 1.05))
    ax2.set_ylabel("OD600", color=OD_C); ax2.tick_params(axis="y", colors=OD_C)
    axes_ = [ax, ax2, axb]
    if has_p:
        top = ax.secondary_xaxis("top")
        step = 50 if np.nanmax(pk) <= 400 else 100
        kt = list(np.arange(0, np.nanmax(pk) + 1, step))
        if np.nanmax(pk) - kt[-1] > step * 0.3:
            kt.append(round(float(np.nanmax(pk))))
        top.set_xticks(np.interp(kt, pk, t_od), labels=[f"{k:g}" for k in kt])
        top.set_xlabel("Applied pressure (kPa)")
        axes_.append(top)
    for a in axes_:
        for s in a.spines.values():
            s.set_linewidth(2)
        a.tick_params(direction="out", width=2, length=5, labelsize=10)
    ax2.spines["right"].set_color(OD_C)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2 + [plt.Rectangle((0, 0), 1, 1, color="0.9")],
              l1 + l2 + ["after sweep" if has_p else "after OD recording"], loc="upper center", bbox_to_anchor=(0.5, -0.17),
              ncol=3, frameon=False, fontsize=10)
    if title:
        fig.suptitle(title, fontsize=12, x=0.45)
    cur = ax.axvline(0, color="#d62728", ls=":", lw=2)
    dq, = ax.plot([t_s[0]], [y[0]], "o", color="#d62728", mec="k", ms=8, zorder=5)
    do, = ax2.plot([t_od[0]], [od[0]], "o", color="#d62728", mec=OD_C, ms=8, zorder=5)

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    w, h = canvas.get_width_height()
    writer = imageio_ffmpeg.write_frames(str(out_path), (w, h), fps=fps, codec="libx264",
                                         pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                                         quality=None, bitrate=None,
                                         output_params=["-crf", "20", "-preset", "veryfast",
                                                        "-movflags", "+faststart"],
                                         macro_block_size=1)
    writer.send(None)
    try:
        for i in range(n):
            if i > 0:
                im.set_data(next(gen))
            tt = t_s[i]
            cur.set_xdata([tt, tt]); dq.set_data([tt], [y[i]])
            if tt <= t_end:
                k = int(np.argmin(np.abs(t_od - tt)))
                do.set_data([t_od[k]], [od[k]]); do.set_visible(True)
                ptxt = (f"P = {np.interp(tt, t_od, pk):.0f} kPa" if has_p
                        else f"OD600 = {od[k]:.3f}")
            else:
                do.set_visible(False)
                ptxt = "sweep ended" if has_p else "OD recording ended"
            label.set_text(f"Frame {frames[i]}/{frames[-1]}  ·  t = {tt:.1f} s  ·  {ptxt}")
            canvas.draw()
            writer.send(np.asarray(canvas.buffer_rgba())[:, :, :3].tobytes())
            if progress is not None and (i % 10 == 0 or i == n - 1):
                progress(i + 1, n)
    finally:
        writer.close()
        plt.close(fig)
    return out_path


def roi_vertices_mm(roi, param):
    """Convert a saved app ROI (canvas pixel vertices) to (lateral mm, depth mm)."""
    if not roi:
        return None
    if "extent" in roi:                      # extent of the acquisition it was drawn on
        dw, dh = roi["disp"]
        lat0, lat1, ax1, ax0 = roi["extent"]
        v = np.asarray(roi["vertices"], float)
        return np.column_stack([lat0 + v[:, 0] / dw * (lat1 - lat0),
                                ax0 + v[:, 1] / dh * (ax1 - ax0)])
    dw, dh = roi["disp"]
    v = np.asarray(roi["vertices"], float)
    x = v[:, 0] / dw * param["BmodeWidth"]
    yv = param["BmodeDepthOffset"] + v[:, 1] / dh * (param["BmodeDepth"] - param["BmodeDepthOffset"])
    return np.column_stack([x, yv])
