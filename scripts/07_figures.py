"""Figures 1-3 and S1-S3.

Figure 1A and Figure S1 show satellite imagery, which is not included. To draw them, set SATELLITE_IMAGERY_DIR
(a folder with one tile archive per city, named after the city, and masks.tar.gz) and VALIDATION_IMAGERY_DIR
(the validation sample folder, with images/, masks/, and labels/). Otherwise they are skipped.
"""
import io
import os
import sys
import tarfile
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import FIGURES, OUTCOMES, RAW, ROOT, TABLES, fit_cr, formula, load, marginal_effects

FIGURES.mkdir(parents=True, exist_ok=True)
d = load()

NAMES = {"CHD": "Coronary heart disease", "Stroke": "Stroke", "CKD": "Chronic kidney disease"}
CITY_COLORS = {"Bellevue": "#0072B2", "Brownsville": "#E69F00", "Cleveland": "#009E73",
               "Denver": "#CC79A7", "Detroit": "#D55E00", "Fremont": "#56B4E9", "Kansas City": "#6B6B6B"}
GREEN = "#1B7837"   # SAM3 vegetation
PURPLE = "#7B6FA0"  # MODIS NDVI
MASK_COLORS = {"vegetation": (0, 170, 60), "road": (240, 190, 0), "building": (220, 40, 40)}


def pct(x):
    """Log-unit effect -> percent change in prevalence."""
    return 100 * (np.exp(x) - 1)


def style(font_size=7.5, open_axes=True):
    mpl.rcdefaults()
    rc = {"font.family": "DejaVu Sans", "font.size": font_size, "axes.linewidth": 0.6}
    if open_axes:
        rc.update({"xtick.major.width": 0.6, "ytick.major.width": 0.6,
                   "axes.spines.top": False, "axes.spines.right": False})
    mpl.rcParams.update(rc)


def boot_p():
    s1 = pd.read_csv(TABLES / "tableS1_interaction.csv").set_index("outcome")
    return s1["p_boot"].round(3).to_dict()


# Figure 1: example tiles (A), Cleveland tract maps (B), pipeline (C)
FIG1_TILES = [
    ("Detroit", "26163517500", "('42.35842554380', '-83.05641180870').png", "Dense, street trees"),
    ("Detroit", "26163525500", "('42.33627986220', '-83.10444942670').png", "Low density, open lots"),
]


def _find(root, name):
    hits = sorted(root.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def _load_fig1_tiles(imagery):
    from PIL import Image
    # masks are stored as <city folder>/<tract>/<class>_<tile>.png; the tract ID identifies the tile
    wanted = {f"/{fips}/{cls}_{fn}": (fips, cls) for _, fips, fn, _ in FIG1_TILES for cls in MASK_COLORS}
    masks = {}
    with tarfile.open(_find(imagery, "masks.tar.gz")) as tf:
        for member in tf:
            key = member.name[member.name.find("/", member.name.find("/") + 1):]
            if key in wanted:
                img = Image.open(io.BytesIO(tf.extractfile(member).read())).convert("L")
                masks[wanted[key]] = np.asarray(img) > 127
    tiles = []
    for city, fips, fn, label in FIG1_TILES:
        archive = next(p for p in sorted(imagery.rglob("*.zip")) if city.split()[0] in p.stem)
        with zipfile.ZipFile(archive) as z:
            photo = Image.open(io.BytesIO(z.read(f"{fips}/{fn}"))).convert("RGB")
        over = np.asarray(photo).astype(float) / 255
        for cls, col in MASK_COLORS.items():
            m = masks[(fips, cls)]
            over[m] = 0.4 * over[m] + 0.6 * np.array(col) / 255
        sam3 = Image.fromarray((np.clip(over, 0, 1) * 255).astype(np.uint8))
        tiles.append((photo, sam3, label))
    return tiles


def figure1(imagery):
    import geopandas as gpd
    style(7.0, open_axes=False)
    tiles = _load_fig1_tiles(imagery)
    geo = gpd.read_file(RAW / "tiger2010_cleveland_study_tracts.geojson").to_crs(3857)
    st = geo.rename(columns={"GEOID10": "TractFIPS"}).merge(
        d[["TractFIPS", "vegetation_pct", "building_pct"]], on="TractFIPS")
    xmin, ymin, xmax, ymax = st.total_bounds
    pw = 0.008 * (xmax - xmin)
    legend_colors = {"Vegetation": "#00AA3C", "Road": "#F0BE00", "Building": "#DC2828"}
    steps = [("Satellite Images", "31,723 image tiles\nfrom 7 U.S. cities"),
             ("SAM3 Segmentation", "Pixels labeled vegetation,\nroad, or building"),
             ("Tract Averages", "% coverage of each class\nin 787 census tracts"),
             ("Add Health Data", "CDC disease prevalence\n+ census covariates"),
             ("Statistical Model", "Vegetation × building\ncoverage interaction")]

    FW, FH, L, Wi, gap, bx, mw = 7.0, 4.55, 0.40, 1.42, 0.06, 3.55, 2.75
    mhh = (2 * Wi + 0.10 - 0.18) / 2
    mw2 = min(mw, mhh / ((ymax - ymin) / (xmax - xmin)) * 1.02)
    bx2 = bx + (mw - mw2) * 0.35
    fig = plt.figure(figsize=(FW, FH))
    top = FH - 0.25

    def ax_in(x, y, w, h):
        return fig.add_axes([x / FW, y / FH, w / FW, h / FH])

    # A: tiles
    title_a = None
    for r, (photo, sam3, label) in enumerate(tiles):
        y = top - (r + 1) * Wi - r * 0.10
        for c, img in enumerate([photo, sam3]):
            ax = ax_in(L + c * (Wi + gap), y, Wi, Wi)
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            if r == 0:
                title_a = ax.set_title(["Satellite image", "SAM3 segmentation"][c], fontsize=7.5, pad=3)
            if c == 0:
                ax.set_ylabel(label, fontsize=7.5, labelpad=3)
    y_bottom = top - 2 * Wi - 0.10
    fig.legend(handles=[Patch(color=v, label=k) for k, v in legend_colors.items()], loc="upper center",
               bbox_to_anchor=((L + Wi + gap / 2) / FW, (y_bottom - 0.02) / FH), ncol=3, frameon=False,
               fontsize=7, handlelength=1.1, columnspacing=1.0)

    # B: tract maps
    hh = mhh - 0.03
    for k, (var, cmap, lab) in enumerate([("vegetation_pct", "Greens", "Vegetation\ncoverage (%)"),
                                          ("building_pct", "Reds", "Building\ncoverage (%)")]):
        y = top - (k + 1) * hh - k * 0.16 - 0.02
        ax = ax_in(bx2, y, mw2, hh)
        st.plot(ax=ax, column=var, cmap=cmap, edgecolor="white", linewidth=0.2)
        st.dissolve().boundary.plot(ax=ax, color="0.35", linewidth=0.5)
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        half_w = (xmax - xmin) / 2 + pw
        half_h = half_w * hh / mw2
        if half_h < (ymax - ymin) / 2 + pw:
            half_h = (ymax - ymin) / 2 + pw
            half_w = half_h * mw2 / hh
        ax.set_xlim(cx - half_w, cx + half_w)
        ax.set_ylim(cy - half_h, cy + half_h)
        ax.set_axis_off()
        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(st[var].min(), st[var].max()))
        cb = fig.colorbar(sm, cax=ax_in(bx2 + mw2 + 0.10, y + 0.12, 0.09, hh - 0.24))
        cb.set_label(lab, fontsize=7, labelpad=2)
        cb.ax.tick_params(labelsize=6.5, length=2, pad=1)
        cb.outline.set_linewidth(0.4)
    fig.canvas.draw()
    ty = title_a.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height
    fig.text((bx2 + mw2 / 2) / FW, ty, f"Cleveland census tracts (n = {len(st)})",
             ha="center", va="bottom", fontsize=7.5)

    # C: pipeline
    axc = ax_in(0.10, 0.06, FW - 0.20, 0.62)
    axc.set_xlim(0, 100)
    axc.set_ylim(0, 20)
    axc.set_axis_off()
    g_, n = 1.8, len(steps)
    bw = (100 - g_ * (n - 1)) / n
    x = 0
    for i, (head, body) in enumerate(steps):
        axc.add_patch(FancyBboxPatch((x + 0.3, 1.5), bw - 0.6, 17, boxstyle="round,pad=0.1,rounding_size=1.2",
                                     fc="#DCEAF6" if i == 1 else "#F3F4F6",
                                     ec="#2C6FA6" if i == 1 else "#6B7280", lw=0.8))
        axc.text(x + bw / 2, 12.6, head, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1F2937")
        axc.text(x + bw / 2, 6.6, body, ha="center", va="center", fontsize=6.2, color="#374151")
        if i < n - 1:
            axc.annotate("", xy=(x + bw + g_ - 0.05, 10), xytext=(x + bw + 0.05, 10),
                         arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#374151", mutation_scale=8,
                                         shrinkA=0, shrinkB=0))
        x += bw + g_
    for lab, (xi, yi) in [("A", (0.06, FH - 0.08)), ("B", (bx - 0.15, FH - 0.08)), ("C", (0.06, 0.88))]:
        fig.text(xi / FW, yi / FH, lab, fontsize=10, fontweight="bold", va="top")
    fig.savefig(FIGURES / "Figure1.png", dpi=300)
    fig.savefig(FIGURES / "Figure1.pdf", metadata={"CreationDate": None})
    plt.close(fig)


# Figure 2: vegetation effect across building coverage
def figure2():
    style()
    qs = np.linspace(0.05, 0.95, 91)
    bq = np.quantile(d.building_pct, qs)
    curves = {}
    for oc in OUTCOMES:
        me = pd.DataFrame(marginal_effects(fit_cr(formula(oc), d), d, quantiles=qs))
        me["bpct"] = bq
        curves[oc] = me
    p = boot_p()
    fig = plt.figure(figsize=(7.0, 2.75))
    gs = fig.add_gridspec(2, 3, height_ratios=[4, 1], hspace=0.08, wspace=0.12,
                          left=0.11, right=0.99, top=0.9, bottom=0.17)
    lo_b, hi_b = np.quantile(d.building_pct, [0.05, 0.95])
    ymin = min(pct(curves[o].lo).min() for o in OUTCOMES)
    ymax = max(pct(curves[o].hi).max() for o in OUTCOMES)
    axes = []
    for j, oc in enumerate(OUTCOMES):
        me = curves[oc]
        ax = fig.add_subplot(gs[0, j], sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.fill_between(me.bpct, pct(me.lo), pct(me.hi), color=GREEN, alpha=0.18, lw=0)
        ax.plot(me.bpct, pct(me.me), color=GREEN, lw=1.6)
        ax.axhline(0, color="0.35", lw=0.7, ls=(0, (3, 2)))
        ax.set_xlim(lo_b, hi_b)
        ax.set_ylim(ymin - 0.6, ymax + 0.6)
        ax.tick_params(labelbottom=False, length=2.5)
        ax.set_yticks([-10, -7.5, -5, -2.5, 0, 2.5])
        ax.set_yticklabels(["−10", "−7.5", "−5", "−2.5", "0", "+2.5"])
        ax.set_title(NAMES[oc], fontsize=8, pad=4)
        ax.text(0.04, 0.06, f"Interaction P = {p[oc]:.3f}", transform=ax.transAxes, fontsize=7, va="bottom")
        if j > 0:
            plt.setp(ax.get_yticklabels(), visible=False)
        else:
            ax.set_ylabel("Change in prevalence per\n1-SD more vegetation (%)", fontsize=7.5)
        hx = fig.add_subplot(gs[1, j], sharex=ax)
        hx.hist(d.building_pct[(d.building_pct >= lo_b) & (d.building_pct <= hi_b)],
                bins=np.linspace(lo_b, hi_b, 30), color="0.65", lw=0)
        hx.set_yticks([])
        hx.spines["left"].set_visible(False)
        hx.tick_params(length=2.5)
        if j == 0:
            hx.set_ylabel("Tracts", fontsize=6.5, rotation=0, ha="right", va="center", labelpad=4)
        if j == 1:
            hx.set_xlabel("Tract building coverage (%), 5th–95th percentile", fontsize=7.5)
    fig.savefig(FIGURES / "Figure2.png", dpi=300)
    fig.savefig(FIGURES / "Figure2.pdf", metadata={"CreationDate": None})
    plt.close(fig)


# Figure 3: SAM3 vegetation vs MODIS NDVI
def figure3():
    style()
    nd = pd.read_csv(RAW / "modis_ndvi_2019_tract.csv", dtype={"TractFIPS": str})
    s = d.merge(nd, on="TractFIPS")
    s = s[s.ndvi_2019_mean.notna()]
    t10a = pd.read_csv(TABLES / "tableS10a_ndvi_correlation.csv").set_index("group")
    t10b = pd.read_csv(TABLES / "tableS10b_ndvi_models.csv")
    r_all = t10a.loc["All tracts", "pearson_r"]
    r_within = t10a.loc["Within city (city-demeaned)", "pearson_r"]

    # vegetation effects at the 10th and 90th percentiles of building coverage, from Table S10b
    rows = []
    for r in t10b.itertuples():
        for q in (10, 90):
            k = f"veg_effect_bldg_p{q}"
            rows.append(dict(outcome=r.outcome, exposure="SAM3" if r.exposure.startswith("SAM3") else "NDVI",
                             building_percentile=q, pct_change=pct(getattr(r, k)),
                             pct_change_lo=pct(getattr(r, k + "_lo")), pct_change_hi=pct(getattr(r, k + "_hi"))))
    f3 = pd.DataFrame(rows)
    colors = {"SAM3": GREEN, "NDVI": PURPLE}

    fig = plt.figure(figsize=(7.0, 3.15))
    ax_a = fig.add_axes([0.075, 0.14, 0.33, 0.72])
    ax_b = fig.add_axes([0.53, 0.14, 0.45, 0.72])
    for c, g in s.groupby("city"):
        ax_a.scatter(g.ndvi_2019_mean, g.vegetation_pct, s=7, color=CITY_COLORS[c], alpha=0.75, lw=0, label=c)
    ax_a.set_xlabel("Tract-mean NDVI (MODIS, 2019)")
    ax_a.set_ylabel("SAM3 vegetation coverage (%)")
    ax_a.text(0.03, 0.97, f"r = {r_all:.2f} overall\nr = {r_within:.2f} within cities",
              transform=ax_a.transAxes, va="top", fontsize=7)
    ax_a.legend(fontsize=6.3, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.84),
                handletextpad=0.1, markerscale=1.6, labelspacing=0.25)
    ax_a.margins(0.04)

    # panel B: vegetation effect at the 10th (open) and 90th (filled) percentile of building coverage
    offset = {"SAM3": -0.14, "NDVI": 0.14}
    for i, oc in enumerate(OUTCOMES):
        for ex in ["SAM3", "NDVI"]:
            lo = f3[(f3.outcome == oc) & (f3.exposure == ex) & (f3.building_percentile == 10)].iloc[0]
            hi = f3[(f3.outcome == oc) & (f3.exposure == ex) & (f3.building_percentile == 90)].iloc[0]
            x0, x1 = i + offset[ex] - 0.12, i + offset[ex] + 0.12
            ax_b.plot([x0, x1], [lo["pct_change"], hi["pct_change"]], color=colors[ex], lw=0.9, alpha=0.8, zorder=2)
            for x, r, mk in [(x0, lo, "o"), (x1, hi, "s")]:
                ax_b.errorbar(x, r["pct_change"], yerr=[[r["pct_change"] - r["pct_change_lo"]], [r["pct_change_hi"] - r["pct_change"]]],
                              fmt=mk, ms=3.6, color=colors[ex], mfc="white" if mk == "o" else colors[ex], mew=1.0,
                              elinewidth=0.9, capsize=0, zorder=3)
        p_sam3 = t10b[(t10b.outcome == oc) & t10b.exposure.str.startswith("SAM3")].interaction_p_boot.iloc[0]
        p_ndvi = t10b[(t10b.outcome == oc) & t10b.exposure.str.startswith("MODIS")].interaction_p_boot.iloc[0]
        ax_b.text(i, -9.3, f"P = {p_sam3:.3f}", ha="center", va="center", fontsize=6.4, color=GREEN)
        ax_b.text(i, -10.6, f"P = {p_ndvi:.2f}", ha="center", va="center", fontsize=6.4, color=PURPLE)
    ax_b.axhline(0, color="0.35", lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax_b.set_xticks(range(3))
    ax_b.set_xticklabels([NAMES[o].replace(" disease", "\ndisease") for o in OUTCOMES])
    ax_b.tick_params(axis="x", length=0)
    ax_b.set_xlim(-0.5, 2.5)
    ax_b.set_ylim(-11.4, 13.5)
    ax_b.set_yticks([-5, 0, 5, 10])
    ax_b.set_yticklabels(["−5", "0", "+5", "+10"])
    ax_b.spines["left"].set_bounds(-8, 13.5)
    ax_b.set_ylabel("Change in prevalence per\n1-SD more vegetation (%)")
    handles = [Line2D([], [], color=GREEN, marker="s", ms=4, lw=0.9, label="SAM3 vegetation"),
               Line2D([], [], color=PURPLE, marker="s", ms=4, lw=0.9, label="MODIS NDVI"),
               Line2D([], [], color="0.3", marker="o", mfc="white", ms=4, lw=0, label="10th pct building coverage"),
               Line2D([], [], color="0.3", marker="s", ms=4, lw=0, label="90th pct building coverage")]
    ax_b.legend(handles=handles, fontsize=6.3, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                columnspacing=1.2, handletextpad=0.4)
    fig.text(0.515, 0.14 + 0.72 * (1.4 / 24.9), "Interaction P\n(bootstrap)", ha="right", va="center", fontsize=6.0, color="0.35")
    fig.text(0.008, 0.97, "A", fontsize=10, fontweight="bold", va="top")
    fig.text(0.455, 0.97, "B", fontsize=10, fontweight="bold", va="top")
    fig.savefig(FIGURES / "Figure3.png", dpi=300)
    fig.savefig(FIGURES / "Figure3.pdf", metadata={"CreationDate": None})
    plt.close(fig)


# Figure S1: validation examples
def figureS1(pkg):
    """pkg: validation sample folder with images/, masks/ (SAM3) and labels/ (reference)."""
    from PIL import Image
    mpl.rcdefaults()
    picks = ["rv_34", "rv_25", "rv_43", "rv_31"]
    res = ROOT / "validation" / "results"
    per = pd.read_csv(res / "per_tile_class.csv")
    city = pd.read_csv(res / "validation_sample.csv").set_index("sample_id")["city"]
    tile_iou = per.groupby("sample_id")["iou"].mean()

    def mk(p):
        return np.asarray(Image.open(p).convert("L")) > 127

    def base(sid):
        return np.asarray(Image.open(pkg / "images" / f"{sid}.png").convert("RGB")).astype(float) / 255

    def overlay(sid, src):
        out = base(sid)
        for k, col in MASK_COLORS.items():
            m = mk(pkg / src / f"{sid}_{k}.png")
            out[m] = 0.45 * out[m] + 0.55 * np.array(col) / 255
        return out

    def disagree(sid):
        out = base(sid).mean(2, keepdims=True).repeat(3, 2) * 0.5 + 0.5
        for k, col in MASK_COLORS.items():
            x = mk(pkg / "labels" / f"{sid}_{k}.png") ^ mk(pkg / "masks" / f"{sid}_{k}.png")
            out[x] = np.array(col) / 255
        return out

    W, L, R, T, Bm = 6.9, 0.155, 0.995, 0.965, 0.055
    H = (4 * (R - L) * W / 3) / (T - Bm)
    fig, axes = plt.subplots(4, 3, figsize=(W, H))
    fig.subplots_adjust(left=L, right=R, top=T, bottom=Bm, wspace=0.02, hspace=0.02)
    for r, sid in enumerate(picks):
        for c, (img, ttl) in enumerate([(overlay(sid, "labels"), "Manually corrected reference"),
                                        (overlay(sid, "masks"), "SAM3 segmentation"),
                                        (disagree(sid), "Disagreement")]):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            if r == 0:
                ax.set_title(ttl, fontsize=8.5, pad=4)
        axes[r, 0].set_ylabel(f"{city[sid]}\nIoU {tile_iou[sid]:.2f}", fontsize=8.5, rotation=0,
                              ha="right", va="center", labelpad=6)
    h = [Patch(color=np.array(v) / 255, label=k.capitalize()) for k, v in MASK_COLORS.items()]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.575, 0.0))
    fig.savefig(FIGURES / "FigureS1.png", dpi=300)
    fig.savefig(FIGURES / "FigureS1.pdf", metadata={"CreationDate": None})
    plt.close(fig)


# Figure S2: vegetation vs building coverage, by city
def figureS2():
    style()
    p10, p90 = np.quantile(d.building_pct, [0.10, 0.90])
    order = ["Detroit", "Cleveland", "Denver", "Kansas City", "Brownsville", "Fremont", "Bellevue"]
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.93, bottom=0.12, wspace=0.08, hspace=0.28)
    axl = axs.ravel()

    def draw(ax, g, c, title):
        ax.axvspan(p10, p90, color="0.93", lw=0, zorder=0)
        for xv in [p10, p90]:
            ax.axvline(xv, color="0.55", lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.scatter(g.building_pct, g.vegetation_pct, s=6, color=c, alpha=0.8, lw=0, zorder=2)
        r = np.corrcoef(g.vegetation_pct, g.building_pct)[0, 1]
        ax.set_title(title, fontsize=7.3, pad=2)
        ax.text(0.96, 0.95, f"r = {r:+.2f}".replace("+-", "−").replace("-", "−"),
                transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
        ax.tick_params(length=2, labelsize=6.5)

    draw(axl[0], d, "0.15", f"All cities (n = {len(d)})")
    for k, c in enumerate(order, 1):
        g = d[d.city == c]
        draw(axl[k], g, CITY_COLORS[c], f"{c} (n = {len(g)})")
    axl[0].set_xlim(0, 38)
    axl[0].set_ylim(-1, 46)
    for ax in axs[:, 0]:
        ax.set_ylabel("Vegetation (%)", fontsize=7)
    fig.text(0.54, 0.03, "Building coverage (%)", ha="center", fontsize=7.5)
    fig.savefig(FIGURES / "FigureS2.png", dpi=300)
    fig.savefig(FIGURES / "FigureS2.pdf", metadata={"CreationDate": None})
    plt.close(fig)


# Figure S3: leave-one-city-out interaction estimates
def figureS3():
    style()
    s3 = pd.read_csv(TABLES / "tableS3_leave_one_city_out.csv")
    cities = ["Bellevue", "Brownsville", "Cleveland", "Denver", "Detroit", "Fremont", "Kansas City"]
    labs = ["All cities (N = 787)"] + [f"Without {c}" for c in cities]
    keys = ["Full Sample"] + [f"Excl. {c}" for c in cities]
    ys = [0] + list(np.arange(1, 8) + 0.5)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.1), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.9, bottom=0.2, wspace=0.08)
    for j, oc in enumerate(OUTCOMES):
        ax = axs[j]
        sub = s3[s3.outcome == oc]
        full = sub[sub["sample"].str.startswith("Full")].beta.iloc[0]
        ax.axvline(0, color="0.35", lw=0.7, ls=(0, (3, 2)))
        ax.axvline(full, color=GREEN, lw=0.6, alpha=0.5)
        for y, k in zip(ys, keys):
            r = sub[sub["sample"].str.startswith(k)].iloc[0]
            c_ = GREEN if k == "Full Sample" else "0.25"
            ax.errorbar(r.beta, y, xerr=1.96 * r.se, fmt="D" if k == "Full Sample" else "o",
                        ms=4 if k == "Full Sample" else 3.4, color=c_, elinewidth=0.9, capsize=0,
                        mfc=c_ if r.p_boot < 0.05 else "white", mew=1.0)
        ax.set_title(NAMES[oc], fontsize=7.8, pad=3)
        ax.tick_params(axis="x", length=2.5, labelsize=6.8)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(-0.05, 0.012)
        ax.set_xticks([-0.04, -0.02, 0])
        ax.set_xticklabels(["−0.04", "−0.02", "0"])
        ax.spines["left"].set_visible(False)
    axs[0].invert_yaxis()
    axs[0].set_yticks(ys)
    axs[0].set_yticklabels(labs, fontsize=7)
    axs[1].set_xlabel("Vegetation × building coverage interaction (b, 95% CI)", fontsize=7.3)
    fig.text(0.2, 0.02, "Filled marker: bootstrap P < 0.05; open marker: P ≥ 0.05", fontsize=6.2, color="0.35")
    fig.savefig(FIGURES / "FigureS3.png", dpi=300)
    fig.savefig(FIGURES / "FigureS3.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    figure2()
    figure3()
    figureS2()
    figureS3()
    done = ["2", "3", "S2", "S3"]
    sat = os.environ.get("SATELLITE_IMAGERY_DIR")
    if sat and Path(sat).is_dir():
        figure1(Path(sat))
        done.insert(0, "1")
    else:
        print("Figure 1 skipped: set SATELLITE_IMAGERY_DIR to render it (needs the imagery archives)")
    val = os.environ.get("VALIDATION_IMAGERY_DIR")
    if val and Path(val).is_dir():
        figureS1(Path(val))
        done.insert(-2, "S1")
    else:
        print("Figure S1 skipped: set VALIDATION_IMAGERY_DIR to render it (needs the validation tiles)")
    print("wrote Figures " + ", ".join(done))
