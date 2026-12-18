"""Build the main fixed-budget comparison from the frozen generator/seed pairs."""

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
PACKED_ARCHIVE = PAPER / "data" / "archive"
DATA = PACKED_ARCHIVE if PACKED_ARCHIVE.is_dir() else PAPER.parent / "article" / "data"
OUT = PAPER / "figures"
SHORT, LONG = 1999872, 39999488
KEYS = ["generator", "n_windows", "init_seed"]
WAVE_REPEAT = ("waveform", LONG, 1)
GENERATORS = {
    "arima", "chaotic", "ets", "fbm", "garch", "kernelsynth",
    "sde", "stepfunction", "timesynth", "tsi", "waveform",
}
STYLE = {
    "prequential": {
        "heading": "Prequential area",
        "unit": "million nats; log scale",
        "axis": [((7, 225), [10, 20, 50, 100, 200]),
                 ((28, 3800), [30, 100, 300, 1000, 3000])],
    },
    "requential": {
        "heading": "Requential KL",
        "unit": "million nats",
        "axis": [((5.5, 10.0), [6, 7, 8, 9, 10])],
    },
    "v-information": {
        "heading": r"Predictive $\mathcal{V}$-information",
        "unit": "nats per window",
        "axis": [((35, 305), [50, 100, 150, 200, 250, 300])] * 2,
    },
}
INK, MUTED, GRID = "#1e2b34", "#526676", "#dce5e9"
BLUE, ORANGE, REF = "#17688a", "#a1482b", "#91a3ad"
LEADER = "#8297a9"
NAMES = {
    "arima": "ARIMA", "chaotic": "Chaotic", "ets": "ETS", "fbm": "fBm",
    "garch": "GARCH", "kernelsynth": "KernelSynth", "sde": "Switching OU",
    "stepfunction": "StepFunction", "timesynth": "TimeSynth", "tsi": "TSI",
    "waveform": "Waveform",
}
# Preferred label centers from the archived report figures, in axes coordinates.
# The layout optimizer can move these when adapting to the CPAL panel height.
PREFERRED = {
    ("prequential", 0): {
        "fbm": (.07, .14), "sde": (.10, .45), "timesynth": (.245, .54),
        "garch": (.24, .15), "arima": (.41, .32), "ets": (.42, .045),
        "stepfunction": (.79, .94), "tsi": (.58, .25), "kernelsynth": (.73, .04),
        "waveform": (.77, .34), "chaotic": (.81, .63),
    },
    ("prequential", 1): {
        "sde": (.075, .44), "fbm": (.12, .15), "garch": (.22, .50),
        "timesynth": (.41, .56), "arima": (.48, .18), "ets": (.36, .05),
        "stepfunction": (.55, .31), "tsi": (.68, .12), "kernelsynth": (.87, .135),
        "waveform": (.72, .80), "chaotic": (.88, .56), "repeat": (.75, .46),
    },
    ("v-information", 0): {
        "kernelsynth": (.51, .05), "ets": (.91, .09), "waveform": (.30, .15),
        "sde": (.13, .22), "stepfunction": (.66, .93), "tsi": (.69, .17),
        "arima": (.58, .43), "fbm": (.40, .33), "garch": (.76, .34),
        "chaotic": (.83, .60), "timesynth": (.13, .44),
    },
    ("v-information", 1): {
        "kernelsynth": (.47, .035), "ets": (.93, .07), "waveform": (.39, .79),
        "sde": (.105, .46), "stepfunction": (.43, .15), "tsi": (.62, .13),
        "arima": (.81, .43), "fbm": (.31, .30), "garch": (.67, .32),
        "chaotic": (.87, .70), "timesynth": (.12, .18), "repeat": (.32, .47),
    },
}


def measurement_pairs():
    read = lambda name: pd.read_csv(DATA / (name + ".csv"), float_precision="round_trip")
    raw = read("run_statistics").set_index(KEYS).sort_index()
    primary = {(g, b, 0) for g in GENERATORS for b in (SHORT, LONG)}
    assert raw.index.is_unique and set(raw.index) == primary | {WAVE_REPEAT}
    assert raw["run"].is_unique
    task = read("task_ratios")
    assert set(task["run"]) == set(raw["run"])
    assert len(task) == 23 * 55 and task["config"].nunique() == 55
    assert not task.duplicated(["run", "config"]).any()
    assert task.groupby("run")["config"].nunique().eq(55).all()
    assert (task["crps_ratio"] > 0).all()
    geomean = task.groupby("run")["crps_ratio"].apply(lambda ratios: np.exp(np.log(ratios).mean()))
    np.testing.assert_allclose(raw["run"].map(geomean), raw["crps_geo"], rtol=3e-12, atol=1e-13)

    def join(name, col, coverage, scale=1.0):
        source = read(name).set_index(KEYS).sort_index()
        assert source.index.is_unique and set(source.index) == coverage
        matched = raw.loc[source.index]
        assert source["run"].equals(matched["run"])
        np.testing.assert_array_equal(source["series"], matched["series"])
        np.testing.assert_allclose(source["crps_geo"], matched["crps_geo"], rtol=1e-14)
        return matched[["crps_geo"]].assign(x=source[col] / scale).reset_index()

    return {
        "prequential": raw[["crps_geo"]].assign(x=raw["area_ema_mnats"]).reset_index(),
        "requential": join(
            "requential_vs_crps_2m", "estimated_kl_bits", {key for key in primary if key[1] == SHORT},
            scale=1e6 / np.log(2),
        ),
        "v-information": join(
            "v_information_vs_crps", "v_information_bits_per_window", primary | {WAVE_REPEAT},
            scale=1 / np.log(2),
        ),
    }


@dataclass(frozen=True)
class LabelPosition:
    center: tuple[float, float]
    rect: tuple[float, float, float, float]
    end: tuple[float, float]
    loss: float


def area_overlap(s, t):
    return (max(0., min(s[2], t[2]) - max(s[0], t[0]))
            * max(0., min(s[3], t[3]) - max(s[1], t[1])))


def enters(a, b, rect):
    """Whether the visible leader crosses another label's bounding box."""
    aa, bb = 0., 1.
    for k in (0, 1):
        d = b[k] - a[k]
        if abs(d) < 1e-12:
            if not rect[k] < a[k] < rect[k+2]:
                return False
            continue
        t0, t1 = sorted(((rect[k] - a[k])/d, (rect[k+2] - a[k])/d))
        aa, bb = max(aa, t0), min(bb, t1)
        if aa >= bb:
            return False
    return True


def cross(a, b, c, d):
    def orient(P,Q,R):
        return (Q[0]-P[0])*(R[1]-P[1])-(Q[1]-P[1])*(R[0]-P[0])
    return orient(a,b,c)*orient(a,b,d)<0 and orient(c,d,a)*orient(c,d,b)<0


def distance_to_segment(p, a, b):
    x, y = b[0]-a[0], b[1]-a[1]
    length2 = x*x+y*y
    t = 0.0 if not length2 else np.clip(((p[0]-a[0])*x+(p[1]-a[1])*y)/length2, 0, 1)
    return np.hypot(p[0]-a[0]-t*x, p[1]-a[1]-t*y)


def plot_labels(fig, ax, method, column, values, font, mark_radii):
    # Coordinates in points make the tested label/marker clearances independent of DPI.
    zoom = fig.dpi / 72.0
    pts = ax.transData.transform(values[["x", "crps_geo"]].to_numpy()) / zoom
    bound = ax.get_window_extent().extents / zoom + np.array([2, 1.7, -2, -1.7])
    names = [NAMES[row.generator] + (" (seed 1)" if row.init_seed else "")
             for row in values.itertuples()]
    assert len(names) == len(set(names)) == len(pts)
    preferred = PREFERRED.get((method, column), {})
    marks = [(x-r,y-r,x+r,y+r) for (x,y),r in zip(pts, mark_radii+.65)]
    wave = np.flatnonzero(values["generator"].eq("waveform"))
    wave_segment = pts[wave] if len(wave)==2 else None
    renderer = fig.canvas.get_renderer()
    opts, fonts = [], []
    for i, row in enumerate(values.itertuples()):
        key = "repeat" if row.init_seed else row.generator
        pref = ax.transAxes.transform(preferred[key])/zoom if key in preferred else None
        fp = FontProperties(family=font, size=7.3)
        fonts.append(fp)
        tw, th, depth = renderer.get_text_width_height_descent(names[i], fp, ismath=False)
        # Reserve the full typographic line box, not just the visible ink.
        # The 7.3 pt text has an 8.76 pt Lato or ~8.50 pt DejaVu line box.
        w, h = tw/zoom+3.1, max(11.4, (th+depth)/zoom+3.2)
        x,y = pts[i]
        proposals = [] if pref is None else [pref]
        for radius in (3.2, 6., 10., 15., 21., 29., 40., 55., 70.):
            for angle in np.linspace(0, 2*np.pi, 18, endpoint=False):
                dx,dy = np.cos(angle),np.sin(angle)
                proposals.append((x+dx*(w/2+radius), y+dy*(h/2+radius)))
        if method == "v-information" and column == 0 and key == "kernelsynth":
            for dx in range(20, 89, 4):
                for dy in (-2, -4, -6, -9, -13):
                    proposals.append((x+dx,y+dy))
        seen, candidates = set(), []
        for cx,cy in proposals:
            cx = float(np.clip(cx, bound[0]+w/2, bound[2]-w/2))
            cy = float(np.clip(cy, bound[1]+h/2, bound[3]-h/2))
            if method == "v-information" and column == 0 and key == "arima":
                # Do not put this low-CRPS label next to the high-CRPS point.
                if cy > y + 40 or np.hypot(cx-x, cy-y) > 63:
                    continue
            dedup = round(cx,1),round(cy,1)
            if dedup in seen:
                continue
            seen.add(dedup)
            rect = (cx-w/2, cy-h/2, cx+w/2, cy+h/2)
            if any(area_overlap(rect, obstacle) > 0 for obstacle in marks):
                continue
            if wave_segment is not None and enters(*wave_segment, rect):
                continue
            # The lower-right corner of this crowded panel is the clearest
            # path from KernelSynth; leave the left margin to nearby labels.
            if method == "v-information" and column == 0 and key == "kernelsynth":
                if cx < x + 16 or cy > y + 2:
                    continue
            end = float(np.clip(x,rect[0],rect[2])),float(np.clip(y,rect[1],rect[3]))
            distance = np.hypot(x-end[0],y-end[1])
            if any(distance_to_segment(pts[j], pts[i], end) < mark_radii[j]+.42
                   for j in range(len(pts)) if i!=j):
                continue
            if wave_segment is not None and i not in wave and cross(pts[i], end, *wave_segment):
                continue
            preference = 0.0 if pref is None else .13*np.hypot(cx-pref[0],cy-pref[1])
            candidates.append(LabelPosition((cx,cy),rect,end,distance+preference))
        assert len(candidates) >= 6, (method,column,names[i])
        opts.append(sorted(candidates,key=lambda q:q.loss)[:65])

    m = len(pts)
    adjacency = np.linalg.norm(pts[:,None,:] - pts[None,:,:],axis=-1)
    crowding = np.exp(-adjacency/13).sum(axis=1)
    rng = np.random.default_rng(461208)

    def paired(i,j,u,v):
        wipe = area_overlap(u.rect,v.rect)>1e-9
        if method == "v-information" and {names[i], names[j]} == {"fBm", "TSI"}:
            expanded = (u.rect[0]-2.0,u.rect[1],u.rect[2]+2.0,u.rect[3])
            wipe = wipe or area_overlap(expanded, v.rect) > 1e-9
        hits = enters(pts[i],u.end,v.rect) or enters(pts[j],v.end,u.rect)
        crossed = cross(pts[i],u.end,pts[j],v.end)
        return 2000 * (wipe or hits or crossed)

    best, best_score = None, np.inf
    for rep in range(78 if (method, column) == ("v-information", 0) else 26):
        order = np.argsort(-(crowding + (0 if rep==0 else rng.normal(0,.84,m))))
        if (method, column) == ("v-information", 0):
            arima = names.index("ARIMA")
            if rep % 3 == 1:
                order = [arima] + [i for i in order if i != arima]
        chosen, loss = {}, 0.0
        for i in order:
            def cost(q):
                return q.loss + sum(paired(i,j,q,v) for j,v in chosen.items())
            choice = min(opts[i],key=cost)
            loss += cost(choice)
            chosen[i] = choice
        if loss < best_score:
            best, best_score = chosen, loss
    # Reciprocally refine positions, with every other name already visible.
    for _ in range(2):
        for i in range(m):
            best[i]=min(opts[i],key=lambda q:q.loss+sum(
                paired(i,j,q,v) for j,v in best.items() if i!=j))
    collisions = [(names[i],names[j]) for i,j in combinations(range(m),2)
                  if paired(i,j,best[i],best[j])]
    assert not collisions, (method,column,collisions)
    for i,row in enumerate(values.itertuples()):
        to_axes = lambda xy: ax.transAxes.inverted().transform(np.asarray(xy)*zoom)
        xy = pts[i]
        end = np.asarray(best[i].end)
        d = np.linalg.norm(end-xy)
        color = ORANGE if row.init_seed else INK
        if d > mark_radii[i]+.24:
            # Paint the exact straight segment approved by the layout checks.
            # The reserved label rectangle also provides a small gap before its text.
            start = xy+(end-xy)*(mark_radii[i]+.15)/d
            ax.add_line(Line2D(*np.stack([to_axes(start),to_axes(end)]).T,
                               transform=ax.transAxes, color=ORANGE if row.init_seed else LEADER,
                               lw=.62, zorder=3.7, solid_capstyle="butt"))
        ax.text(*to_axes(best[i].center), names[i], transform=ax.transAxes,
                ha="center", va="center", fontproperties=fonts[i], color=color, zorder=6,
                bbox=dict(boxstyle="square,pad=.055", facecolor="white", edgecolor="none"))
    print(method, "2M" if column == 0 else "40M", len(pts),
          "named points; no label, marker or leader collisions.")

def plot_row(fig, rid, method, measures, font):
    y = (.690, .403, .116)[rid]
    h = .217
    style = STYLE[method]
    letter = "abc"[rid]
    fig.text(.103, y+h+.026, letter, fontsize=10.1, weight="bold", va="center")
    title = f"{style['heading']}  ({style['unit']})"
    fig.text(.127, y+h+.026, title, fontsize=9.1, weight="bold", va="center")
    for cid, budget in enumerate((SHORT, LONG)):
        if cid and method == "requential":
            continue
        x0 = (.103, .562)[cid]
        ax = fig.add_axes([x0, y, .412, h])
        f = measures[measures["n_windows"].eq(budget)]
        main = f[f["init_seed"].eq(0)]
        assert len(main) == 11 and np.isfinite(f["x"]).all()
        limits, ticks = style["axis"][cid]
        if method == "prequential":
            ax.set_xscale("log")
        # All five panels display the same CRPS scale, not pooled ranks.
        ax.set(xlim=limits, ylim=(.54, 1.70), yticks=[.6, .8, 1.0, 1.2, 1.4, 1.6])
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set(color=MUTED, linewidth=.60)
        ax.tick_params(axis="both", color=MUTED, labelcolor=MUTED, labelsize=7.5,
                       width=.55, length=2.5, pad=2.7)
        if cid:
            ax.set_yticklabels([])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.54)
        ax.axhline(1, color=REF, lw=.85, ls=(0, (4, 2.8)), zorder=1)
        # Keep nearby observations separate without moving their data coordinates.
        points = ax.transData.transform(f[["x", "crps_geo"]].to_numpy())/(fig.dpi/72)
        d = np.linalg.norm(points[:,None,:]-points[None,:,:],axis=-1)
        np.fill_diagonal(d, np.inf)
        radii = np.minimum(2.4, .46*d.min(axis=1))
        primary = f["init_seed"].eq(0).to_numpy()
        ax.scatter(main["x"], main["crps_geo"], s=4*radii[primary]**2, color=BLUE,
                   edgecolor="white", linewidth=.45, zorder=4)
        secondary = f[~primary]
        if len(secondary):
            pair = f[f["generator"].eq("waveform")].sort_values("init_seed")
            assert budget == LONG and len(secondary) == 1 and pair["init_seed"].tolist() == [0, 1]
            ax.plot(pair["x"], pair["crps_geo"], lw=1.25, color=ORANGE,
                    ls=(0, (3.4, 2.1)), zorder=3)
            if method == "prequential":
                first = pair.iloc[0]
                ax.scatter(first["x"], first["crps_geo"], s=60, facecolors="none",
                           edgecolor=ORANGE, linewidth=.9, zorder=5)
                radii[(f["generator"].eq("waveform") & primary).to_numpy()]=4.25
            ax.scatter(secondary["x"], secondary["crps_geo"], s=31, marker="D", color="white",
                       edgecolor=ORANGE, linewidth=1.15, zorder=5)
            radii[~primary]=4.25
        plot_labels(fig, ax, method, cid, f, font, radii)

def waveform_callout(fig, measured):
    pair = measured.loc[measured["n_windows"].eq(LONG) & measured["generator"].eq("waveform")]
    pair = pair.sort_values("init_seed")
    assert pair["init_seed"].tolist() == [0, 1]
    area = pair["x"].to_numpy()
    score = pair["crps_geo"].to_numpy()
    assert 0 < np.ptp(area) / area.mean() < .005 and score[0] > 1 > score[1]

    ax = fig.add_axes([.562, .418, .412, .182], facecolor="#f5f8fa")
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(.001, lw=1.7, color=ORANGE)
    ax.text(.055, .86, "Waveform at 40M", weight="bold", fontsize=9.0, va="center")
    ax.text(.055, .67, "Nearly the same area, different forecasts",
            fontsize=7.6, color=MUTED, va="center")
    for xx, seed, c in ((.71, 0, BLUE), (.91, 1, ORANGE)):
        ax.text(xx, .47, f"Seed {seed}", fontsize=7.5, color=c,
                ha="center", va="center", weight="bold")
        ax.text(xx, .29, f"{area[seed]:,.0f}", fontsize=8, ha="center", va="center")
        ax.text(xx, .12, f"{score[seed]:.2f}", fontsize=8, ha="center", va="center", weight="bold")
    ax.text(.055, .29, "Prequential area (million nats)", fontsize=7.6, va="center")
    ax.text(.055, .12, "Relative CRPS", fontsize=7.6, va="center")


def draw(preview=None):
    font = "Lato" if any(f.name == "Lato" for f in fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": font, "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK,
        "axes.unicode_minus": True, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(6.13, 4.86), layout=None)
    fig.text(.309, .972, "2M windows", ha="center", va="center", fontsize=10.1, weight="bold")
    fig.text(.768, .972, "40M windows", ha="center", va="center", fontsize=10.1, weight="bold")
    fig.text(.024, .50, "Relative CRPS (lower is better)", ha="center", va="center",
             fontsize=9.1, rotation="vertical")
    measured = measurement_pairs()
    assert {k: len(v) for k, v in measured.items()} == {
        "prequential": 23, "requential": 11, "v-information": 23,
    }
    for rid, (method, f) in enumerate(measured.items()):
        plot_row(fig, rid, method, f, font)
    waveform_callout(fig, measured["prequential"])
    handles = [
        Line2D([], [], marker="o", mfc=BLUE, mec="white", ms=6, lw=0, label="Initialization seed 0"),
        Line2D([], [], marker="D", mfc="white", mec=ORANGE, ms=4.8, color=ORANGE,
               lw=1, ls=(0, (2.5, 2.1)), label="Waveform seed 1"),
        Line2D([], [], color=REF, lw=.85, ls=(0, (4, 2.8)), label="Seasonal naïve"),
    ]
    fig.legend(handles=handles, frameon=False, loc="center left", bbox_to_anchor=(.10, .052),
               ncols=3, fontsize=7.9, handletextpad=.48, borderpad=.05, handlelength=1.6,
               columnspacing=1.33)
    fig.text(.975, .052, r"Higher score $\rightarrow$", ha="right", va="center", color=MUTED, fontsize=7.9)
    crop = Bbox.from_extents(0, .17, 6.13, 4.86)
    fig.savefig(OUT / "downstream-scores.pdf", bbox_inches=crop, metadata={
        "Title": "Synthetic pretraining scores and zero-shot forecasting at fixed budgets",
        "Author": "", "CreationDate": None, "ModDate": None,
    })
    if preview is not None:
        fig.savefig(preview, dpi=220, bbox_inches=crop, facecolor="white")
    plt.close(fig)
    print("Verified fixed-budget points: prequential 23, requential 11, predictive V-information 23.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview", type=Path, help="also save the figure as a PNG")
    draw(p.parse_args().preview)
