#!/usr/bin/env python3
"""The corpus-construction flow chart for the paper (PRISMA-style), from the build's own files.

Every number is read off the data-creation outputs, so re-running after a rebuild or a
review keeps the chart true:

    corpus_union_report.json (stage 10) · the 03/04 search labels (P.LLM_LABELS) ·
    version_linking_report.csv (stage 11) · the corpus's source__, work__ and pub__ columns

Writes to output/figures/data_creation/:
    corpus_flow.drawio            EDITABLE (diagrams.net, or VS Code "Draw.io Integration")
    corpus_flow.pdf / .svg / .png the same layout rendered in the project style (D55)
    corpus_flow_counts.json       every number on the chart

    PYTHONPATH=src python src/data_check/corpus_flow/corpus_flow_chart.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from utils import shared_paths as P  # noqa: E402
from utils import shared_style as ST  # noqa: E402

OUT = P.ROOT / "output" / "figures" / "data_creation"
WINDOW = (2013, 2025)


# =============================================================================
# COUNTS
# =============================================================================
def counts() -> dict:
    union = json.loads((P.CORPUS_BUILD / "corpus_union_report.json").read_text())
    from utils.data_creation_corpus_union import read_llm_labels
    labels = read_llm_labels(P.LLM_LABEL_FILES)
    pairs = pd.read_csv(P.CORPUS_BUILD / "version_linking_report.csv")
    pairs = dict(zip(pairs["metric"], pairs["value"]))
    c = pd.read_parquet(P.SHOWCASE_PLUS, columns=[
        "id", "year", "source__showcase", "source__search_llm", "work__id", "work__is_canonical",
        "work__version_role", "pub__exclusion", "pub__record_class"])
    showcase = c["source__showcase"].fillna(False).astype(bool)
    search = c["source__search_llm"].fillna(False).astype(bool)
    canon = c[c["work__is_canonical"]].set_index("id")
    lo, hi = WINDOW
    in_window = canon["year"].between(lo, hi)
    status = canon["pub__exclusion"].replace("", "publication")
    win = status[in_window].value_counts()
    # versions folded into the counted papers
    c["work_status"] = c["work__id"].map(status)
    c["work_in_window"] = c["work__id"].map(in_window)
    folded = c[~c["work__is_canonical"] & c["work_status"].eq("publication") & c["work_in_window"]]
    multi = canon.index.isin(c.loc[~c["work__is_canonical"], "work__id"])

    def rule(prefix, status="accepted"):
        return int(sum(v for k, v in pairs.items()
                       if k.startswith(f"pairs {prefix}") and k.endswith(f" {status}")))

    return {
        "showcase_list_rows": union["showcase list rows"],
        "showcase_unmatched": union["showcase rows unmatched"],
        "showcase_records": int(showcase.sum()),
        "search_candidates": len(labels),
        "llm_unanimous": int(labels["n_true_votes"].eq(3).sum()),
        "llm_not_unanimous": int(labels["n_true_votes"].lt(3).sum()),
        "union_records": union["records from the union"],
        "both_sources": int((showcase & search).sum()),
        "showcase_only": int((showcase & ~search).sum()),
        "search_only": int((~showcase & search).sum()),
        "version_outward": union["round 1 outward"] + union.get("round 2 outward", 0) + union.get("round 3 outward", 0),
        "version_inward": union["round 1 inward"] + union.get("round 2 inward", 0) + union.get("round 3 inward", 0),
        "records": len(c),
        "works": len(canon),
        "multi_version_works": int(multi.sum()),
        "pairs_d1": rule("D1_"),
        "pairs_d2": rule("D2_"),
        "pairs_d3_exact": rule("D3_title_exact"),
        "pairs_d3_fuzzy": rule("D3_title_fuzzy"),
        "pairs_review_accepted": rule("", "accepted_by_review"),
        "pairs_review_rejected": rule("", "rejected_by_review"),
        "pairs_borderline": int(pairs.get("borderline pairs left separate", 0)),
        "works_in_window": int(in_window.sum()),
        "works_outside_window": int((~in_window).sum()),
        "preprint_only": int(win.get("preprint_only", 0)),
        "abstract_only": int(win.get("conference_abstract", 0)),
        "corrections": int(win.get("correction_notice", 0)),
        "retracted": int(win.get("retracted", 0)),
        "retraction_notices": int(win.get("retraction_notice", 0)),
        "non_research": int(win.get("non_research", 0)),
        "papers": int(win.get("publication", 0)),
        "folded_preprints": int(folded["work__version_role"].eq("preprint").sum()),
        "folded_abstracts": int(folded["work__version_role"].eq("conference_abstract").sum()),
        "folded_duplicates": int(folded["work__version_role"].eq("other_version").sum()),
    }


# =============================================================================
# LAYOUT — one spec, two renderers (draw.io and matplotlib). Units: draw.io pixels.
# =============================================================================
@dataclass
class Box:
    key: str
    x: float
    y: float
    w: float
    h: float
    title: str
    lines: list = field(default_factory=list)
    kind: str = "process"          # process | source | exclude | note | final | soft


@dataclass
class Edge:
    a: str
    b: str
    side: str = "down"             # down: bottom -> top · right: right -> left · merge: to a lower box


W, H = 1300, 1300
MAIN_X, MAIN_W = 20, 840
SIDE_X, SIDE_W = 900, 380


def n(x) -> str:
    return f"{x:,}"


def layout(k: dict) -> tuple[list[Box], list[Edge]]:
    lo, hi = WINDOW
    boxes = [
        Box("s00", 20, 20, 400, 125, "Stage 00 · UK Biobank Showcase",
            [f"Publication list: {n(k['showcase_list_rows'])} entries",
             "Matched to Dimensions by PMID, then DOI",
             f"{n(k['showcase_records'])} records ({n(k['showcase_unmatched'])} entries unmatched)"], "source"),
        Box("s03", 460, 20, 400, 125, "Stage 03 · Dimensions full-text search",
            ["11 UK Biobank name variants", f"Published {lo}–{hi}; abstract required",
             f"{n(k['search_candidates'])} candidate records"], "source"),
        Box("s04", 460, 185, 400, 125, "Stage 04 · LLM screening (title + abstract)",
            ["Qwen2.5-7B · Llama-3-8B · Mistral-7B", "Kept: all three models agree on UK Biobank use",
             f"{n(k['llm_unanimous'])} records"], "process"),
        Box("x04", SIDE_X, 205, SIDE_W, 85, "Excluded",
            [f"Fewer than 3 of 3 votes: {n(k['llm_not_unanimous'])}"], "exclude"),
        Box("s10", MAIN_X, 350, MAIN_W, 100, "Stage 10 · Union of both sources",
            [f"{n(k['union_records'])} records: both sources {n(k['both_sources'])} · Showcase only "
             f"{n(k['showcase_only'])} · search only {n(k['search_only'])}"], "process"),
        Box("s10b", MAIN_X, 490, MAIN_W, 100, "Stage 10 · Version links followed (Dimensions)",
            [f"+{n(k['version_outward'])} published versions of preprints · +{n(k['version_inward'])} preprints of corpus papers",
             f"{n(k['records'])} records — nothing merged or dropped"], "process"),
        Box("s01", MAIN_X, 630, MAIN_W, 80, "Stages 01, 05–07, 09 · Endpoint enrichment",
            ["Patents, trials, policy documents, grants, datasets, Altmetric, citations; no records added or removed"], "soft"),
        Box("s11", MAIN_X, 750, MAIN_W, 100, "Stage 11 · Version linking into works",
            [f"{n(k['records'])} records grouped into {n(k['works'])} works ({n(k['multi_version_works'])} with more than one version)"], "process"),
        Box("x11", SIDE_X, 710, SIDE_W, 180, "Linking rules (accepted pairs)",
            [f"D1 shared identifier: {n(k['pairs_d1'])}", f"D2 Dimensions version link: {n(k['pairs_d2'])}",
             f"D3 title + authors: {n(k['pairs_d3_exact'])} exact · {n(k['pairs_d3_fuzzy'])} fuzzy",
             f"Manual review: {n(k['pairs_review_accepted'])} accepted · {n(k['pairs_review_rejected'])} rejected",
             f"Borderline, not yet reviewed: {n(k['pairs_borderline'])}"], "note"),
        Box("win", MAIN_X, 890, MAIN_W, 80, f"Analysis window {lo}–{hi}",
            [f"{n(k['works_in_window'])} works"], "process"),
        Box("xwin", SIDE_X, 900, SIDE_W, 60, "Excluded",
            [f"Dated outside {lo}–{hi}: {n(k['works_outside_window'])}"], "exclude"),
        Box("s12", MAIN_X, 1010, MAIN_W, 100, "Stage 12 · Peer-reviewed publications",
            ["Rule applied per work; retraction status from Retraction Watch and titles",
             "The corpus keeps every record; the filter is applied when analyses read it"], "process"),
        Box("x12", SIDE_X, 985, SIDE_W, 160, "Excluded works",
            [f"Conference abstract only: {n(k['abstract_only'])}", f"Correction notices: {n(k['corrections'])}",
             f"News items (reviewed): {n(k['non_research'])}",
             f"Retracted: {n(k['retracted'])} (+{n(k['retraction_notices'])} retraction notice)",
             f"Preprint only: {n(k['preprint_only'])} (analysed separately)"], "exclude"),
        Box("fin", MAIN_X, 1150, MAIN_W, 130, f"UK Biobank papers, {lo}–{hi}: {n(k['papers'])}",
            [f"Carrying {n(k['folded_preprints'] + k['folded_abstracts'] + k['folded_duplicates'])} merged versions: "
             f"{n(k['folded_preprints'])} preprints · {n(k['folded_abstracts'])} abstracts · "
             f"{n(k['folded_duplicates'])} duplicate records",
             "Their endpoint links and distinct citing publications count towards the paper"], "final"),
    ]
    edges = [Edge("s03", "s04"), Edge("s04", "x04", "right"), Edge("s00", "s10", "merge"),
             Edge("s04", "s10", "merge"), Edge("s10", "s10b"), Edge("s10b", "s01"), Edge("s01", "s11"),
             Edge("s11", "x11", "right"), Edge("s11", "win"), Edge("win", "xwin", "right"),
             Edge("win", "s12"), Edge("s12", "x12", "right"), Edge("s12", "fin")]
    return boxes, edges


STYLE = {   # fill, text colour, border dash
    "source": (ST.palette("cream"), "#000000", False),
    "process": ("#FFFFFF", "#000000", False),
    "soft": ("#FFFFFF", ST.neutral("muted"), True),
    "exclude": (ST.neutral("light"), "#000000", False),
    "note": (ST.palette("light_red"), "#000000", False),
    "final": (ST.palette("navy"), "#FFFFFF", False),
}
TITLE_PT, BODY_PT = 16, 14


# =============================================================================
# DRAW.IO
# =============================================================================
def drawio(boxes: list[Box], edges: list[Edge]) -> str:
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for b in boxes:
        fill, font, dashed = STYLE[b.kind]
        html = f"<b>{escape(b.title)}</b>" + "".join(f"<br>{escape(line)}" for line in b.lines)
        style = (f"rounded=0;whiteSpace=wrap;html=1;align=left;verticalAlign=middle;spacingLeft=10;"
                 f"fillColor={fill};strokeColor=#000000;fontColor={font};fontFamily=Helvetica;"
                 f"fontSize={BODY_PT};" + ("dashed=1;" if dashed else ""))
        cells.append(f'<mxCell id="{b.key}" value="{escape(html, quote=True)}" style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{b.x}" y="{b.y}" width="{b.w}" height="{b.h}" as="geometry"/></mxCell>')
    for i, e in enumerate(edges):
        if e.side == "right":
            ports = "exitX=1;exitY=0.5;entryX=0;entryY=0.5;"
        else:
            ports = "exitX=0.5;exitY=1;entryY=0;" + (_entry_x(boxes, e) if e.side == "merge" else "entryX=0.5;")
        style = (f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;"
                 f"strokeColor=#000000;strokeWidth=1.5;{ports}")
        cells.append(f'<mxCell id="e{i}" style="{style}" edge="1" parent="1" source="{e.a}" target="{e.b}">'
                     f'<mxGeometry relative="1" as="geometry"/></mxCell>')
    model = "".join(cells)
    return ('<mxfile host="corpus_flow_chart.py"><diagram id="corpus_flow" name="Corpus construction">'
            f'<mxGraphModel dx="{W}" dy="{H}" grid="1" gridSize="10" guides="1" page="1" pageScale="1" '
            f'pageWidth="{W}" pageHeight="{H}" math="0" shadow="0"><root>{model}</root></mxGraphModel>'
            '</diagram></mxfile>\n')


def _entry_x(boxes, e) -> str:
    a = next(b for b in boxes if b.key == e.a)
    t = next(b for b in boxes if b.key == e.b)
    return f"entryX={((a.x + a.w / 2) - t.x) / t.w:.4f};"


# =============================================================================
# MATPLOTLIB (the same layout, project style)
# =============================================================================
def render(boxes: list[Box], edges: list[Edge], stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    ST.apply_typography()
    plt.rcParams["svg.fonttype"] = "none"          # text stays editable text in the SVG
    plt.rcParams["pdf.fonttype"] = 42
    fig = plt.figure(figsize=ST.figsize(H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    scale = fig.get_size_inches()[0] * 72 / W     # points per draw.io pixel
    by = {b.key: b for b in boxes}
    for b in boxes:
        fill, font, dashed = STYLE[b.kind]
        ax.add_patch(Rectangle((b.x, b.y), b.w, b.h, facecolor=fill, edgecolor="black",
                               linewidth=ST.stroke("edge") if hasattr(ST, "stroke") else 1.2,
                               linestyle=(0, (4, 3)) if dashed else "solid", zorder=2))
        rows = [(b.title, TITLE_PT, "bold")] + [(line, BODY_PT, "normal") for line in b.lines]
        step = [size * 1.35 / scale for _, size, _ in rows]
        y = b.y + (b.h - sum(step)) / 2
        for (text, size, weight), dy in zip(rows, step):
            ax.text(b.x + 10, y + dy / 2, text, fontsize=size, fontweight=weight, color=font,
                    va="center", ha="left", zorder=3)
            y += dy
    for e in edges:
        a, t = by[e.a], by[e.b]
        if e.side == "right":
            start, end = (a.x + a.w, a.y + a.h / 2), (t.x, t.y + t.h / 2)
            if abs(start[1] - end[1]) > 1:
                end = (t.x, start[1]) if t.y <= start[1] <= t.y + t.h else end
        elif e.side == "merge":
            start, end = (a.x + a.w / 2, a.y + a.h), (a.x + a.w / 2, t.y)
        else:
            start, end = (a.x + a.w / 2, a.y + a.h), (a.x + a.w / 2, t.y)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18,
                                     linewidth=1.5, color="black", zorder=1, shrinkA=0, shrinkB=0))
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=ST.PNG_DPI if suffix == "png" else None)
    plt.close(fig)


def main() -> int:
    k = counts()
    boxes, edges = layout(k)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "corpus_flow.drawio").write_text(drawio(boxes, edges), encoding="utf-8")
    (OUT / "corpus_flow_counts.json").write_text(json.dumps(k, indent=2) + "\n")
    render(boxes, edges, OUT / "corpus_flow")
    for key, value in k.items():
        print(f"  {key}: {value:,}")
    print(f"wrote {P.raw_path(OUT)}/corpus_flow.drawio (+ .pdf .svg .png, counts json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
