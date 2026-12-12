"""Plot HM450 probes associated with GENCODE gene symbols on hg38."""

import argparse
from itertools import count
from pathlib import Path
import re

from dragon_brca import paths
from dragon_brca.resources import set_thread_limits

set_thread_limits()

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import polars as pl


ISLAND_COLOR = "#86aec8"
TRACK_COLOR = "#646464"
TRACK_WIDTH = 0.8
START_COLOR = "#2c2c2c"
# Marker, color, fill, and diameter in points, in legend order.
PROBE_LABELS = ("Promoter probe", "Other gene promoter", "Unassigned probe")
PROBE_STYLES = {
    "current": (("o", "#17695f", True, 4.95), ("o", "#777777", True, 3.2)),
    "contrast": (("o", "#0072b2", True, 5.2), ("D", "#d55e00", False, 4.8), ("o", "#727b80", False, 3.2)),
    "emphasis": (("o", "#009e73", True, 5.2), ("s", "#cc79a7", False, 4.4), (".", "#737373", True, 5.0)),
}
TRIANGLES = {"+": (3, 0, -90), "-": (3, 0, 90), None: (3, 0, 0)}


def transcript_starts(
    annotations: pl.DataFrame, gene: str, selected_transcripts: set[str] | None = None,
) -> tuple[str | None, list[int]]:
    transcripts = (
        annotations.filter(pl.col("geneNames") == gene)
        .select("CpG_beg", "transcriptIDs", "distToTSS")
        .drop_nulls()
    )

    # Each probe gives one possible TSS per strand. Probes for the same
    # transcript must agree on both its strand and its start coordinate.
    candidates: dict[str, set[tuple[str, int]]] = {}
    for position, transcript, distance in transcripts.iter_rows():
        possibilities = {("+", position - distance), ("-", position + distance)}
        if transcript in candidates:
            candidates[transcript].intersection_update(possibilities)
        else:
            candidates[transcript] = possibilities

    supported_strands = {
        strand
        for possibilities in candidates.values()
        if len(possibilities) == 1
        for strand, _ in possibilities
    }
    strand = supported_strands.pop() if len(supported_strands) == 1 else None

    starts = set()
    for transcript, possibilities in candidates.items():
        if selected_transcripts is not None and transcript not in selected_transcripts:
            continue
        positions = {
            position for direction, position in possibilities if strand is None or direction == strand
        }
        if len(positions) == 1:
            starts.update(positions)

    return strand, sorted(starts)


def marker_levels(positions: list[int], minimum_gap: float) -> list[int]:
    """Use the track first, then alternate sides for nearby markers."""
    occupied: dict[int, list[int]] = {}
    levels = []
    for position in positions:
        for step in count():
            level = (step + 1) // 2
            if step % 2 == 0:
                level = -level

            neighbors = occupied.setdefault(level, [])
            if all(abs(position - neighbor) >= minimum_gap for neighbor in neighbors):
                neighbors.append(position)
                levels.append(level)
                break

    return levels


def plot_locus(gene: str, probes: pl.DataFrame, output: Path, marker_style: str) -> str | None:
    chromosome = probes["CpG_chrm"][0]
    annotations = probes.explode(["geneNames", "transcriptIDs", "distToTSS"])
    strand, starts = transcript_starts(annotations, gene)
    triangle = TRIANGLES[strand]

    islands = []
    for annotation in probes["CGI"].drop_nulls().unique():
        _, island_chromosome, interval = annotation.split(":")
        if island_chromosome == chromosome:
            begin, end = map(int, interval.split("-"))
            islands.append((begin, end))

    probe_positions = probes["CpG_beg"].to_list()
    # Match the notebook's assignment across all annotated genes for each probe.
    assignments = (
        annotations.filter(pl.col("distToTSS").is_between(-1500, 0, closed="none"))
        .sort(["probeID", "distToTSS", "geneNames"], descending=[False, True, False])
        .unique("probeID", keep="first", maintain_order=True)
    )
    assigned_genes = dict(assignments.select("probeID", "geneNames").iter_rows())
    combine_other_probes = marker_style == "current"
    labels = ("Promoter probe", "Other probe") if combine_other_probes else PROBE_LABELS
    probe_groups: dict[str, list[int]] = {label: [] for label in labels}
    for index, probe_id in enumerate(probes["probeID"]):
        assigned_gene = assigned_genes.get(probe_id)
        if assigned_gene == gene:
            probe_groups["Promoter probe"].append(index)
        elif combine_other_probes:
            probe_groups["Other probe"].append(index)
        elif assigned_gene is None:
            probe_groups["Unassigned probe"].append(index)
        else:
            probe_groups["Other gene promoter"].append(index)

    # Show only the other transcript starts that actually win a probe.
    other_starts = set()
    for winners in assignments.filter(pl.col("geneNames") != gene).partition_by("geneNames"):
        other_gene = winners["geneNames"][0]
        other_strand, coordinates = transcript_starts(
            annotations, other_gene, set(winners["transcriptIDs"].drop_nulls()),
        )
        other_starts.update((position, other_strand) for position in coordinates)

    other_markers = sorted(other_starts, key=lambda marker: (marker[0], marker[1] or ""))
    other_positions = [position for position, _ in other_markers]
    positions = starts + other_positions + probe_positions
    bounds = positions + [coordinate for interval in islands for coordinate in interval]
    lower, upper = min(bounds), max(bounds)
    padding = max(100, (upper - lower) * 0.04)
    left, right = max(0, lower - padding), upper + padding

    # The track has a fixed physical width, so scale marker clearance to the locus span.
    levels = marker_levels(positions, minimum_gap=(right - left) * 0.01)
    start_levels = levels[: len(starts)]
    probe_offset = len(starts) + len(other_positions)
    other_levels = levels[len(starts) : probe_offset]
    probe_levels = levels[probe_offset:]
    level_limit = max(3, max(map(abs, levels), default=0) + 1)
    track_height = 2 * level_limit * 8 / 72
    track_bottom = 0.96
    figure_height = track_bottom + track_height + 0.37

    track_left, track_right = 0.063, 0.937
    fig = plt.figure(figsize=(10.1, figure_height), facecolor="white")
    fig.text(0.5, 1 - 0.12 / figure_height, gene, ha="center", va="top", fontsize=13)
    ax = fig.add_axes((track_left, track_bottom / figure_height, track_right - track_left, track_height / figure_height))
    ax.set_xlim(left, right)
    ax.set_ylim(-level_limit, level_limit)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ticks = MaxNLocator(nbins=5, integer=True)
    first_tick, second_tick, *_ = ticks.tick_values(left, right)
    step_mb = f"{(second_tick - first_tick) / 1e6:.6f}".rstrip("0")
    decimals = len(step_mb.partition(".")[2])
    ax.xaxis.set_major_locator(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e6:.{decimals}f}"))
    ax.tick_params(axis="x", length=3, width=0.55, pad=3, colors=TRACK_COLOR, labelsize=9)
    axis_label = f"{chromosome} position (Mb, hg38)"
    if strand is None:
        axis_label += " · Strand unresolved"
    ax.set_xlabel(axis_label, labelpad=2, color=TRACK_COLOR, fontsize=9)

    if strand is None:
        ax.hlines(0, left, right, color=TRACK_COLOR, linewidth=TRACK_WIDTH, zorder=0)
    else:
        tip, tail = (right, left) if strand == "+" else (left, right)
        ax.annotate(
            "", xy=(tip, 0), xytext=(tail, 0), annotation_clip=False, zorder=0,
            arrowprops={
                "arrowstyle": "->",
                "color": TRACK_COLOR,
                "lw": TRACK_WIDTH,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )

    island_color = "#c2c2c2" if marker_style == "emphasis" else ISLAND_COLOR
    for begin, end in islands:
        ax.hlines(0, begin, end, color=island_color, linewidth=4.2, zorder=1)

    probe_key = []
    for label, style in zip(labels, PROBE_STYLES[marker_style], strict=True):
        marker, color, filled, size = style
        indices = probe_groups[label]
        x = [probe_positions[index] for index in indices]
        y = [probe_levels[index] for index in indices]
        face = color if filled else "none"
        edge_width = 0 if filled else 0.9

        ax.vlines(x, 0, y, colors=color, linewidth=0.5, alpha=0.58, zorder=2)
        ax.scatter(x, y, s=size ** 2, marker=marker, facecolors=face,
                   edgecolors=color, linewidths=edge_width, zorder=3)
        probe_key.append(
            Line2D([], [], marker=marker, linestyle="none", markerfacecolor=face, markeredgecolor=color,
                   markeredgewidth=edge_width, markersize=size, label=label)
        )
    ax.vlines(starts, 0, start_levels, colors=START_COLOR, linewidth=0.5, alpha=0.58, zorder=2)
    ax.scatter(starts, start_levels, s=59, marker=triangle, color=START_COLOR, linewidths=0, zorder=4)
    ax.vlines(other_positions, 0, other_levels, colors=START_COLOR, linewidth=0.5, alpha=0.58, zorder=2)
    for (position, direction), level in zip(other_markers, other_levels, strict=True):
        ax.scatter(position, level, s=59, marker=TRIANGLES[direction], facecolors="none",
                   edgecolors=START_COLOR, linewidths=0.9, zorder=4)

    track_key = [
        Line2D([], [], marker=triangle, linestyle="none", color=START_COLOR, markersize=7,
               markeredgewidth=0, label="Transcript start"),
        Line2D([], [], marker=TRIANGLES["-"], linestyle="none", markerfacecolor="none",
               markeredgecolor=START_COLOR, markersize=7, markeredgewidth=0.9, label="Other gene start"),
        Line2D([], [], color=island_color, linewidth=4.2, solid_capstyle="butt", label="CpG island"),
        *probe_key,
    ]
    legend_style = {
        "loc": "lower center",
        "frameon": True,
        "fancybox": False,
        "framealpha": 1,
        "facecolor": "white",
        "edgecolor": "#bfbfbf",
        "handlelength": 1,
        "handletextpad": 0.5,
        "columnspacing": 1.25,
        "borderaxespad": 0,
        "borderpad": 0.55,
        "labelspacing": 0.30,
        "fontsize": 9,
    }
    track_legend = fig.legend(
        handles=track_key,
        ncol=len(track_key),
        bbox_to_anchor=(0.5, 0.15 / figure_height),
        **legend_style,
    )
    track_legend.get_frame().set_linewidth(0.65)

    fig.savefig(output, dpi=200)
    plt.close(fig)
    return strand


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("genes", nargs="+", metavar="GENE", help="GENCODE gene symbols, e.g. FOXA1 JUNB")
    parser.add_argument("--marker-style", choices=PROBE_STYLES, default="current",
                        help="probe marker scheme (default: current)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=paths.REPO_ROOT / "artifacts",
        help="directory for the PNG figures (default: artifacts/)",
    )
    args = parser.parse_args()

    manifest = paths.parquet_path("probe_annotation")
    if not manifest.is_file():
        parser.error(
            "Missing probe_annotation.parquet. "
            "Run uv run python -m dragon_brca.download probe_annotation"
        )

    genes = list(dict.fromkeys(args.genes))
    annotation = (
        pl.scan_parquet(manifest)
        .filter(pl.any_horizontal(pl.col("genesUniq").list.contains(gene) for gene in genes))
        .select(
            "probeID", "CpG_chrm", "CpG_beg", "genesUniq", "geneNames", "transcriptIDs", "distToTSS",
            "CGI",
        )
        .drop_nulls(["CpG_chrm", "CpG_beg"])
        .sort("CpG_chrm", "CpG_beg")
        .collect()
    )

    missing = []
    for gene in genes:
        probes = annotation.filter(pl.col("genesUniq").list.contains(gene))
        if probes.is_empty():
            missing.append(gene)
            continue

        loci = probes.partition_by("CpG_chrm")
        filename_gene = re.sub(r"[^a-z0-9_.-]", "_", gene.lower())
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for locus in loci:
            chromosome = locus["CpG_chrm"][0]
            suffix = f"-{chromosome}" if len(loci) > 1 else ""
            style_suffix = "" if args.marker_style == "current" else f"-{args.marker_style}"
            output = args.output_dir / f"{filename_gene}{suffix}-layout{style_suffix}.png"
            strand = plot_locus(gene, locus, output, args.marker_style)
            strand_label = f"{strand} strand" if strand else "strand unresolved"
            print(f"{gene} {chromosome} ({strand_label}, probe count {locus.height}): {output}")

    if missing:
        parser.error(f"No mapped probes in the manifest for {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
