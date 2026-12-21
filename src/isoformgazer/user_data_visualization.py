"""
User Data Visualization Module

Generates Plotly figures for user-uploaded data:

* ``create_user_data_structure_plot``: transcripts (chained exons blocks) of the
  selected gene plus its splice junctions represented like the built-in data. 
  Junctions come from the short-read GTF when one was uploaded, otherwise they 
  are imputed from the long-read transcripts)
* ``create_user_data_clustergram``: clustered heatmap of isoform expression
  (long-read) or junction PSI (short-read).

NOTE: All data access goes through ``user_data_processing.UserDataset``.
"""

from typing import Dict, Iterable, List, Optional, Tuple

import math
import numpy as np
import pandas as pd
import plotly.graph_objs as go

from data_utils import apply_distance_preprocessing, get_plotly_colorscale
from isoform_utils import create_empty_isoform_message
from junction_utils import apply_colorscale_to_clustergram, create_empty_clustergram_message
from gencode_reference import GENCODE_SOURCE
from user_data_processing import LONGREAD, SHORTREAD, UserDataset

INTRON_COLOR = '#85929E'
JUNCTION_COLOR = '#85929E'
# Junctions of the GTF that the short-read data did not capture (no reads in any sample)
UNDETECTED_JUNCTION_COLOR = '#DDE1E4'
# GENCODE transcripts merged into an upload (no expression data), grey as in the built-in data
GENCODE_TRANSCRIPT_COLOR = '#808080'

# Every junction gets its own labelled row (as in the built-in data). Only beyond this many junctions
# do they start sharing rows, in which case the IDs remain available in the hover text.
MAX_JUNCTION_ROWS = 20000
# Colour-scale colours are quantized to this many steps so that elements sharing a colour share a trace
COLOR_BINS = 24

# Right-hand labels and colourbars are positioned in pixels so that their spacing never depends on
# the width of the plot or on how long the user's transcript / junction names are
LABEL_FONT_SIZE = 12
# Vertical space per transcript / junction row in the structure plot at its default height: enough
# for a full-size label with a little air, and for an exon box that is easy to hit with the mouse.
STRUCTURE_ROW_PX = 18
STRUCTURE_FIXED_PX = 150       # title, x axis and margins
STRUCTURE_MIN_HEIGHT = 600
# Same idea for the clustergrams (the fixed part holds the title, column dendrogram and sample labels)
CLUSTERGRAM_ROW_PX = 18
CLUSTERGRAM_FIXED_PX = 330
CLUSTERGRAM_MIN_HEIGHT = 750
CLUSTERGRAM_DENDROGRAM_PX = 90
MIN_LABEL_FONT_SIZE = 7
LABEL_GAP_PX = 10          # plot edge -> label
COLORBAR_GAP_PX = 6        # widest label -> colourbar
COLORBAR_THICKNESS_PX = 20
COLORBAR_TICK_GAP_PX = 6   # colourbar -> its tick labels
COLORBAR_TITLE_FONT_SIZE = 14
COLORBAR_TICK_FONT_SIZE = 10
CLUSTERGRAM_LABEL_FONT_SIZE = 11
# Clustergram row labels sit right next to the heatmap; the colourbar follows the widest label
CLUSTERGRAM_LABEL_OFFSET_PX = 4    # heatmap edge -> row label
CLUSTERGRAM_COLORBAR_GAP_PX = 14   # widest row label -> colourbar (plus the bar's own padding)
CLUSTERGRAM_COLORBAR_PAD_PX = 4    # padding on both sides of the bar: keeps it off the figure's edge
MAX_CLUSTERGRAM_LABEL_CHARS = 60
# The sample dendrogram adds one trace per sample; beyond this many columns the heatmap is drawn
# unclustered (grouped by tissue / cell line) to keep the browser responsive
MAX_CLUSTERED_COLUMNS = 600


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def _parse_color(color: str) -> Tuple[float, float, float]:
    color = str(color).strip()
    if color.startswith('#'):
        hex_value = color[1:]
        if len(hex_value) == 3:
            hex_value = ''.join(ch * 2 for ch in hex_value)
        return tuple(int(hex_value[i:i + 2], 16) for i in (0, 2, 4))
    if color.startswith('rgb'):
        parts = color[color.index('(') + 1:color.rindex(')')].split(',')
        return tuple(float(p) for p in parts[:3])
    raise ValueError(f"Unsupported colour: {color}")


def _colorscale_stops(colorscale_name: str) -> List[Tuple[float, Tuple[float, float, float]]]:
    """Resolve an Isoform Gazer colourscale name into ``[(position, (r, g, b)), ...]``."""
    try:
        spec = get_plotly_colorscale(colorscale_name)
        if isinstance(spec, str):
            import plotly.colors
            spec = plotly.colors.get_colorscale(spec)
        return [(float(position), _parse_color(color)) for position, color in spec]
    except Exception:
        return [(0.0, (68, 1, 84)), (0.5, (33, 145, 140)), (1.0, (253, 231, 37))]


def _sample_color(stops: List[Tuple[float, Tuple[float, float, float]]], fraction: float) -> str:
    fraction = min(1.0, max(0.0, float(fraction)))
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        if fraction <= p1:
            weight = 0.0 if p1 == p0 else (fraction - p0) / (p1 - p0)
            rgb = [c0[i] + (c1[i] - c0[i]) * weight for i in range(3)]
            return 'rgb({:.0f},{:.0f},{:.0f})'.format(*rgb)
    return 'rgb({:.0f},{:.0f},{:.0f})'.format(*stops[-1][1])


def _plotly_colorscale(stops) -> List[List]:
    return [[position, 'rgb({:.0f},{:.0f},{:.0f})'.format(*rgb)] for position, rgb in stops]


def _quantize(fraction: float) -> float:
    return round(float(fraction) * COLOR_BINS) / COLOR_BINS


def _text_width_px(n_characters: int, font_size: int = 12) -> int:
    """Estimated rendered width of a label (transcript / junction IDs: digits, hex and capitals)."""
    return int(round(n_characters * font_size * 0.58))


# Approximate glyph widths (in em) of Plotly's default font, by character class
_NARROW_CHARACTERS = set(" .,:;'|!il")
_MEDIUM_CHARACTERS = set("()[]{}-/\\_ftjr")


def _label_width_px(text: str, font_size: int = 12) -> int:
    """
    Estimated rendered width of one label, from the characters it is made of.

    Closer than a flat per-character width for IDs that mix capitals, digits, hex and punctuation
    (e.g. ``GENE::ENST00000398493.5``), which is what lets the colourbar sit near the labels.
    """
    width = 0.0
    for character in str(text):
        if character in _NARROW_CHARACTERS:
            width += 0.28
        elif character in _MEDIUM_CHARACTERS:
            width += 0.40
        elif character.isupper():
            width += 0.66
        elif character.isdigit():
            width += 0.575
        else:
            width += 0.59
    return int(np.ceil(width * font_size))


def _clustergram_colorbar(row_labels: Iterable, title_text: str, cmin: float, cmax: float) -> Tuple[Dict, int]:
    """
    Colourbar placement for a clustergram whose row labels are on the right of the heatmap.

    Returns ``(colorbar properties, right margin in px)``. The bar is pinned to the right edge of the
    figure (so it can never leave the frame) and the right margin reserves exactly the row labels, a
    small gap and the bar with its tick labels / title, so the bar ends up just past the widest label.
    """
    label_px = max((_label_width_px(label, CLUSTERGRAM_LABEL_FONT_SIZE) for label in row_labels), default=0)
    tick_characters = max(len(f'{value:.3g}') for value in (cmin, cmax)) + 1  # +1: Plotly's own rounding
    ticks_px = COLORBAR_TICK_GAP_PX + _text_width_px(tick_characters, COLORBAR_TICK_FONT_SIZE)
    # the title starts at the bar's left edge and Plotly makes room for whichever is wider
    title_px = max((_label_width_px(line, COLORBAR_TITLE_FONT_SIZE) for line in str(title_text).split('<br>')),
                   default=0)
    bar_px = max(COLORBAR_THICKNESS_PX + ticks_px, title_px) + 2 * CLUSTERGRAM_COLORBAR_PAD_PX
    colorbar = dict(
        title=dict(text=title_text, font=dict(size=COLORBAR_TITLE_FONT_SIZE)),
        thickness=COLORBAR_THICKNESS_PX, tickfont=dict(size=COLORBAR_TICK_FONT_SIZE),
        xref='container', x=1.0, xanchor='right', xpad=CLUSTERGRAM_COLORBAR_PAD_PX,
    )
    return colorbar, int(CLUSTERGRAM_LABEL_OFFSET_PX + label_px + CLUSTERGRAM_COLORBAR_GAP_PX + bar_px)


def _row_labels_as_text_trace(fig: go.Figure, heatmap_trace, positions: Iterable, labels: Iterable) -> None:
    """
    Draw a heatmap's row labels as one text trace on its right-hand side instead of as axis ticks.
    """
    positions, labels = list(positions), [str(label) for label in labels]
    x_id = heatmap_trace.xaxis or 'x'
    y_id = heatmap_trace.yaxis or 'y'
    y_axis = dict(showticklabels=False, ticks='')
    # Pin the y axis to the heatmap's own extent. Left to autorange, the text trace adds padding
    # above and below the heatmap, which detaches the sample dendrogram from it.
    n_rows = len(heatmap_trace.z) if heatmap_trace.z is not None else 0
    y_values = list(heatmap_trace.y) if heatmap_trace.y is not None else []
    if n_rows and y_values and all(isinstance(value, (int, float, np.integer, np.floating)) for value in y_values):
        half_step = abs(float(y_values[1]) - float(y_values[0])) / 2.0 if len(y_values) > 1 else 0.5
        y_axis.update(range=[float(min(y_values)) - half_step, float(max(y_values)) + half_step], autorange=False)
    elif n_rows:
        # category axis (unclustered heatmap): first row on top
        y_axis.update(range=[n_rows - 0.5, -0.5], autorange=False)
    fig.update_layout({
        'yaxis' + y_id[1:]: y_axis,
        'xaxis99': dict(overlaying=x_id, range=[0, 1], fixedrange=True, visible=False),
    })
    if not labels:
        return
    fig.add_trace(go.Scatter(
        x=[1.0] * len(labels), y=positions, xaxis='x99', yaxis=y_id,
        mode='text', text=labels, textposition='middle right',
        textfont=dict(size=CLUSTERGRAM_LABEL_FONT_SIZE),
        cliponaxis=False, hoverinfo='skip', showlegend=False, name='Row labels',
    ))
    fig.data = fig.data[:-2] + (fig.data[-1], fig.data[-2])  # keep the heatmap last


def _abundance_decimals(values: Iterable, minimum: int = 2, maximum: int = 6) -> int:
    """
    Decimals needed for a set of abundance values to stay distinguishable in the hover text.

    Default shows two decimals but more when values that differ (at three significant figures, which
    ignores floating point noise) would otherwise be rounded to the same text, e.g. average TPMs of
    0.014, 0.013 and 0.008 that would all read 0.01.
    """
    distinct = set()
    for value in values:
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            distinct.add(float(f'{value:.3g}'))
    for decimals in range(minimum, maximum + 1):
        if len({round(value, decimals) for value in distinct}) == len(distinct):
            return decimals
    return maximum


def _format_abundance(value: float, decimals: int = 2) -> str:
    """Format one abundance value with the plot-wide ``decimals`` (large values keep to 4 significant figures)."""
    if decimals > 2 and value:
        magnitude = int(np.floor(np.log10(abs(value))))
        decimals = min(decimals, max(2, 3 - magnitude))
    return f'{value:.{decimals}f}'


def _wrap_title(first_line: str, second_line: str) -> str:
    return f"{first_line}<br>{second_line}"


def _colorbar_position() -> Dict:
    """
    Placement that pins a colourbar to the right edge of the figure, with nothing to its right.

    ``xpad`` is padding on *both* sides of the bar, so using it to push the bar clear of the row
    labels mirrors the same gap onto the bar's right. Instead the bar is anchored to the container's 
    right edge with no padding at all (the space between the labels and the bar then comes from the 
    figure's right margin), so the bar and its tick labels end exactly at the edge of the plot.
    """
    return dict(xref='container', x=1.0, xanchor='right', xpad=0)


def _colorbar_right_space_px(title_text: str, cmin: float, cmax: float) -> int:
    """
    Space needed to the right of a colourbar, and nothing more.

    A vertical colourbar's title sits above the bar, starting at its left edge, and its tick labels
    sit to its right, so the margin has to cover whichever of the two sticks out further. Both are
    measured from the actual text, which is what keeps the right-hand padding at zero.
    """
    tick_characters = max(len(f'{value:.3g}') for value in (cmin, cmax)) + 1  # +1: Plotly's own rounding
    ticks_px = COLORBAR_TICK_GAP_PX + _text_width_px(tick_characters, COLORBAR_TICK_FONT_SIZE)

    # the title starts at the bar's left edge, so all of its extra width is to the right of the bar
    title_px = max((_label_width_px(line, COLORBAR_TITLE_FONT_SIZE) for line in str(title_text).split('<br>')),
                   default=0)
    title_overhang_px = max(0, title_px - COLORBAR_THICKNESS_PX) + 6

    return int(max(ticks_px, title_overhang_px))


def _abbreviate(label: str, max_length: int = 34) -> str:
    label = str(label)
    return label if len(label) <= max_length else label[:max_length - 1] + '…'


# ---------------------------------------------------------------------------
# Structure plot
# ---------------------------------------------------------------------------

def _pack_into_lanes(junctions: List[Dict], padding: int) -> List[int]:
    """Greedy interval packing: non-overlapping junctions share a lane. Returns a lane index per junction."""
    lane_ends: List[int] = []
    lanes = []
    for junction in junctions:  # sorted by start
        for lane, lane_end in enumerate(lane_ends):
            if junction['start'] > lane_end + padding:
                lane_ends[lane] = junction['end']
                lanes.append(lane)
                break
        else:
            lane_ends.append(junction['end'])
            lanes.append(len(lane_ends) - 1)
    return lanes


def select_structure_features(dataset: UserDataset,
                              gene: str,
                              transcript_row_ids: Optional[Iterable] = None,
                              junction_ids: Optional[Iterable] = None,
                              show_junctions: bool = True) -> Tuple[List[Dict], List[Dict]]:
    """
    Transcripts and junctions to draw for a gene after applying the master-table filters.

    ``transcript_row_ids`` are ``id`` values of the long-read isoform table and
    ``junction_ids`` are ``junction_id`` values of the junction table; empty /
    ``None`` means "no filter". The transcripts include the GENCODE transcripts the upload lacks.
    """
    modality = dataset.structure_modality(gene) or GENCODE_SOURCE
    transcripts = dataset.display_transcripts(gene)

    # 1. the isoform master table (long-read uploads) selects transcripts
    transcripts_filtered = False
    if transcript_row_ids and dataset.has_longread and modality != SHORTREAD:
        wanted = set()
        for row_id in transcript_row_ids:
            try:
                wanted.add(int(row_id))
            except (TypeError, ValueError):
                continue
        filtered = [t for t in transcripts if t['id'] in wanted]
        if filtered:
            transcripts_filtered = len(filtered) < len(transcripts)
            transcripts = filtered

    # 2. the junction master table (short-read uploads) selects junctions
    junctions = dataset.junctions(gene)
    junctions_filtered = False
    if junction_ids:
        wanted_junctions = {str(j) for j in junction_ids}
        filtered = [j for j in junctions if j['junction_id'] in wanted_junctions]
        if filtered:
            junctions_filtered = len(filtered) < len(junctions)
            junctions = filtered

    same_source = bool(junctions) and junctions[0]['source'] == modality
    link = 'transcripts' if same_source else 'matched_transcripts'   # junction -> IDs of the drawn transcripts

    # 3. junctions -> transcripts: with a junction subset and no transcript selection of its own (a
    #    short-read-only upload has no isoform table), keep only the transcripts those junctions map to.
    #    Junctions that map to no transcript at all (novel ones) leave the transcripts as they are.
    if junctions_filtered and not transcripts_filtered:
        mapped = set()
        for junction in junctions:
            mapped.update(junction.get(link) or [])
        narrowed = [t for t in transcripts if t['transcript_id'] in mapped]
        if narrowed:
            transcripts = narrowed

    if not show_junctions:
        return transcripts, []

    # 4. transcripts -> junctions: junctions imputed from the transcripts being drawn are hidden along
    #    with their transcripts (since a long-read-only upload has no junction table to do this). Novel
    #    junctions from a junction-level counts matrix belong to no transcript and stay, unless a
    #    transcript selection is active.
    if same_source:
        shown = {t['transcript_id'] for t in transcripts}
        junctions = [j for j in junctions
                     if shown.intersection(j['transcripts'])
                     or (not j.get('in_gtf', True) and not transcripts_filtered)]
    return transcripts, junctions


def _junction_rows(junctions: List[Dict], n_transcripts: int, span: int) -> Tuple[List[float], float, bool]:
    """
    Vertical offsets (above the transcripts) of the junctions and the total height of the junction block.

    Like the built-in data, every junction gets its own row. Only genes with more than
    ``MAX_JUNCTION_ROWS`` junctions fall back to packing non-overlapping junctions into shared rows,
    with the block limited to ~40% of the plot so the transcripts stay visible.
    Returns ``(offsets, block_height, one_row_per_junction)``.
    """
    if not junctions:
        return [], 0.0, True
    if len(junctions) <= MAX_JUNCTION_ROWS:
        return [float(i) for i in range(len(junctions))], float(len(junctions)), True
    lanes = _pack_into_lanes(junctions, int(span * 0.004))
    n_lanes = max(lanes) + 1
    step = min(1.0, max(8.0, 0.4 * n_transcripts) / n_lanes)
    return [lane * step for lane in lanes], n_lanes * step, False


def structure_plot_default_height(n_transcripts: int, junction_block: float) -> int:
    """
    Height (px) at which every row of a structure plot gets ``STRUCTURE_ROW_PX`` pixels.

    There is deliberately no upper limit: a gene with 1,600 transcripts gets a plot tall enough to
    read all 1,600 of them (the page scrolls) rather than one that squeezes them into a fixed
    height. Rounded up to a multiple of 50 so the height slider's marks are round numbers.
    """
    rows = n_transcripts + (1.5 + junction_block if junction_block else 0.7)
    height = STRUCTURE_FIXED_PX + STRUCTURE_ROW_PX * rows
    return int(max(STRUCTURE_MIN_HEIGHT, math.ceil(height / 50.0) * 50))


def user_structure_plot_height(dataset: UserDataset, gene: str, show_junctions: bool = True,
                               transcript_row_ids: Optional[Iterable] = None,
                               junction_ids: Optional[Iterable] = None) -> int:
    """Default height (px) of the structure plot for the rows it will actually show."""
    transcripts, junctions = select_structure_features(dataset, gene, transcript_row_ids, junction_ids,
                                                       show_junctions=show_junctions)
    if not transcripts:
        return STRUCTURE_MIN_HEIGHT
    span = max(1, max(t['end'] for t in transcripts) - min(t['start'] for t in transcripts))
    _, block_height, _ = _junction_rows(junctions, len(transcripts), span)
    return structure_plot_default_height(len(transcripts), block_height)


def structure_height_slider(default_height: int) -> Dict:
    """
    Range of the 'Plot Height' slider for a plot whose legible default height is ``default_height``.

    Eleven positions, as for the built-in data, but with a step that scales with the plot: about a
    tenth of the default per step, five steps below the default (never below ``STRUCTURE_MIN_HEIGHT``)
    and the rest above it. The default is always one of the positions. 
    
    Returns ``{'min', 'max', 'step', 'marks', 'value'}``.
    """
    default_height = int(max(STRUCTURE_MIN_HEIGHT, default_height))
    step = int(max(100, math.ceil(default_height * 0.1 / 50.0) * 50))
    below = int(min(5, (default_height - STRUCTURE_MIN_HEIGHT) // step))
    lowest = default_height - below * step
    positions = [lowest + i * step for i in range(11)]
    marks = {int(value): ((f'{value:,}' if value >= 10000 else str(value)) if i % 2 == 0 else '')
             for i, value in enumerate(positions)}
    return {'min': positions[0], 'max': positions[-1], 'step': step, 'marks': marks, 'value': default_height}


def clustergram_default_height(n_rows: int) -> int:
    """Height (px) of a clustergram that gives each of ``n_rows`` rows room for a legible label."""
    if n_rows <= 0:
        return CLUSTERGRAM_MIN_HEIGHT
    return int(max(CLUSTERGRAM_MIN_HEIGHT, math.ceil((CLUSTERGRAM_FIXED_PX + CLUSTERGRAM_ROW_PX * n_rows) / 50.0) * 50))


def _hover_points(start: float, end: float, n_points: int) -> List[float]:
    if n_points <= 1 or end <= start:
        return [(start + end) / 2.0]
    return [start + (end - start) * i / (n_points - 1) for i in range(n_points)]


def create_user_data_structure_plot(dataset: UserDataset,
                                    gene: Optional[str],
                                    plot_height: Optional[int] = None,
                                    exon_color: str = '#2E86C1',
                                    junction_color: str = JUNCTION_COLOR,
                                    show_junctions: bool = True,
                                    transcript_row_ids: Optional[Iterable] = None,
                                    junction_ids: Optional[Iterable] = None,
                                    color_by_abundance: bool = False,
                                    color_junctions_by_psi: bool = False,
                                    colorscale: str = 'Viridis',
                                    reference: Optional[Dict] = None,
                                    abundance_type: str = 'average',
                                    tissue_name: Optional[str] = None,
                                    individual_transcript_colors: Optional[Dict] = None,
                                    individual_junction_colors: Optional[Dict] = None) -> go.Figure:
    """
    Transcript structure plot (optionally with junctions) for user-uploaded data, styled and wired like
    the built-in Isoform Gazer structure plot:

    * junctions are thin grey rectangles, one row per junction, above the transcripts
    * hovering / clicking works anywhere on an exon or junction; the hover text starts with
      ``Isoform ID: ...`` / ``Junction ID: ...`` so the existing click-to-recolor popups work unchanged
    * colour priority, for transcripts and junctions alike: individually picked colour >
      abundance / average-PSI colour (when enabled) > the global exon / junction colour

    Args:
        dataset: the user's upload
        gene: gene to draw
        plot_height: figure height in px (``None`` = pick from the number of rows)
        exon_color / junction_color: global colours
        show_junctions: draw the junction rows above the transcripts
        transcript_row_ids / junction_ids: master-table filters (empty = all)
        color_by_abundance: colour transcripts by TPM (needs a counts matrix)
        abundance_type / tissue_name: ``'tissue'`` + a tissue / cell line of the upload colours by the
            average TPM in that tissue; anything else uses the average over all samples
        color_junctions_by_psi: colour junctions by average PSI (needs short-read counts)
        colorscale: Isoform Gazer colourscale name for the two options above
        reference: ``{'available': bool, 'junctions': {(start, end), ...}}`` from the Isoform Gazer /
            GENCODE reference, used to report whether a junction is annotated
        individual_transcript_colors: ``{transcript_id: colour}`` picked by clicking transcripts
        individual_junction_colors: ``{junction_id: colour}`` picked by clicking junctions
    """
    if dataset is None or dataset.is_empty:
        return create_empty_isoform_message("Upload structure data to view this plot")
    if not gene:
        return create_empty_isoform_message("Select a gene to view transcript structures")

    modality = dataset.structure_modality(gene)
    if modality is None and not dataset.display_transcripts(gene):
        return create_empty_isoform_message(
            f"Gene {gene} was not found in the uploaded GTF or in {dataset.reference_label}")

    transcripts, junctions = select_structure_features(
        dataset, gene, transcript_row_ids, junction_ids, show_junctions
    )
    if not transcripts:
        return create_empty_isoform_message(f"No transcripts to display for {gene}")

    info = dataset.gene_info(gene)
    stops = _colorscale_stops(colorscale)
    individual_transcript_colors = individual_transcript_colors or {}
    individual_junction_colors = individual_junction_colors or {}

    # ---- transcript order + abundance -------------------------------------
    # Transcript abundance is a long-read quantity. Transcripts that come from a short-read GTF are
    # drawn in the default colour without a TPM: short reads resolve junction usage (PSI), and the
    # per-transcript values of a short-read matrix are only used to derive that PSI.
    average_tpm = dataset.isoform_abundance(gene, modality) if modality == LONGREAD else None
    abundance_label = 'Average TPM'
    abundance = average_tpm
    if average_tpm is not None and abundance_type == 'tissue' and tissue_name in dataset.tissues(modality):
        abundance = dataset.isoform_abundance(gene, modality, tissue=tissue_name)
        abundance_label = f"{tissue_name} TPM"
    if average_tpm is not None:
        # GENCODE transcripts the upload lacks have no TPM: they stay below the uploaded ones
        transcripts = sorted(transcripts, key=lambda t: (
            t.get('source') == GENCODE_SOURCE, -float(average_tpm.get(t['transcript_id'], 0.0))))
    use_abundance_colors = bool(color_by_abundance) and abundance is not None
    tpm_min = tpm_max = 0.0
    tpm_decimals = 2
    if abundance is not None:
        shown_tpm = [float(abundance.get(t['transcript_id'], 0.0)) for t in transcripts
                     if t.get('source') != GENCODE_SOURCE] or [0.0]
        # more than two decimals when the transcripts' values are too close to tell apart otherwise
        tpm_decimals = _abundance_decimals(shown_tpm)
        if use_abundance_colors:
            tpm_min, tpm_max = min(shown_tpm), max(shown_tpm)

    # ---- vertical layout: transcripts at the bottom, junction rows above ----
    region_start = min(t['start'] for t in transcripts)
    region_end = max(t['end'] for t in transcripts)
    if junctions:
        region_start = min(region_start, min(j['start'] for j in junctions))
        region_end = max(region_end, max(j['end'] for j in junctions))
    span = max(1, region_end - region_start)

    n_transcripts = len(transcripts)
    transcript_y = {t['transcript_id']: float(n_transcripts - i) for i, t in enumerate(transcripts)}
    junction_offsets, junction_block, one_row_per_junction = _junction_rows(junctions, n_transcripts, span)
    junction_base = n_transcripts + 1.5
    y_top = junction_base + junction_block if junctions else n_transcripts + 0.7

    if not plot_height:
        plot_height = structure_plot_default_height(n_transcripts, junction_block if junctions else 0.0)
    pixels_per_row = (plot_height - STRUCTURE_FIXED_PX) / max(1.0, y_top)
    # invisible hover / click targets: as tall as a row allows without spilling into its neighbours
    transcript_hover_px = float(max(4.0, min(25.0, pixels_per_row * 0.9)))
    junction_hover_px = float(max(4.0, min(20.0, pixels_per_row * 0.9)))

    fig = go.Figure()

    # ---- introns (one trace) ----------------------------------------------
    intron_x, intron_y = [], []
    for transcript in transcripts:
        y = transcript_y[transcript['transcript_id']]
        intron_x.extend([transcript['start'], transcript['end'], None])
        intron_y.extend([y, y, None])
    fig.add_trace(go.Scatter(
        x=intron_x, y=intron_y, mode='lines',
        line=dict(color=INTRON_COLOR, width=1.5),
        hoverinfo='skip', showlegend=False,
    ))

    # ---- exons: one filled trace per colour + an invisible wide line as hover / click target ----
    half_height = 0.3
    n_exons_total = sum(len(t['exons']) for t in transcripts)
    exon_hover_points = 10 if n_exons_total <= 3000 else 3
    exon_polygons: Dict[str, Tuple[list, list]] = {}
    hover_x, hover_y, hover_text = [], [], []
    for transcript in transcripts:
        transcript_id = transcript['transcript_id']
        y = transcript_y[transcript_id]
        from_reference = transcript.get('source') == GENCODE_SOURCE
        tpm = float(abundance.get(transcript_id, 0.0)) if abundance is not None and not from_reference else None

        if transcript_id in individual_transcript_colors:
            color = individual_transcript_colors[transcript_id]
        elif from_reference:
            color = GENCODE_TRANSCRIPT_COLOR
        elif use_abundance_colors:
            fraction = (tpm - tpm_min) / (tpm_max - tpm_min) if tpm_max > tpm_min else 0.5
            color = _sample_color(stops, _quantize(fraction))
        else:
            color = exon_color

        xs, ys = exon_polygons.setdefault(color, ([], []))
        n_exons = len(transcript['exons'])
        for number, (start, end) in enumerate(transcript['exons'], start=1):
            x0, x1 = start - 1, end  # draw 1-based inclusive coordinates as a half-open box
            xs.extend([x0, x1, x1, x0, x0, None])
            ys.extend([y - half_height, y - half_height, y + half_height, y + half_height, y - half_height, None])
            exon_number = number if transcript['strand'] == '+' else n_exons - number + 1
            text = (
                f"Isoform ID: {transcript_id}<br>"
                f"Exon: {exon_number} of {n_exons}<br>"
                f"Coordinates: {start:,} - {end:,}<br>"
                f"Size: {end - start + 1:,} bp"
            )
            if tpm is not None:
                text += f"<br>{abundance_label}: {_format_abundance(tpm, tpm_decimals)}"
            if from_reference:
                text += f"<br>Source: {dataset.reference_label}"
            for x in _hover_points(x0, x1, exon_hover_points):
                hover_x.append(x)
                hover_y.append(y)
                hover_text.append(text)
            hover_x.append(None)
            hover_y.append(None)
            hover_text.append('')

    for color, (xs, ys) in exon_polygons.items():
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode='lines', fill='toself', fillcolor=color,
            line=dict(color=color, width=0.5),
            hoverinfo='skip', showlegend=False,
        ))
    fig.add_trace(go.Scatter(
        x=hover_x, y=hover_y, mode='lines',
        line=dict(width=transcript_hover_px, color='rgba(100,100,100,0)'),
        text=hover_text, hovertemplate='%{text}<extra></extra>',
        showlegend=False, name='Exons', connectgaps=False,
    ))

    # ---- junctions: thin rectangles (same style as the built-in data) ------
    junction_note = ''
    junction_tick_values, junction_tick_text = [], []
    use_psi_colors = False
    psi_min = psi_max = 0.0
    psi_of: Dict[str, float] = {}
    if junctions:
        source = junctions[0]['source']
        reference = reference or {}
        reference_junctions = reference.get('junctions') if reference.get('available') else None

        psi = dataset.junction_psi(gene) if source == SHORTREAD else None
        average_psi = psi.mean(axis=1, skipna=True) if psi is not None and not psi.empty else None
        if average_psi is not None:
            for junction in junctions:
                value = average_psi.get(junction['junction_id'])
                if value is not None and not pd.isna(value):
                    psi_of[junction['junction_id']] = float(value)
        # junctions of the GTF without any short-read support are greyed out
        detected = dataset.junction_detected(gene) if source == SHORTREAD else None
        undetected = {j['junction_id'] for j in junctions if detected is not None and not detected.get(j['junction_id'], False)}
        n_novel = sum(1 for j in junctions if not j.get('in_gtf', True))
        scale_values = [value for junction_id, value in psi_of.items() if junction_id not in undetected]
        use_psi_colors = bool(color_junctions_by_psi) and bool(scale_values)
        if use_psi_colors:
            psi_min, psi_max = min(scale_values), max(scale_values)

        junction_half_height = 0.15
        junction_hover_points = 21 if len(junctions) <= 500 else 5
        junction_polygons: Dict[str, Tuple[list, list]] = {}
        junction_hover_x, junction_hover_y, junction_hover_text = [], [], []
        for junction, offset in zip(junctions, junction_offsets):
            junction_id = junction['junction_id']
            y = junction_base + offset
            value = psi_of.get(junction_id)

            # Colour priority: individually picked colour > grey for junctions the short reads did not
            # capture > average PSI colour > global junction colour
            if junction_id in individual_junction_colors:
                color = individual_junction_colors[junction_id]
            elif junction_id in undetected:
                color = UNDETECTED_JUNCTION_COLOR
            elif use_psi_colors and value is not None:
                fraction = (value - psi_min) / (psi_max - psi_min) if psi_max > psi_min else 0.5
                color = _sample_color(stops, _quantize(fraction))
            else:
                color = junction_color

            xs, ys = junction_polygons.setdefault(color, ([], []))
            xs.extend([junction['start'], junction['end'], junction['end'], junction['start'], junction['start'], None])
            ys.extend([y - junction_half_height, y - junction_half_height, y + junction_half_height,
                       y + junction_half_height, y - junction_half_height, None])

            text = (
                f"Junction ID: {junction_id}<br>"
                f"Coordinates: {junction['start']:,} - {junction['end']:,}<br>"
                f"Supporting transcripts: {len(junction['transcripts'])}"
            )
            if not junction.get('in_gtf', True):
                text += "<br>Novel: in the counts matrix, not in the uploaded GTF"
            if detected is not None:
                text += f"<br>Detected in short-read data: {'no' if junction_id in undetected else 'yes'}"
            if reference_junctions is not None:
                annotated = (junction['start'], junction['end']) in reference_junctions
                text += f"<br>GENCODE-annotated: {'yes' if annotated else 'no'}"
            if value is not None:
                text += f"<br>Average PSI: {value:.2f}"

            for x in _hover_points(junction['start'], junction['end'], junction_hover_points):
                junction_hover_x.append(x)
                junction_hover_y.append(y)
                junction_hover_text.append(text)
            junction_hover_x.append(None)
            junction_hover_y.append(None)
            junction_hover_text.append('')

            if one_row_per_junction:
                junction_tick_values.append(y)
                junction_tick_text.append(junction_id)

        for color, (xs, ys) in junction_polygons.items():
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode='lines', fill='toself', fillcolor=color,
                line=dict(color=color, width=1), opacity=0.8,
                hoverinfo='skip', showlegend=False,
            ))
        fig.add_trace(go.Scatter(
            x=junction_hover_x, y=junction_hover_y, mode='lines',
            line=dict(width=junction_hover_px, color='rgba(100,100,255,0)'),
            text=junction_hover_text, hovertemplate='%{text}<extra></extra>',
            showlegend=False, name='Junctions', connectgaps=False,
        ))

        if source == SHORTREAD:
            junction_note = f"{len(junctions) - n_novel:,} from {dataset.shortread_name} (short-read GTF)"
            if n_novel:
                junction_note += f", {n_novel:,} novel (in the counts matrix, not in the GTF)"
            if undetected:
                junction_note += f"; {len(undetected):,} not detected in the short-read data (grey)"
        elif source == GENCODE_SOURCE:
            junction_note = f"{len(junctions):,} imputed from the {dataset.reference_label} transcripts"
        else:
            junction_note = f"{len(junctions):,} imputed from the {dataset.longread_name} long-read transcripts"

    # ---- right-hand labels: every transcript and junction ID, always --------------------------------
    # Drawn as one text trace pinned to the right edge of the plot area (a second x axis that never
    # zooms), which stays fast with thousands of labels where one annotation per label would not.
    # The full IDs are used so that double-clicking a label copies the real ID.
    labels: List[Tuple[float, str]] = [(transcript_y[t['transcript_id']], t['transcript_id']) for t in transcripts]
    if junction_tick_values:
        labels += list(zip(junction_tick_values, junction_tick_text))
    elif junctions:
        # more junctions than rows (they share rows): label the block, the IDs are in the hover text
        labels.append((junction_base + junction_block / 2.0, f'{len(junctions)} junctions'))

    # the font only shrinks when the plot is made shorter than its default height with the slider
    label_font_size = int(max(MIN_LABEL_FONT_SIZE, min(LABEL_FONT_SIZE, round(pixels_per_row * 0.9))))
    label_width_px = _text_width_px(max((len(text) for _, text in labels), default=0), label_font_size)
    fig.add_trace(go.Scatter(
        x=[1.0] * len(labels), y=[y for y, _ in labels], xaxis='x2',
        mode='text', text=[text for _, text in labels], textposition='middle right',
        textfont=dict(size=label_font_size, color='black'),
        cliponaxis=False, hoverinfo='skip', showlegend=False, name='Labels',
    ))

    # ---- colourbars: pinned to the figure's right edge, just clear of the labels ----------------
    # The right margin is what holds the labels, the gap and the bar, so the bar lands
    # COLORBAR_GAP_PX past the widest label and its tick labels end at the edge of the figure.
    both_colorbars = use_psi_colors and use_abundance_colors
    psi_title = 'Junction<br>Average PSI'
    tpm_title = _wrap_title('Transcript', abundance_label)

    def colorbar(title_text: str, y: float) -> Dict:
        return dict(
            title=dict(text=title_text, font=dict(size=COLORBAR_TITLE_FONT_SIZE)),
            thickness=COLORBAR_THICKNESS_PX, len=0.4 if both_colorbars else 0.6,
            y=y, yanchor='middle', tickfont=dict(size=COLORBAR_TICK_FONT_SIZE),
            **_colorbar_position(),
        )

    if use_psi_colors:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='markers', hoverinfo='skip', showlegend=False, name='PSI Scale',
            marker=dict(
                colorscale=_plotly_colorscale(stops), cmin=psi_min, cmax=max(psi_max, psi_min + 1e-9),
                color=[psi_min], showscale=True, size=0, opacity=0,
                colorbar=colorbar(psi_title, 0.75 if both_colorbars else 0.6),
            ),
        ))
    if use_abundance_colors:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='markers', hoverinfo='skip', showlegend=False, name='TPM Scale',
            marker=dict(
                colorscale=_plotly_colorscale(stops), cmin=tpm_min, cmax=max(tpm_max, tpm_min + 1e-9),
                color=[tpm_min], showscale=True, size=0, opacity=0,
                colorbar=colorbar(tpm_title, 0.27 if both_colorbars else 0.6),
            ),
        ))

    right_margin = LABEL_GAP_PX + label_width_px + 4
    if use_psi_colors or use_abundance_colors:
        right_space_px = 0
        if use_psi_colors:
            right_space_px = _colorbar_right_space_px(psi_title, psi_min, psi_max)
        if use_abundance_colors:
            right_space_px = max(right_space_px, _colorbar_right_space_px(tpm_title, tpm_min, tpm_max))
        right_margin = (LABEL_GAP_PX + label_width_px + COLORBAR_GAP_PX
                        + COLORBAR_THICKNESS_PX + right_space_px)

    # ---- layout ------------------------------------------------------------
    # Same title as the built-in Isoform Gazer structure plot. Where the transcripts and junctions come
    # from is kept in ``layout.meta`` and shown when hovering the panel header in the app.
    structure_name = (dataset.longread_name if modality == LONGREAD
                      else dataset.shortread_name if modality == SHORTREAD else None)
    gene_id = str(info.get('gene_id') or '')
    gene_label = f"{gene} ({gene_id})" if gene_id and gene_id != gene else str(gene)
    title_subject = 'Splice Junctions and Transcripts' if show_junctions else 'Transcripts'
    title = (
        f"{title_subject} for Gene {gene_label}<br>"
        f"(Coordinates: {region_start} - {region_end}, Strand: {info.get('strand', '')})"
    )

    n_reference = sum(1 for t in transcripts if t.get('source') == GENCODE_SOURCE)
    transcript_sources = []
    if n_transcripts > n_reference:
        transcript_sources.append(f"{n_transcripts - n_reference:,} from {structure_name} "
                                  f"({'long-read' if modality == LONGREAD else 'short-read'} GTF)")
    if n_reference:
        transcript_sources.append(f"{n_reference:,} from {dataset.reference_label} "
                                  f"(grey: annotated, not in the uploaded data)")
    source_info = [f"Transcripts: {'; '.join(transcript_sources)}"]
    if junction_note:
        source_info.append(f"Junctions: {junction_note}")
    elif show_junctions:
        source_info.append("Junctions: none (no multi-exon transcripts shown)")
    else:
        source_info.append("Junctions: hidden")
    if abundance is not None:
        source_info.append(f"Transcript abundance: {abundance_label} from the {structure_name} counts matrix")
    if use_psi_colors or (junctions and psi_of):
        source_info.append(f"Junction usage: average PSI from the {dataset.shortread_name} counts matrix")
    if info.get('chrom'):
        source_info.append(f"Location: {info.get('chrom')}:{region_start:,}-{region_end:,} ({info.get('strand', '')})")

    fig.update_layout(
        title={'text': title, 'font': {'size': 18}, 'x': 0.5, 'xanchor': 'center'},
        meta={'source_info': source_info,
              'reference_label': dataset.reference_label if dataset.reference_index() is not None else None},
        xaxis=dict(
            title=f"Genomic position on {info.get('chrom', '')} (bp)",
            showgrid=True, gridcolor='rgba(128,128,128,0.2)', tickformat=',', zeroline=False,
            range=[region_start - span * 0.02, region_end + span * 0.02],
        ),
        # invisible axis that pins the labels to the right edge of the plot, whatever the genomic zoom
        xaxis2=dict(overlaying='x', range=[0, 1], fixedrange=True, visible=False),
        yaxis=dict(
            showgrid=False, zeroline=False, showticklabels=False,
            range=[0.3, y_top + 0.3], fixedrange=False,  # zoom vertically to read dense genes
        ),
        plot_bgcolor='white',
        height=int(plot_height),
        margin=dict(l=40, r=int(right_margin), t=90, b=60),
        hovermode='closest',
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Clustergrams
# ---------------------------------------------------------------------------

def _averaging_mode(average_by) -> Optional[str]:
    """``'tissue'``, ``'replicate'`` or ``None`` (``True`` is accepted for 'tissue')."""
    if average_by is True:
        return 'tissue'
    return average_by if average_by in ('tissue', 'replicate') else None


def user_clustergram_matrix(dataset: UserDataset,
                            gene: str,
                            modality: str,
                            data_type: str = 'tpm',
                            average_by: Optional[str] = None,
                            transcript_row_ids: Optional[Iterable] = None,
                            junction_ids: Optional[Iterable] = None) -> Tuple[Optional[pd.DataFrame], str]:
    """
    The features x samples matrix shown in a clustergram, plus the label of its values.

    Long-read: isoform TPM (``data_type='tpm'``), ``log10(TPM + 1)`` (``'log_tpm'``)
    or the per-sample isoform ratio (``'ratio'``). Short-read: junction PSI.
    ``average_by='tissue'`` averages the samples of each tissue / sample group and
    ``average_by='replicate'`` the replicates of each sample (``..._rep{N}`` columns).
    Returns ``(None, label)`` when there is nothing to show.
    """
    if modality == LONGREAD:
        matrix = dataset.isoform_expression(gene, LONGREAD)
        label = 'TPM'
        if matrix is None or matrix.empty:
            return None, label
        if transcript_row_ids:
            wanted = set()
            for row_id in transcript_row_ids:
                try:
                    wanted.add(int(row_id))
                except (TypeError, ValueError):
                    continue
            keep = [t['transcript_id'] for t in dataset.transcripts(gene, LONGREAD) if t['id'] in wanted]
            if keep:
                matrix = matrix.loc[[t for t in matrix.index if t in set(keep)]]
    else:
        matrix = dataset.junction_psi(gene)
        label = 'PSI'
        if matrix is None or matrix.empty:
            return None, label
        if junction_ids:
            wanted_junctions = {str(j) for j in junction_ids}
            keep = [j for j in matrix.index if j in wanted_junctions]
            if keep:
                matrix = matrix.loc[keep]

    average_by = _averaging_mode(average_by)
    if average_by:
        samples = dataset.expression(modality)
        group_of = samples.tissue_of() if average_by == 'tissue' else samples.replicate_group_of()
        grouped: Dict[str, List[str]] = {}
        for column in matrix.columns:
            grouped.setdefault(group_of.get(column, column), []).append(column)
        matrix = pd.DataFrame(
            {group: matrix[columns].mean(axis=1, skipna=True) for group, columns in grouped.items()},
            index=matrix.index,
        )

    if modality == LONGREAD:
        if data_type == 'ratio':
            totals = matrix.sum(axis=0)
            matrix = matrix.divide(totals.where(totals > 0), axis=1).fillna(0.0)
            label = 'ratio'
        elif data_type == 'log_tpm':
            matrix = np.log10(matrix + 1.0)
            label = 'log10(TPM + 1)'
    return matrix, label


def _structure_row_order(dataset: UserDataset, gene: str, modality: str, matrix: pd.DataFrame) -> List:
    """
    Rows of a clustergram matrix from top to bottom, in the order the structure plot draws them.

    Transcripts: highest average TPM first, whichever quantity (TPM, log TPM, ratio) the cells show,
    so a transcript sits at the same rank in both plots. Junctions: the structure plot's junction
    rows, top to bottom. Anything the structure plot does not list follows, highest mean first.
    """
    by_mean = list(matrix.mean(axis=1, skipna=True).fillna(-1.0).sort_values(ascending=False, kind='stable').index)
    preferred: List = []
    try:
        if modality == LONGREAD:
            average_tpm = dataset.isoform_abundance(gene, LONGREAD)
            if average_tpm is not None:
                transcripts = dataset.transcripts(gene, LONGREAD)
                preferred = [t['transcript_id'] for t in
                             sorted(transcripts, key=lambda t: -float(average_tpm.get(t['transcript_id'], 0.0)))]
        else:
            preferred = [j['junction_id'] for j in reversed(dataset.junctions(gene))]
    except Exception:
        preferred = []
    present = set(matrix.index)
    ordered = [row for row in preferred if row in present]
    placed = set(ordered)
    return ordered + [row for row in by_mean if row not in placed]


def _clustergram_hover(dataset: UserDataset, gene: str, modality: str,
                       displayed: pd.DataFrame, average_by: Optional[str] = None) -> Tuple[list, str]:
    """
    Per-cell hover data in the same format as the built-in Isoform Gazer clustergrams.

    ``displayed`` is the matrix exactly as drawn (rows / columns already in display order). Whatever
    quantity colours the cells, the hover always reports the sample group and - for long-read data -
    TPM, log10(TPM) and the isoform ratio of that cell. Returns ``(customdata, hovertemplate)``.
    """
    rows, columns = list(displayed.index), list(displayed.columns)
    average_by = _averaging_mode(average_by)
    if average_by == 'tissue':
        groups = [str(column) for column in columns]
    else:
        samples = dataset.expression(modality)
        tissue_of = samples.tissue_of_replicate_group() if average_by == 'replicate' else samples.tissue_of()
        groups = [str(tissue_of.get(column, column)) for column in columns]
    group_grid = np.empty((len(rows), len(columns)), dtype=object)
    group_grid[:] = np.array(groups, dtype=object)

    if modality != LONGREAD:
        customdata = np.empty((len(rows), len(columns), 1), dtype=object)
        customdata[:, :, 0] = group_grid
        template = (
            "<b>Junction:</b> %{y}<br>"
            "<b>Sample Group:</b> %{customdata[0]}<br>"
            "<b>PSI:</b> %{z:.2f}"
            "<extra></extra>"
        )
        return customdata.tolist(), template

    # TPM and ratio for the same cells (ratios are taken over all of the gene's transcripts)
    tpm, _ = user_clustergram_matrix(dataset, gene, LONGREAD, 'tpm', average_by)
    ratio, _ = user_clustergram_matrix(dataset, gene, LONGREAD, 'ratio', average_by)
    tpm_values = tpm.reindex(index=rows, columns=columns).to_numpy(dtype=float)
    ratio_values = ratio.reindex(index=rows, columns=columns).to_numpy(dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_values = np.where(tpm_values > 0, np.log10(tpm_values), np.nan)

    log_text = np.empty(tpm_values.shape, dtype=object)
    for i in range(tpm_values.shape[0]):
        log_text[i] = ['NaN' if np.isnan(value) else f'{value:.2f}' for value in log_values[i]]

    customdata = np.empty((len(rows), len(columns), 4), dtype=object)
    customdata[:, :, 0] = group_grid
    customdata[:, :, 1] = np.round(np.nan_to_num(tpm_values), 4)
    customdata[:, :, 2] = log_text
    customdata[:, :, 3] = np.round(np.nan_to_num(ratio_values), 4)
    template = (
        "<b>Transcript:</b> %{y}<br>"
        "<b>Sample Group:</b> %{customdata[0]}<br>"
        "<b>TPM:</b> %{customdata[1]:.2f}<br>"
        "<b>Log10(TPM):</b> %{customdata[2]}<br>"
        "<b>Ratio:</b> %{customdata[3]:.2f}"
        "<extra></extra>"
    )
    return customdata.tolist(), template


def _plain_heatmap(matrix: pd.DataFrame, colorscale: str, height: int, value_label: str,
                   show_labels: bool, show_gridlines: bool, show_row_labels: bool = True,
                   hover: Optional[Tuple] = None) -> go.Figure:
    """Unclustered fallback for matrices that are too small (or too degenerate) to cluster."""
    customdata, hovertemplate = hover if hover is not None else (
        None, '%{y}<br>%{x}<br>' + value_label + ': %{z:.3f}<extra></extra>')
    row_labels = [_abbreviate(r, MAX_CLUSTERGRAM_LABEL_CHARS) for r in matrix.index]
    values = matrix.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    colorbar, right_margin = _clustergram_colorbar(
        row_labels if show_row_labels else [], value_label[:1].upper() + value_label[1:],
        float(finite.min()) if finite.size else 0.0, float(finite.max()) if finite.size else 1.0)
    fig = go.Figure(go.Heatmap(
        z=values,
        customdata=customdata,
        x=[str(c) for c in matrix.columns],
        y=row_labels,
        colorscale=get_plotly_colorscale(colorscale),
        colorbar=dict(colorbar, y=1.0, yanchor='top', len=0.3),
        xgap=1 if show_gridlines else 0,
        ygap=1 if show_gridlines else 0,
        hovertemplate=hovertemplate,
    ))
    # row labels on the right of the heatmap (as in the clustered version), colourbar just past them
    fig.update_layout(
        height=int(height), plot_bgcolor='white',
        margin=dict(l=40, t=70, b=40, r=right_margin),
        xaxis=dict(showticklabels=show_labels, automargin=True, tickangle=-60),
        yaxis=dict(automargin=False, autorange='reversed', showticklabels=False, ticks=''),
    )
    # row labels on the right of the heatmap (as in the clustered version), as one fast text trace
    _row_labels_as_text_trace(fig, fig.data[-1], row_labels, row_labels if show_row_labels else [])
    return fig


def create_user_data_clustergram(dataset: UserDataset,
                                 gene: Optional[str],
                                 modality: str = LONGREAD,
                                 colorscale: str = 'Viridis',
                                 height: int = 800,
                                 distance_metric: str = 'euclidean',
                                 linkage_method: str = 'average',
                                 show_labels: bool = True,
                                 show_gridlines: bool = False,
                                 data_type: str = 'tpm',
                                 average_by: Optional[str] = None,
                                 transcript_row_ids: Optional[Iterable] = None,
                                 junction_ids: Optional[Iterable] = None) -> go.Figure:
    """
    Hierarchically clustered heatmap for user data.

    ``modality='longread'`` shows isoform expression (rows = transcripts),
    ``modality='shortread'`` shows junction PSI (rows = junctions). Columns are
    the user's samples, or their averages per tissue / sample group (``average_by='tissue'``)
    or per sample across its replicates (``average_by='replicate'``).
    """
    what = 'long-read expression' if modality == LONGREAD else 'short-read'
    if dataset is None or dataset.is_empty:
        return create_empty_clustergram_message(f"No {what} data uploaded")
    if not gene:
        return create_empty_clustergram_message("Select a gene to view this plot")

    matrix, value_label = user_clustergram_matrix(
        dataset, gene, modality, data_type, average_by, transcript_row_ids, junction_ids
    )
    average_by = _averaging_mode(average_by)
    if matrix is None or matrix.empty:
        if modality == LONGREAD:
            return create_empty_clustergram_message(f"No long-read expression data for {gene}")
        return create_empty_clustergram_message(f"No junction usage data for {gene}")

    dataset_name = dataset.longread_name if modality == LONGREAD else dataset.shortread_name
    feature = 'isoform' if modality == LONGREAD else 'junction'
    title = f"{dataset_name}: {feature} {value_label} for {gene} ({len(matrix):,} {feature}s)"

    # Rows are ordered by their average value (highest first) and only the samples are clustered, exactly
    # like the built-in Isoform Gazer clustergrams. (Clustering the rows too would add one dendrogram
    # trace per transcript, which freezes the browser for genes with hundreds of isoforms.)
    display = matrix.astype(float)
    display = display.loc[_structure_row_order(dataset, gene, modality, display)]
    n_rows, n_cols = display.shape
    show_row_labels = True  # transcript / junction IDs are always shown
    right_margin = None
    hidden_labels = [] if show_labels else ['col']
    row_labels = [_abbreviate(r, MAX_CLUSTERGRAM_LABEL_CHARS) for r in display.index]
    fig = None

    if 2 <= n_cols <= MAX_CLUSTERED_COLUMNS:
        try:
            try:
                from _clustergram import Clustergram
            except ImportError:
                from isoformgazer._clustergram import Clustergram

            # dash_bio draws the first row of the matrix at the bottom of the heatmap, so it is
            # handed the rows bottom-to-top to end up with the first row of `display` on top
            bottom_up = display.iloc[::-1]
            clustering_input = apply_distance_preprocessing(bottom_up.fillna(0.0), distance_metric)
            fig, computed_traces = Clustergram(
                data=clustering_input.values,
                row_labels=row_labels[::-1],
                column_labels=[str(c) for c in display.columns],
                height=int(height),
                color_threshold={'row': 0.7, 'col': 0.7},
                hidden_labels=hidden_labels or None,
                cluster='col',
                color_list={
                    'row': ['#636EFA', '#EF553B', '#00CC96', '#AB63FA'],
                    'col': ['#FFA15A', '#19D3F3', '#FF6692', '#B6E880'],
                    'bg': '#506784',
                },
                line_width=2,
                # the sample dendrogram keeps a fixed pixel height however tall the plot is (as a
                # fixed share it would be thousands of pixels high on a 30,000 px clustergram)
                display_ratio=[0.12, float(max(0.002, min(0.08, CLUSTERGRAM_DENDROGRAM_PX / max(1, int(height)))))],
                standardize='none',
                center_values=False,
                return_computed_traces=True,
                row_dist=distance_metric,
                col_dist=distance_metric,
                link_method=linkage_method,
            )
            fig = apply_colorscale_to_clustergram(fig, colorscale)

            heatmap_trace = fig.data[-1]
            row_ids = list(computed_traces['row_ids'])
            column_ids = list(computed_traces['column_ids'])
            # show the true values (keeps undefined PSI as gaps instead of zeros)
            heatmap_trace.z = bottom_up.iloc[row_ids, :].iloc[:, column_ids].to_numpy(dtype=float)
            ordered = bottom_up.iloc[row_ids, :].iloc[:, column_ids]
            heatmap_trace.customdata, heatmap_trace.hovertemplate = _clustergram_hover(
                dataset, gene, modality, ordered, average_by
            )
            if show_gridlines:
                heatmap_trace.xgap = 1
                heatmap_trace.ygap = 1

            # dash_bio puts the row labels to the right of the heatmap. The colourbar is pinned to the
            # figure's right edge and the right margin holds the labels, a small gap and the bar, so the
            # bar sits just past the widest label however long the user's IDs are.
            values = display.to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            colorbar, right_margin = _clustergram_colorbar(
                row_labels if show_row_labels else [], value_label[:1].upper() + value_label[1:],
                float(finite.min()) if finite.size else 0.0, float(finite.max()) if finite.size else 1.0)
            heatmap_trace.colorbar = dict(colorbar, y=1.0, yanchor='top', len=0.3)
            # no automatic margins on top of the one computed here
            fig.update_yaxes(automargin=False)
            # the row labels become one text trace: as axis ticks they take the browser ~20 s to lay
            # out for a gene with 1,600 transcripts
            row_axis = fig.layout['yaxis' + (heatmap_trace.yaxis or 'y')[1:]]
            _row_labels_as_text_trace(fig, heatmap_trace, row_axis.tickvals or [],
                                      (row_axis.ticktext or []) if show_row_labels else [])
        except Exception as exc:
            print(f"[USER DATA] Clustering failed for {gene} ({exc}); showing an unclustered heatmap instead")
            fig = None
            right_margin = None

    if fig is None:
        if n_cols > MAX_CLUSTERED_COLUMNS and not average_by:
            # keep samples of the same tissue / cell line next to each other
            tissue_of = dataset.expression(modality).tissue_of()
            display = display[sorted(display.columns, key=lambda c: (str(tissue_of.get(c, '')), str(c)))]
            title += " - samples grouped by tissue (too many to cluster)"
        fig = _plain_heatmap(display, colorscale, height, value_label, show_labels, show_gridlines, show_row_labels,
                             hover=_clustergram_hover(dataset, gene, modality, display, average_by))

    fig.update_layout(
        autosize=True,
        width=None,
        # no layout transition: animating between two large clustergrams (e.g. all transcripts of a
        # gene -> a filtered subset) costs the browser seconds
        title={'text': title, 'font': {'size': 15}, 'x': 0.5, 'xanchor': 'center'},
        margin=dict(t=60, r=right_margin) if right_margin else dict(t=60),
    )
    return fig
