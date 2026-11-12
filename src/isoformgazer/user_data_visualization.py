"""
User Data Visualization Module

This module creates visualizations for user-uploaded data, including structure plots
and clustergrams.

Clean code principles:
- Single Responsibility: Each function creates one type of visualization
- Separation of Concerns: Visualization logic separated from data processing
- Reusability: Common visualization patterns extracted into helper functions
- Clear Documentation: Comprehensive docstrings with examples
"""

import os
import pandas as pd
import plotly.graph_objs as go
from typing import Optional, Dict

from user_data_processing import (
    process_user_structure_data_for_visualization,
    process_user_expression_data_for_clustergram
)
from isoform_utils import (
    create_empty_isoform_message,
    calculate_dynamic_structure_plot_height
)
from junction_utils import create_empty_clustergram_message


def create_user_data_structure_plot(
    structure_data: Dict,
    plot_height: int = 600,
    exon_color: str = '#2E86C1',
    selected_gene: Optional[str] = None,
    parse_gtf_function=None
) -> go.Figure:
    """
    Create a transcript structure plot from user-uploaded GTF data.

    This function visualizes transcript structures with exons as rectangles
    and introns as connecting lines.

    Args:
        structure_data: Dictionary containing structure file information
        plot_height: Height of the plot in pixels
        exon_color: Color for exon rectangles (hex color code)
        selected_gene: Gene name to visualize
        parse_gtf_function: Function to parse GTF for gene structure
                          (if None, uses default from app.py)

    Returns:
        Plotly Figure object with the structure plot

    Example:
        >>> fig = create_user_data_structure_plot(
        ...     structure_data={'longread_structure_path': '/path/to/file.gtf'},
        ...     exon_color='#2E86C1',
        ...     selected_gene='LRP2',
        ...     parse_gtf_function=parse_gtf_for_gene_structure
        ... )
    """
    # Validate inputs
    processed = process_user_structure_data_for_visualization(structure_data)
    if not processed:
        return create_empty_isoform_message("No structure data uploaded")

    if not selected_gene:
        return create_empty_isoform_message("No gene selected")

    # Get GTF file path
    longread_gtf = structure_data.get('longread_structure_path')
    shortread_gtf = structure_data.get('shortread_structure_path')
    gtf_path = longread_gtf or shortread_gtf

    if not gtf_path or not os.path.exists(gtf_path):
        return create_empty_isoform_message("Unable to create structure plot")

    # Parse GTF for the selected gene
    if parse_gtf_function is None:
        # Import default function if not provided
        from app import parse_gtf_for_gene_structure
        parse_gtf_function = parse_gtf_for_gene_structure

    transcript_data = parse_gtf_function(gtf_path, selected_gene)

    if transcript_data.empty:
        return create_empty_isoform_message(f"No transcript data found for gene: {selected_gene}")

    # Build the plot
    fig = _build_structure_plot(
        transcript_data,
        selected_gene,
        exon_color,
        plot_height
    )

    return fig


def create_user_data_clustergram(
    expression_data: Dict,
    colorscale: str = 'Viridis',
    height: int = 800,
    distance_metric: str = 'euclidean',
    linkage_method: str = 'average',
    show_labels: bool = True,
    show_gridlines: bool = True,
    average_by_tissue: bool = False,
    data_type: str = 'longread',
    selected_gene: Optional[str] = None
) -> go.Figure:
    """
    Create a hierarchically clustered heatmap from user expression data.

    This function creates a clustergram (clustered heatmap) showing expression patterns
    across samples. Supports both long-read TPM data and short-read PSI data.

    Args:
        expression_data: Dictionary containing expression file information
        colorscale: Name of the Plotly colorscale (e.g., 'Viridis', 'RdBu')
        height: Height of the plot in pixels
        distance_metric: Distance metric for clustering ('euclidean', 'correlation', etc.)
        linkage_method: Linkage method for clustering ('average', 'complete', 'single')
        show_labels: Whether to show row/column labels
        show_gridlines: Whether to show gridlines
        average_by_tissue: Whether to average samples by tissue type
        data_type: Either 'longread' (TPM) or 'shortread' (PSI)
        selected_gene: Gene to filter data for

    Returns:
        Plotly Figure object with the clustergram

    Example:
        >>> fig = create_user_data_clustergram(
        ...     expression_data={'longread_counts_path': '/path/to/counts.tsv'},
        ...     colorscale='Viridis',
        ...     height=800,
        ...     selected_gene='LRP2'
        ... )
    """
    # Process expression data
    processed = process_user_expression_data_for_clustergram(
        expression_data,
        data_type=data_type,
        selected_gene=selected_gene
    )

    if not processed:
        return create_empty_clustergram_message("No expression data uploaded")

    df = processed['data']
    sample_info = processed['sample_info']

    # Average by tissue if requested
    if average_by_tissue and sample_info:
        df = _average_by_tissue(df, sample_info)

    # Create the clustergram
    fig = _create_clustergram(
        df,
        colorscale,
        height,
        distance_metric,
        linkage_method,
        show_labels,
        show_gridlines
    )

    return fig


# Private Helper Functions
# -------------------------

def _build_structure_plot(
    transcript_data: pd.DataFrame,
    selected_gene: str,
    exon_color: str,
    plot_height: int
) -> go.Figure:
    """
    Build the structure plot from parsed transcript data.

    Args:
        transcript_data: DataFrame with transcript/exon information
        selected_gene: Gene name for the plot title
        exon_color: Color for exon rectangles
        plot_height: Height of the plot

    Returns:
        Plotly Figure object
    """
    # Extract gene metadata
    strand = transcript_data['strand'].iloc[0] if not transcript_data.empty else ""
    chr_name = transcript_data['chr'].iloc[0] if not transcript_data.empty else ""
    gene_id = transcript_data['gene_id'].iloc[0] if not transcript_data.empty else ""

    # Create transcript summary
    transcript_summary = _create_transcript_summary(transcript_data)

    # Calculate dynamic height if needed
    if plot_height is None or plot_height == 600:
        num_transcripts = len(transcript_summary)
        plot_height = calculate_dynamic_structure_plot_height(num_transcripts)

    # Merge data with ordering
    plot_data = transcript_data.merge(
        transcript_summary[['id', 'trans_order']],
        on='id',
        how='inner'
    )

    # Calculate plot ranges
    min_start = plot_data['transcript_start'].min()
    max_end = plot_data['transcript_end'].max()
    y_max = len(transcript_summary) + 1

    # Create figure
    fig = go.Figure()

    # Add intron lines
    _add_intron_lines(fig, transcript_summary)

    # Add exon rectangles and hover traces
    shapes, hover_x, hover_y, hover_text = _create_exon_shapes(
        plot_data,
        transcript_summary,
        exon_color
    )

    fig.update_layout(shapes=shapes)

    # Add invisible hover trace for better exon hovering
    if hover_x:
        fig.add_trace(go.Scatter(
            x=hover_x,
            y=hover_y,
            mode='lines',
            line=dict(width=25, color='rgba(100,100,100,0)'),
            showlegend=False,
            hovertemplate='%{text}<extra></extra>',
            text=hover_text,
            connectgaps=False
        ))

    # Update layout
    title_text = (
        f"Transcripts for Gene {selected_gene} ({gene_id})<br>"
        f"(Coordinates: {min_start:,} - {max_end:,}, Strand: {strand}, Chr: {chr_name})"
    )

    fig.update_layout(
        title={
            'text': title_text,
            'font': {'size': 20},
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis=dict(
            title="Genomic Position (bp)",
            showgrid=True,
            gridcolor='rgba(128,128,128,0.2)',
            tickformat=',',
            range=[
                min_start - (max_end - min_start) * 0.02,
                max_end + (max_end - min_start) * 0.02
            ]
        ),
        yaxis=dict(
            title="",
            showgrid=False,
            showticklabels=False,
            range=[0, y_max]
        ),
        plot_bgcolor='white',
        height=plot_height,
        margin=dict(l=60, r=60, t=100, b=60),
        hovermode='closest'
    )

    return fig


def _create_transcript_summary(transcript_data: pd.DataFrame) -> pd.DataFrame:
    """
    Create a summary of transcripts (one row per transcript).

    Args:
        transcript_data: DataFrame with transcript/exon information

    Returns:
        DataFrame with one row per transcript, sorted by length
    """
    transcript_summary = transcript_data.groupby('id', as_index=False).agg({
        'trans_id': 'first',
        'transcript_start': 'min',
        'transcript_end': 'max'
    })

    transcript_summary['transcript_length'] = (
        transcript_summary['transcript_end'] - transcript_summary['transcript_start']
    )

    # Sort by length (descending) for display
    transcript_summary = transcript_summary.sort_values('transcript_length', ascending=False)
    transcript_summary['trans_order'] = range(1, len(transcript_summary) + 1)

    return transcript_summary


def _add_intron_lines(fig: go.Figure, transcript_summary: pd.DataFrame) -> None:
    """
    Add intron connecting lines to the structure plot.

    Args:
        fig: Plotly Figure to add lines to
        transcript_summary: DataFrame with transcript summary information
    """
    intron_color = '#85929E'
    intron_x = []
    intron_y = []
    intron_text = []

    for _, transcript in transcript_summary.iterrows():
        intron_x.extend([transcript['transcript_start'], transcript['transcript_end'], None])
        intron_y.extend([transcript['trans_order'], transcript['trans_order'], None])
        intron_text.extend([
            f"Transcript: {transcript['trans_id']}<br>Length: {transcript['transcript_length']:,} bp",
            "",
            ""
        ])

    fig.add_trace(go.Scatter(
        x=intron_x,
        y=intron_y,
        mode='lines',
        line=dict(color=intron_color, width=2),
        showlegend=False,
        hovertemplate='%{text}<extra></extra>',
        text=intron_text,
        connectgaps=False
    ))


def _create_exon_shapes(
    plot_data: pd.DataFrame,
    transcript_summary: pd.DataFrame,
    exon_color: str
) -> tuple:
    """
    Create exon rectangle shapes and hover traces.

    Args:
        plot_data: DataFrame with exon information
        transcript_summary: DataFrame with transcript summary
        exon_color: Color for exon rectangles

    Returns:
        Tuple of (shapes, hover_x, hover_y, hover_text)
    """
    shapes = []
    hover_traces_x = []
    hover_traces_y = []
    hover_traces_text = []

    for _, transcript in transcript_summary.iterrows():
        trans_id = transcript['trans_id']
        trans_order = transcript['trans_order']
        trans_exons = plot_data[plot_data['id'] == transcript['id']].sort_values('exon_start')

        for _, exon in trans_exons.iterrows():
            # Add exon rectangle shape
            shapes.append({
                'type': "rect",
                'x0': exon['exon_start'], 'y0': trans_order - 0.3,
                'x1': exon['exon_end'], 'y1': trans_order + 0.3,
                'fillcolor': exon_color,
                'line': {'color': exon_color, 'width': 1},
                'opacity': 0.8
            })

            # Build hover text
            hover_text = (
                f"Transcript: {trans_id}<br>"
                f"Exon: {exon['exon_number']}<br>"
                f"Size: {exon['exon_size']} bp<br>"
                f"Coordinates: {exon['exon_start']:,} - {exon['exon_end']:,}"
            )

            # Create multiple invisible points across the exon for better hover detection
            exon_length = exon['exon_end'] - exon['exon_start']
            num_points = max(10, int(exon_length / 1000))

            for i in range(num_points + 1):
                x_point = exon['exon_start'] + (exon_length * i / num_points)
                hover_traces_x.append(x_point)
                hover_traces_y.append(trans_order)
                hover_traces_text.append(hover_text)

            # Add separator
            hover_traces_x.append(None)
            hover_traces_y.append(None)
            hover_traces_text.append("")

    return shapes, hover_traces_x, hover_traces_y, hover_traces_text


def _average_by_tissue(df: pd.DataFrame, sample_info: list) -> pd.DataFrame:
    """
    Average expression data by tissue type.

    Args:
        df: DataFrame with expression data
        sample_info: List of sample metadata dictionaries

    Returns:
        DataFrame with columns averaged by tissue
    """
    # Group columns by tissue name
    tissue_groups = {}
    for info in sample_info:
        tissue = info.get('tissue') or info.get('tissue_or_celltype', 'Unknown')
        col = info.get('column')
        if tissue not in tissue_groups:
            tissue_groups[tissue] = []
        tissue_groups[tissue].append(col)

    # Create averaged DataFrame
    averaged_data = {}
    for tissue, cols in tissue_groups.items():
        available_cols = [c for c in cols if c in df.columns]
        if available_cols:
            averaged_data[tissue] = df[available_cols].mean(axis=1)

    if averaged_data:
        return pd.DataFrame(averaged_data)
    else:
        return df


def _create_clustergram(
    df: pd.DataFrame,
    colorscale: str,
    height: int,
    distance_metric: str,
    linkage_method: str,
    show_labels: bool,
    show_gridlines: bool
) -> go.Figure:
    """
    Create a clustergram using the Clustergram class.

    Args:
        df: DataFrame with expression data
        colorscale: Colorscale name
        height: Plot height
        distance_metric: Distance metric for clustering
        linkage_method: Linkage method for clustering
        show_labels: Whether to show labels
        show_gridlines: Whether to show gridlines

    Returns:
        Plotly Figure object
    """
    try:
        from _clustergram import Clustergram

        # Create clustergram - Clustergram returns a Figure object directly
        fig = Clustergram(
            data=df,
            column_labels=df.columns.tolist() if show_labels else None,
            row_labels=df.index.tolist() if show_labels else None,
            height=height,
            width=None,
            color_map=colorscale,
            center_values=False,
            standardize='none',
            row_dist=distance_metric,
            col_dist=distance_metric,
            link_method=linkage_method,
            optimal_leaf_order=True
        )

        # Add gridlines if requested
        if show_gridlines:
            fig.update_xaxes(showgrid=True, gridwidth=0.5, gridcolor='rgba(128,128,128,0.2)')
            fig.update_yaxes(showgrid=True, gridwidth=0.5, gridcolor='rgba(128,128,128,0.2)')

        fig.update_layout(
            autosize=True,
            width=None,
            transition_duration=200
        )

        return fig

    except Exception as e:
        print(f"Error creating user data clustergram: {e}")
        import traceback
        traceback.print_exc()
        return create_empty_clustergram_message(f"Error creating clustergram: {str(e)}")
