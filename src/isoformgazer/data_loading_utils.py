"""
Memory-efficient data loading utilities for IsoformGazer.

This module provides functions to handle large data files (up to 5GB)
without loading everything into memory at once.
"""

import pandas as pd
import numpy as np
import gzip
import os
import re
from typing import Optional, Set, Dict, List, Tuple


def is_gzipped(filepath: str) -> bool:
    """Check if file is gzipped based on extension or magic bytes."""
    if filepath.endswith('.gz'):
        return True
    # Check magic bytes
    try:
        with open(filepath, 'rb') as f:
            return f.read(2) == b'\x1f\x8b'
    except:
        return False


def detect_separator(filepath: str, max_lines: int = 5) -> str:
    """Detect the separator used in a file (tab, comma, etc.)."""
    open_func = gzip.open if is_gzipped(filepath) else open
    mode = 'rt' if is_gzipped(filepath) else 'r'

    try:
        with open_func(filepath, mode) as f:
            # Skip header lines starting with #
            lines = []
            for line in f:
                if not line.startswith('#'):
                    lines.append(line)
                    if len(lines) >= max_lines:
                        break

            # Count separators
            tab_count = sum(line.count('\t') for line in lines)
            comma_count = sum(line.count(',') for line in lines)

            return '\t' if tab_count > comma_count else ','
    except:
        return '\t'  # Default to tab


def parse_counts_column_name(column_name: str) -> Optional[Dict[str, str]]:
    """
    Parse column name in format: {sample_id}_{tissue/cell_line}_{count_type}

    Args:
        column_name: Column name to parse (e.g., "ENCFF427JDY_HepG2_counts")

    Returns:
        Dictionary with keys 'sample_id', 'tissue', 'count_type', or None if invalid
        count_type will be normalized to 'count', 'cpm', or 'tpm'

    Examples:
        >>> parse_counts_column_name("ENCFF427JDY_HepG2_counts")
        {'sample_id': 'ENCFF427JDY', 'tissue': 'HepG2', 'count_type': 'count'}
        >>> parse_counts_column_name("ENCFF429VVB_K562_tpm")
        {'sample_id': 'ENCFF429VVB', 'tissue': 'K562', 'count_type': 'tpm'}
        >>> parse_counts_column_name("Jurkat261013_Jurkat_cpm")
        {'sample_id': 'Jurkat261013', 'tissue': 'Jurkat', 'count_type': 'cpm'}
    """
    # Pattern: {sample_id}_{tissue}_{count_type}
    # We split by underscore and take the last part as count_type
    parts = column_name.split('_')

    if len(parts) < 3:
        return None

    # Last part should be the count type
    count_type = parts[-1].lower()

    # Validate count type - accept 'count', 'counts', 'cpm', or 'tpm'
    valid_types = {'count', 'counts', 'cpm', 'tpm'}
    if count_type not in valid_types:
        return None

    # Normalize 'counts' to 'count'
    if count_type == 'counts':
        count_type = 'count'

    # Everything before the last part is split between sample_id and tissue
    # We take the second-to-last as tissue, and everything before as sample_id
    tissue = parts[-2]
    sample_id = '_'.join(parts[:-2])

    return {
        'sample_id': sample_id,
        'tissue': tissue,
        'count_type': count_type
    }


def normalize_counts_to_cpm(counts: pd.Series) -> pd.Series:
    """
    Normalize raw counts to counts per million (CPM).

    Args:
        counts: Series of raw count values

    Returns:
        Series of CPM-normalized values

    Formula:
        CPM = (count / sum_of_all_counts) * 1,000,000
    """
    total_counts = counts.sum()
    if total_counts == 0:
        return counts  # Avoid division by zero

    return (counts / total_counts) * 1_000_000


def process_counts_matrix_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """
    Process counts matrix columns: parse column names and normalize raw counts.

    This function:
    1. Parses all column names to extract sample_id, tissue, and count_type
    2. Normalizes any raw count columns to CPM
    3. Returns the processed dataframe with metadata about each column

    Args:
        df: DataFrame with counts matrix (columns are samples, index is transcript_id)

    Returns:
        Tuple of (processed_df, column_metadata)
        - processed_df: DataFrame with normalized values where needed
        - column_metadata: Dict mapping column names to their parsed metadata

    Example:
        >>> df = pd.DataFrame({
        ...     'transcript_id': ['ENST001', 'ENST002'],
        ...     'Sample1_HepG2_counts': [100, 200],
        ...     'Sample2_K562_tpm': [10.5, 20.3]
        ... })
        >>> processed_df, metadata = process_counts_matrix_columns(df)
    """
    processed_df = df.copy()
    column_metadata = {}

    for col in df.columns:
        # Skip non-expression columns
        if col in ['transcript_id', 'gene_name', 'gene_id']:
            continue

        # Parse column name
        parsed = parse_counts_column_name(col)
        if parsed is None:
            print(f"[WARNING] Could not parse column name: {col} (skipping)")
            continue

        column_metadata[col] = parsed

        # Normalize raw counts to CPM if needed
        if parsed['count_type'] == 'count':
            print(f"[NORMALIZATION] Converting raw counts to CPM for column: {col}")
            processed_df[col] = normalize_counts_to_cpm(df[col])
            # Update metadata to reflect normalization
            column_metadata[col]['count_type'] = 'cpm'
            column_metadata[col]['was_normalized'] = True
        else:
            column_metadata[col]['was_normalized'] = False

    return processed_df, column_metadata


def extract_genes_from_counts_chunked(
    counts_path: str,
    gene_col: str = 'gene_name',
    chunksize: int = 10000
) -> Set[str]:
    """
    Extract unique gene names from counts matrix using chunked reading.

    This avoids loading the entire file into memory at once.

    Args:
        counts_path: Path to counts matrix file
        gene_col: Name of the column containing gene names
        chunksize: Number of rows to read at a time

    Returns:
        Set of unique gene names
    """
    genes = set()
    sep = detect_separator(counts_path)

    try:
        # Read in chunks to avoid memory issues
        for chunk in pd.read_csv(
            counts_path,
            sep=sep,
            usecols=[gene_col],
            chunksize=chunksize,
            compression='gzip' if is_gzipped(counts_path) else None,
            low_memory=True
        ):
            genes.update(chunk[gene_col].dropna().unique())

    except Exception as e:
        print(f"Error extracting genes from counts matrix (chunked): {e}")
        # Fallback: try without chunking but limit rows
        try:
            df = pd.read_csv(
                counts_path,
                sep=sep,
                usecols=[gene_col],
                nrows=100000,  # Limit to first 100k rows as fallback
                compression='gzip' if is_gzipped(counts_path) else None
            )
            genes = set(df[gene_col].dropna().unique())
            print(f"Fallback: extracted {len(genes)} genes from first 100k rows")
        except Exception as e2:
            print(f"Fallback also failed: {e2}")

    return genes


def get_file_line_count_estimate(filepath: str, sample_size: int = 1000) -> int:
    """
    Estimate total line count by sampling the file.
    This is much faster than counting all lines for large files.
    """
    try:
        file_size = os.path.getsize(filepath)
        open_func = gzip.open if is_gzipped(filepath) else open
        mode = 'rt' if is_gzipped(filepath) else 'r'

        with open_func(filepath, mode) as f:
            # Read sample lines
            lines_read = 0
            bytes_read = 0
            for line in f:
                lines_read += 1
                bytes_read += len(line.encode('utf-8'))
                if lines_read >= sample_size:
                    break

            if bytes_read == 0:
                return 0

            # Estimate total lines
            avg_bytes_per_line = bytes_read / lines_read
            estimated_lines = int(file_size / avg_bytes_per_line)
            return estimated_lines
    except:
        return 0


def read_counts_matrix_for_transcripts(
    counts_path: str,
    transcript_ids: List[str],
    chunksize: int = 5000,
    normalize: bool = True
) -> pd.DataFrame:
    """
    Read counts matrix but only keep rows for specified transcript IDs.
    Uses chunked reading to avoid loading the entire file.

    This function:
    1. Reads the counts matrix in chunks for memory efficiency
    2. Filters for specified transcript IDs
    3. Parses column names to extract sample metadata
    4. Normalizes raw counts to CPM if normalize=True

    Args:
        counts_path: Path to counts matrix file (tab or comma delimited)
        transcript_ids: List of transcript IDs to extract
        chunksize: Number of rows to read at a time
        normalize: If True, normalize raw counts to CPM (default: True)

    Returns:
        DataFrame with only the requested transcripts, normalized if applicable
    """
    transcript_set = set(transcript_ids)
    sep = detect_separator(counts_path)
    result_chunks = []

    try:
        # Read in chunks, filtering as we go
        for chunk in pd.read_csv(
            counts_path,
            sep=sep,
            index_col=0,
            chunksize=chunksize,
            compression='gzip' if is_gzipped(counts_path) else None,
            low_memory=True
        ):
            # Filter for transcript IDs we care about
            matching_rows = chunk.index.isin(transcript_set)
            if matching_rows.any():
                result_chunks.append(chunk[matching_rows])

        if not result_chunks:
            return pd.DataFrame()

        df = pd.concat(result_chunks)

        # Apply column processing and normalization if requested
        if normalize:
            processed_df, column_metadata = process_counts_matrix_columns(df)
            return processed_df
        else:
            return df

    except Exception as e:
        print(f"Error reading counts matrix (chunked): {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()


def read_counts_matrix_summary_stats(
    counts_path: str,
    chunksize: int = 5000
) -> Dict:
    """
    Calculate summary statistics for a counts matrix without loading it entirely.

    Returns:
        Dictionary with summary stats (num_features, num_samples, etc.)
    """
    sep = detect_separator(counts_path)
    stats = {
        'num_features': 0,
        'num_samples': 0,
        'has_gene_name': False,
        'sample_names': []
    }

    try:
        # Read first chunk to get column info
        first_chunk = pd.read_csv(
            counts_path,
            sep=sep,
            index_col=0,
            nrows=1,
            compression='gzip' if is_gzipped(counts_path) else None
        )

        stats['num_samples'] = len(first_chunk.columns)
        stats['sample_names'] = list(first_chunk.columns)
        stats['has_gene_name'] = 'gene_name' in first_chunk.columns

        # Estimate number of features
        estimated_lines = get_file_line_count_estimate(counts_path)
        stats['num_features'] = max(1, estimated_lines - 1)  # Subtract header

    except Exception as e:
        print(f"Error calculating summary stats: {e}")

    return stats


def read_psi_matrix_for_gene(
    psi_path: str,
    gene_name: str,
    chunksize: int = 5000
) -> pd.DataFrame:
    """
    Read PSI matrix but only keep rows for junctions from a specific gene.
    Uses chunked reading for memory efficiency.

    Args:
        psi_path: Path to PSI matrix file
        gene_name: Gene name to filter for
        chunksize: Number of rows to read at a time

    Returns:
        DataFrame with only junctions from the specified gene
    """
    sep = detect_separator(psi_path)
    result_chunks = []

    try:
        # Read in chunks, filtering as we go
        for chunk in pd.read_csv(
            psi_path,
            sep=sep,
            index_col=0,
            chunksize=chunksize,
            compression='gzip' if is_gzipped(psi_path) else None,
            low_memory=True
        ):
            # Filter for junctions from this gene (gene_name is first part of junction_id)
            mask = chunk.index.astype(str).str.startswith(f'{gene_name}_')
            if mask.any():
                result_chunks.append(chunk[mask])

        if result_chunks:
            return pd.concat(result_chunks)
        else:
            return pd.DataFrame()

    except Exception as e:
        print(f"Error reading PSI matrix (chunked): {e}")
        return pd.DataFrame()


def validate_counts_matrix_format(counts_path: str) -> Tuple[bool, str]:
    """
    Validate that a counts matrix has the expected format.

    Expected format:
    - First column: 'transcript_id' (transcript identifiers)
    - Second column: 'gene_name' (gene names, required for filtering)
    - Subsequent columns: {sample_id}_{tissue}_{count_type} format
      where count_type is one of: 'count', 'counts', 'cpm', 'tpm'

    Returns:
        (is_valid, error_message)
    """
    try:
        sep = detect_separator(counts_path)

        # Read just the first few rows
        df = pd.read_csv(
            counts_path,
            sep=sep,
            nrows=5,
            compression='gzip' if is_gzipped(counts_path) else None
        )

        if df.empty:
            return False, "File appears to be empty"

        if len(df.columns) < 3:
            return False, "File must have at least 3 columns (transcript_id + gene_name + at least 1 sample)"

        # Check if first column is named 'transcript_id'
        first_col = df.columns[0]
        if first_col != 'transcript_id':
            return False, (
                f"First column must be named 'transcript_id', found: '{first_col}'. "
                f"Please ensure the first column header is exactly 'transcript_id'."
            )

        # Check if second column is named 'gene_name'
        second_col = df.columns[1]
        if second_col != 'gene_name':
            return False, (
                f"Second column must be named 'gene_name', found: '{second_col}'. "
                f"Please ensure the second column header is exactly 'gene_name'."
            )

        # Validate that remaining columns follow the expected naming convention
        invalid_columns = []
        for col in df.columns[2:]:  # Skip first two columns (transcript_id, gene_name)
            parsed = parse_counts_column_name(col)
            if parsed is None:
                invalid_columns.append(col)

        if invalid_columns:
            example_invalid = invalid_columns[0]
            return False, (
                f"Invalid column name format: '{example_invalid}'. "
                f"Columns must follow format: {{sample_id}}_{{tissue}}_{{count_type}}, "
                f"where count_type is 'count', 'counts', 'cpm', or 'tpm'. "
                f"Examples: 'ENCFF427JDY_HepG2_counts', 'Sample1_K562_tpm', 'Jurkat261013_Jurkat_cpm'"
            )

        return True, ""

    except Exception as e:
        return False, f"Error reading file: {str(e)}"
