"""
User Data Processing Module

This module handles transformation and processing of user-uploaded data into formats
suitable for visualization and analysis in IsoformGazer.

Clean code principles:
- Single Responsibility: Each function has a clear, single purpose
- Separation of Concerns: Processing logic separated from parsing and visualization
- Type Hints: Clear function signatures for better IDE support
- Documentation: Comprehensive docstrings explaining parameters and return values
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dash.exceptions import PreventUpdate
import dash

from data_loading_utils import (
    read_counts_matrix_for_transcripts,
    read_psi_matrix_for_gene,
    process_counts_matrix_columns
)


class UserDataProcessor:
    """
    Processes user-uploaded data into formats suitable for IsoformGazer tables and visualizations.

    This class encapsulates all the business logic for transforming user data from raw files
    into the structured format expected by the visualization components.
    """

    def __init__(self, selected_gene: Optional[str] = None):
        """
        Initialize the processor with an optional gene filter.

        Args:
            selected_gene: Name of the gene to filter data for. If None, processes all genes.
        """
        self.selected_gene = selected_gene

    def process_structure_data(self, structure_data: Dict) -> Optional[Dict]:
        """
        Convert user-uploaded structure data into format for visualization.

        Args:
            structure_data: Dictionary containing uploaded structure file information
                          Should have keys like 'longread_structure_path' or 'shortread_structure_path'

        Returns:
            Dictionary with processed structure data, or None if invalid

        Example:
            >>> processor = UserDataProcessor(selected_gene='LRP2')
            >>> result = processor.process_structure_data({'longread_structure_path': '/path/to/file.gtf'})
        """
        if not structure_data:
            return None

        # Check for file paths (from dash-uploader)
        longread_path = structure_data.get('longread_structure_path')
        shortread_path = structure_data.get('shortread_structure_path')

        if not longread_path and not shortread_path:
            # Legacy check for old format
            if not structure_data.get('filename'):
                return None

        # Return indicator that data exists
        # The actual parsing happens in prepare_master_tables()
        return {
            'type': 'gtf',
            'data': structure_data,
            'has_data': True
        }

    def process_expression_data_for_clustergram(
        self,
        expression_data: Dict,
        data_type: str = 'longread'
    ) -> Optional[Dict]:
        """
        Convert user-uploaded expression data into format for clustergram visualization.

        Uses memory-efficient chunked reading to filter data by gene and avoid loading
        entire large files into memory.

        Args:
            expression_data: Dictionary containing uploaded expression file information
            data_type: Either 'longread' (TPM counts) or 'shortread' (PSI values)

        Returns:
            Dictionary containing:
                - 'data': pandas DataFrame with expression values
                - 'sample_info': List of sample metadata dictionaries
                - 'type': The data type ('longread' or 'shortread')

        Example:
            >>> processor = UserDataProcessor(selected_gene='LRP2')
            >>> result = processor.process_expression_data_for_clustergram(
            ...     {'longread_counts_path': '/path/to/counts.tsv'},
            ...     data_type='longread'
            ... )
        """
        if not expression_data:
            return None

        # Check for file paths (from dash-uploader)
        counts_path = self._get_counts_path(expression_data, data_type)

        if counts_path and os.path.exists(counts_path):
            return self._process_counts_file(counts_path, data_type)

        # Legacy format check
        return self._process_legacy_format(expression_data, data_type)

    def prepare_master_tables(
        self,
        mode: str,
        structure_data: Optional[Dict],
        longread_data: Optional[Dict],
        shortread_data: Optional[Dict],
        parse_gtf_function
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Convert user uploaded data into master table format.

        This is the main entry point for transforming raw uploaded files into
        the isoform and junction table data structures.

        Args:
            mode: Mode of operation ('custom' for user data, 'database' for built-in data)
            structure_data: Dictionary with structure file paths
            longread_data: Dictionary with long-read expression file paths
            shortread_data: Dictionary with short-read expression file paths
            parse_gtf_function: Function to use for parsing GTF files
                              (e.g., parse_gtf_and_calculate_hashes from isoform_utils)

        Returns:
            Tuple of (isoform_table_data, junction_table_data)
            Each is a list of dictionaries representing table rows

        Example:
            >>> from isoform_utils import parse_gtf_and_calculate_hashes
            >>> processor = UserDataProcessor(selected_gene='LRP2')
            >>> isoforms, junctions = processor.prepare_master_tables(
            ...     mode='custom',
            ...     structure_data={'longread_structure_path': '/path/to/file.gtf'},
            ...     longread_data={'longread_counts_path': '/path/to/counts.tsv'},
            ...     shortread_data=None,
            ...     parse_gtf_function=parse_gtf_and_calculate_hashes
            ... )
        """
        if mode != 'custom':
            # In database mode, let database callbacks handle it
            raise PreventUpdate

        if not self.selected_gene:
            # No gene selected yet, can't filter data
            return [], []

        isoform_table_data = []
        junction_table_data = []

        # Process long-read structure data for isoforms
        isoform_table_data = self._process_longread_structure(
            structure_data,
            longread_data,
            parse_gtf_function
        )

        # Process short-read expression data for junctions
        junction_table_data = self._process_shortread_psi(shortread_data)

        return isoform_table_data, junction_table_data

    # Private Helper Methods
    # -----------------------

    def _get_counts_path(self, expression_data: Dict, data_type: str) -> Optional[str]:
        """Get the appropriate counts file path based on data type."""
        if data_type == 'longread':
            return expression_data.get('longread_counts_path')
        else:
            return expression_data.get('shortread_counts_path')

    def _process_counts_file(self, counts_path: str, data_type: str) -> Optional[Dict]:
        """
        Process counts file with memory-efficient chunked reading.

        This method:
        1. Reads the counts matrix (filtered by gene if specified)
        2. Parses column names to extract sample metadata
        3. Normalizes raw counts to CPM if needed (done by read_counts_matrix_for_transcripts)
        """
        try:
            if data_type == 'shortread' and self.selected_gene:
                # For short-read PSI data, filter by gene
                print(f"[MEMORY-EFFICIENT] Reading PSI matrix for gene {self.selected_gene} (clustergram)")
                df = read_psi_matrix_for_gene(counts_path, self.selected_gene, chunksize=5000)
                # PSI data doesn't need normalization
                column_metadata = {}

            elif self.selected_gene:
                # For long-read counts, filter by gene_name column
                print(f"[MEMORY-EFFICIENT] Reading counts matrix for gene {self.selected_gene} (clustergram)")
                df = self._read_longread_counts_for_gene(counts_path)

                # Parse column names and normalize counts (if needed)
                # Note: normalization is now handled by read_counts_matrix_for_transcripts in _add_expression_data
                # For clustergram, we'll process columns here
                if not df.empty:
                    df, column_metadata = process_counts_matrix_columns(df)
                else:
                    column_metadata = {}

            else:
                # No gene specified - load sample as fallback
                print("[WARNING] No gene specified for clustergram - loading first 1000 rows as sample")
                from data_loading_utils import detect_separator
                sep = detect_separator(counts_path)
                df = pd.read_csv(counts_path, sep=sep, index_col=0, nrows=1000, low_memory=True)

                # Process columns
                if not df.empty:
                    df, column_metadata = process_counts_matrix_columns(df)
                else:
                    column_metadata = {}

            if df.empty:
                return None

            # Extract sample info from column metadata
            # For columns with parsed metadata, use sample_id and tissue
            # For columns without metadata (e.g., gene_name), skip them
            sample_info = []
            for col in df.columns:
                if col in ['gene_name', 'gene_id', 'transcript_id']:
                    continue

                if col in column_metadata:
                    meta = column_metadata[col]
                    sample_info.append({
                        'sample': meta['sample_id'],
                        'tissue': meta['tissue'],
                        'tissue_or_celltype': meta['tissue'],
                        'column': col,
                        'count_type': meta['count_type'],
                        'was_normalized': meta.get('was_normalized', False)
                    })
                else:
                    # Fallback for columns that couldn't be parsed
                    sample_info.append({
                        'sample': col,
                        'tissue': col,
                        'tissue_or_celltype': col,
                        'column': col
                    })

            return {
                'data': df,
                'sample_info': sample_info,
                'type': data_type,
                'column_metadata': column_metadata
            }

        except Exception as e:
            print(f"Error reading counts file {counts_path}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _read_longread_counts_for_gene(self, counts_path: str) -> pd.DataFrame:
        """
        Read long-read counts matrix filtered by gene using chunked reading.

        Expects counts matrix format:
        - Column 1: transcript_id (index)
        - Column 2: gene_name (required for filtering)
        - Remaining columns: expression data in format {sample_id}_{tissue}_{count_type}

        Args:
            counts_path: Path to the counts matrix file

        Returns:
            DataFrame with transcripts for the selected gene
        """
        from data_loading_utils import detect_separator, is_gzipped

        chunks = []
        sep = detect_separator(counts_path)

        for chunk in pd.read_csv(
            counts_path,
            sep=sep,
            chunksize=5000,
            index_col=0,
            low_memory=True,
            compression='gzip' if is_gzipped(counts_path) else None
        ):
            # Filter for the selected gene using gene_name column
            if 'gene_name' not in chunk.columns:
                raise ValueError(
                    f"Counts matrix must have a 'gene_name' column. "
                    f"Found columns: {list(chunk.columns[:10])}"
                )

            filtered = chunk[chunk['gene_name'] == self.selected_gene]
            if not filtered.empty:
                chunks.append(filtered)

        return pd.concat(chunks) if chunks else pd.DataFrame()

    def _process_legacy_format(self, expression_data: Dict, data_type: str) -> Optional[Dict]:
        """Process legacy format expression data."""
        data_dict = expression_data.get('data', {})
        if not data_dict:
            return None

        # data_dict has 'index', 'columns', and 'data' keys from to_dict('split')
        df = pd.DataFrame(
            data=data_dict['data'],
            index=data_dict['index'],
            columns=data_dict['columns']
        )

        sample_info = expression_data.get('sample_info', [])

        return {
            'data': df,
            'sample_info': sample_info,
            'type': data_type
        }

    def _process_longread_structure(
        self,
        structure_data: Optional[Dict],
        longread_data: Optional[Dict],
        parse_gtf_function
    ) -> List[Dict]:
        """
        Process long-read structure GTF file to create isoform table data.

        Returns:
            List of isoform table rows
        """
        from user_data_parsing import parse_gene_gtf_cached

        isoform_table_data = []

        # Get GTF file path
        longread_gtf_path = structure_data.get('longread_structure_path') if structure_data else None

        if not longread_gtf_path or not os.path.exists(longread_gtf_path):
            return isoform_table_data

        try:
            # Use efficient cached parsing for the specific gene only
            parse_result = parse_gene_gtf_cached(
                longread_gtf_path,
                self.selected_gene,
                parse_gtf_function
            )
            results = parse_result.get('results', [])

            # Process transcripts for the selected gene
            for result in results:
                row = self._create_isoform_row(result, len(isoform_table_data))
                isoform_table_data.append(row)

            # Add expression data if available
            self._add_expression_data(isoform_table_data, longread_data)

            # Sort by TPM and update rankings
            isoform_table_data = self._sort_and_rank_isoforms(isoform_table_data)

        except Exception as e:
            print(f"Error parsing GTF file: {e}")
            import traceback
            traceback.print_exc()

        return isoform_table_data

    def _create_isoform_row(self, result: Dict, current_count: int) -> Dict:
        """Create a single isoform table row from parsed GTF result."""
        gene_id = result.get('gene_id', '')
        transcript_id = result.get('transcript_id', '')
        exon_count = result.get('exon_count', 0)

        # Extract gene name from gene_id
        gene_name = gene_id.split('.')[0] if '.' in gene_id else gene_id

        # Check if transcript is annotated (starts with ENST or other known prefixes)
        is_annotated = 1 if transcript_id.startswith(('ENST', 'ENSMUST')) else 0
        has_novel_junction = 0 if is_annotated else 1

        return {
            'id': current_count + 1,
            'gene': gene_name,
            'gene_id': gene_id,
            'gene_name': gene_name,
            'transcript': transcript_id,
            'transcript_name': transcript_id,
            'isoform_annotated': is_annotated,
            'isoform_average_tpm': 0.0,
            'isoform_total_tpm': 0.0,
            'isoform_number_of_exons': exon_count,
            'novel_junction': has_novel_junction,
            'isoform_category': 'Unknown',
            'isoform_canonical': 0,
            'isoform_max_ratio': 0.0,
            'isoform_min_ratio': 0.0,
            'isoform_prob': 0.0,
            'gene_potential': 0,
            'gene_perplexity': 0.0,
            'gene_protein_category': 'Unknown',
            'gene_average_tpm': 0.0,
            'isoform_ranking_within_gene': current_count + 1,
            'isoform_effective': 1,
            'gene_expressed_samples': 0,
            'isoform_ratio_sd': 0.0
        }

    def _add_expression_data(self, isoform_table_data: List[Dict], longread_data: Optional[Dict]) -> None:
        """Add expression values to isoform table data (modifies in place)."""
        longread_counts_path = longread_data.get('longread_counts_path') if longread_data else None

        if not longread_counts_path or not os.path.exists(longread_counts_path):
            return

        if not isoform_table_data:
            return

        try:
            # Extract transcript IDs we need
            transcript_ids = [row['transcript'] for row in isoform_table_data]

            # Use memory-efficient chunked reading
            print(f"[MEMORY-EFFICIENT] Reading counts for {len(transcript_ids)} transcripts from {longread_counts_path}")
            df = read_counts_matrix_for_transcripts(
                longread_counts_path,
                transcript_ids,
                chunksize=5000
            )

            # Calculate average TPM for each transcript
            if not df.empty:
                for row in isoform_table_data:
                    transcript_id = row['transcript']
                    if transcript_id in df.index:
                        # Get all numeric columns (expression values)
                        numeric_cols = df.select_dtypes(include=[np.number]).columns
                        if len(numeric_cols) > 0:
                            values = df.loc[transcript_id, numeric_cols]
                            row['isoform_average_tpm'] = float(values.mean())
                            row['isoform_total_tpm'] = float(values.sum())
                            row['gene_expressed_samples'] = int((values > 0).sum())

                print(f"[MEMORY-EFFICIENT] Successfully loaded expression data for {len(df)} transcripts")

        except Exception as e:
            print(f"Error reading counts matrix: {e}")

    def _sort_and_rank_isoforms(self, isoform_table_data: List[Dict]) -> List[Dict]:
        """Sort isoforms by TPM and update their rankings."""
        # Sort by average TPM (descending)
        sorted_data = sorted(
            isoform_table_data,
            key=lambda x: x['isoform_average_tpm'],
            reverse=True
        )

        # Update rankings and IDs
        for i, row in enumerate(sorted_data):
            row['isoform_ranking_within_gene'] = i + 1
            row['id'] = i + 1

        return sorted_data

    def _process_shortread_psi(self, shortread_data: Optional[Dict]) -> List[Dict]:
        """
        Process short-read PSI matrix to create junction table data.

        Returns:
            List of junction table rows
        """
        junction_table_data = []

        shortread_counts_path = shortread_data.get('shortread_counts_path') if shortread_data else None

        if not shortread_counts_path or not os.path.exists(shortread_counts_path):
            return junction_table_data

        if not self.selected_gene:
            return junction_table_data

        try:
            # Use memory-efficient chunked reading
            print(f"[MEMORY-EFFICIENT] Reading PSI values for gene {self.selected_gene} from {shortread_counts_path}")
            df = read_psi_matrix_for_gene(
                shortread_counts_path,
                self.selected_gene,
                chunksize=5000
            )

            # Process junctions from the filtered data
            if not df.empty:
                for junction_id in df.index:
                    row = self._create_junction_row(junction_id, df, len(junction_table_data))
                    junction_table_data.append(row)

                print(f"[MEMORY-EFFICIENT] Successfully loaded {len(df)} junctions for {self.selected_gene}")

            # Sort by PSI and update IDs
            junction_table_data = self._sort_junctions(junction_table_data)

        except Exception as e:
            print(f"Error reading junction PSI matrix: {e}")

        return junction_table_data

    def _create_junction_row(self, junction_id: str, df: pd.DataFrame, current_count: int) -> Dict:
        """Create a single junction table row."""
        # Extract gene from junction_id (first part before underscore)
        parts = str(junction_id).split('_')
        gene_name = parts[0] if parts else 'Unknown'

        # Get all numeric columns (PSI values)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            values = df.loc[junction_id, numeric_cols]
            avg_psi = float(values.mean())
        else:
            avg_psi = 0.0

        return {
            'id': current_count + 1,
            'gene_name': gene_name,
            'gene_id': gene_name,
            'event_id': f'{gene_name}_event_{current_count + 1}',
            'junction_id': junction_id,
            'junction_id_index': current_count + 1,
            'junction_average_psi': avg_psi,
            'matched_transcript_ids': ''
        }

    def _sort_junctions(self, junction_table_data: List[Dict]) -> List[Dict]:
        """Sort junctions by average PSI and update IDs."""
        sorted_data = sorted(
            junction_table_data,
            key=lambda x: x['junction_average_psi'],
            reverse=True
        )

        # Update IDs
        for i, row in enumerate(sorted_data):
            row['id'] = i + 1

        return sorted_data


# Convenience Functions
# --------------------

def process_user_structure_data_for_visualization(structure_data: Dict) -> Optional[Dict]:
    """
    Convenience function for processing structure data.

    Args:
        structure_data: Dictionary containing uploaded structure file information

    Returns:
        Processed structure data dictionary or None
    """
    processor = UserDataProcessor()
    return processor.process_structure_data(structure_data)


def process_user_expression_data_for_clustergram(
    expression_data: Dict,
    data_type: str = 'longread',
    selected_gene: Optional[str] = None
) -> Optional[Dict]:
    """
    Convenience function for processing expression data.

    Args:
        expression_data: Dictionary containing uploaded expression file information
        data_type: Either 'longread' or 'shortread'
        selected_gene: Gene to filter data for

    Returns:
        Processed expression data dictionary or None
    """
    processor = UserDataProcessor(selected_gene=selected_gene)
    return processor.process_expression_data_for_clustergram(expression_data, data_type)


def prepare_user_data_for_master_tables(
    mode: str,
    structure_data: Optional[Dict],
    longread_data: Optional[Dict],
    shortread_data: Optional[Dict],
    selected_gene: Optional[str],
    parse_gtf_function
) -> Tuple[List[Dict], List[Dict]]:
    """
    Convenience function for preparing master tables from user data.

    Args:
        mode: Operation mode ('custom' or 'database')
        structure_data: Structure file information
        longread_data: Long-read expression file information
        shortread_data: Short-read expression file information
        selected_gene: Gene to filter for
        parse_gtf_function: Function for parsing GTF files

    Returns:
        Tuple of (isoform_table_data, junction_table_data)
    """
    processor = UserDataProcessor(selected_gene=selected_gene)
    return processor.prepare_master_tables(
        mode,
        structure_data,
        longread_data,
        shortread_data,
        parse_gtf_function
    )
