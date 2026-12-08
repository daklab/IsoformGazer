"""
User Data Parsing Module

This module handles parsing and extraction of gene information from user-uploaded files.
It provides memory-efficient functions for extracting gene names and gene-specific content
from GTF/GFF files and counts matrices.

Clean code principles:
- Single Responsibility: Each function does one thing well
- Separation of Concerns: Parsing logic separated from processing and visualization
- DRY: Reusable functions for common operations
- Clear naming: Function names clearly describe their purpose
"""

import os
from typing import Set, Dict, Optional
from data_loading_utils import extract_genes_from_counts_chunked


class UserDataCache:
    """
    Centralized cache management for user data parsing results.

    Provides thread-safe caching for parsed gene data and GTF structures.
    """

    def __init__(self):
        self._gene_cache: Dict[str, Dict] = {}
        self._structure_cache: Dict[str, object] = {}

    def get_gene_data(self, cache_key: str) -> Optional[Dict]:
        """Retrieve cached gene data."""
        return self._gene_cache.get(cache_key)

    def set_gene_data(self, cache_key: str, data: Dict) -> None:
        """Store gene data in cache."""
        self._gene_cache[cache_key] = data
        print(f"[CACHE] Stored parsed data for key {cache_key}")

    def get_structure_data(self, cache_key: str) -> Optional[object]:
        """Retrieve cached structure data."""
        return self._structure_cache.get(cache_key)

    def set_structure_data(self, cache_key: str, data: object) -> None:
        """Store structure data in cache."""
        self._structure_cache[cache_key] = data

    def clear_all(self) -> None:
        """Clear all cached data."""
        self._gene_cache.clear()
        self._structure_cache.clear()
        print("[CACHE] Cleared all user data caches")

    def has_gene_data(self, cache_key: str) -> bool:
        """Check if gene data exists in cache."""
        return cache_key in self._gene_cache

    def has_structure_data(self, cache_key: str) -> bool:
        """Check if structure data exists in cache."""
        return cache_key in self._structure_cache


# Global cache instance
_cache = UserDataCache()


def get_cache() -> UserDataCache:
    """Get the global cache instance."""
    return _cache


def extract_genes_from_gtf(gtf_path: str) -> Set[str]:
    """
    Extract unique gene names from GTF/GFF file.

    This function streams through the file line by line to avoid loading
    the entire file into memory.

    Args:
        gtf_path: Path to the GTF/GFF file

    Returns:
        Set of unique gene names found in the file

    Example:
        >>> genes = extract_genes_from_gtf('/path/to/data.gtf')
        >>> print(f"Found {len(genes)} unique genes")
    """
    genes = set()

    try:
        with open(gtf_path, 'r') as f:
            for line in f:
                # Skip comment lines
                if line.startswith('#'):
                    continue

                # Only process lines that mention gene_name
                if '\tgene_name' not in line and 'gene_name "' not in line:
                    continue

                # Extract gene_name from attributes column
                parts = line.strip().split('\t')
                if len(parts) >= 9:
                    attrs = parts[8]
                    gene_name = _extract_attribute_value(attrs, 'gene_name')
                    if gene_name:
                        genes.add(gene_name)

    except FileNotFoundError:
        print(f"[ERROR] GTF file not found: {gtf_path}")
    except PermissionError:
        print(f"[ERROR] Permission denied reading GTF file: {gtf_path}")
    except Exception as e:
        print(f"[ERROR] Error extracting genes from GTF: {e}")
        import traceback
        traceback.print_exc()

    return genes


def extract_genes_from_counts_matrix(counts_path: str, gene_col: str = 'gene_name') -> Set[str]:
    """
    Extract unique gene names from counts matrix using memory-efficient chunked reading.

    This function uses chunked reading to handle large files (up to 5GB) without
    loading the entire file into memory.

    Args:
        counts_path: Path to the counts matrix file (CSV, TSV, or gzipped)
        gene_col: Name of the column containing gene names

    Returns:
        Set of unique gene names found in the matrix

    Example:
        >>> genes = extract_genes_from_counts_matrix('/path/to/counts.tsv')
        >>> print(f"Found {len(genes)} unique genes")
    """
    return extract_genes_from_counts_chunked(
        counts_path,
        gene_col=gene_col,
        chunksize=10000
    )


def extract_gene_gtf_content(gtf_path: str, gene_name: str) -> str:
    """
    Extract only GTF lines for a specific gene.

    This function efficiently streams through the file once and only keeps
    lines relevant to the specified gene, minimizing memory usage.

    Args:
        gtf_path: Path to the GTF/GFF file
        gene_name: Name of the gene to extract

    Returns:
        String containing all GTF lines for the specified gene (including headers)

    Example:
        >>> gene_gtf = extract_gene_gtf_content('/path/to/data.gtf', 'LRP2')
        >>> print(f"Extracted {gene_gtf.count(chr(10))} lines for LRP2")
    """
    gene_lines = []
    header_lines = []

    try:
        with open(gtf_path, 'r') as f:
            for line in f:
                # Collect header lines (only at the start)
                if line.startswith('#'):
                    if not gene_lines:  # Only keep headers before any gene data
                        header_lines.append(line)
                    continue

                # Check if line contains the target gene
                if f'gene_name "{gene_name}"' in line:
                    gene_lines.append(line)

        # Combine headers and gene lines
        if gene_lines:
            return ''.join(header_lines + gene_lines)
        else:
            return ''

    except FileNotFoundError:
        print(f"[ERROR] GTF file not found: {gtf_path}")
        return ''
    except PermissionError:
        print(f"[ERROR] Permission denied reading GTF file: {gtf_path}")
        return ''
    except Exception as e:
        print(f"[ERROR] Error extracting gene GTF content: {e}")
        import traceback
        traceback.print_exc()
        return ''


def parse_gene_gtf_cached(gtf_path: str, gene_name: str, parse_function) -> Dict:
    """
    Parse GTF for a specific gene with caching.

    This function first checks if the result is already cached. If not, it extracts
    only the relevant lines for the gene and parses them.

    Args:
        gtf_path: Path to the GTF/GFF file
        gene_name: Name of the gene to parse
        parse_function: Function to use for parsing GTF content
                       (e.g., parse_gtf_and_calculate_hashes from isoform_utils)

    Returns:
        Dictionary containing parsed transcript data:
        {
            'results': List of parsed transcript records,
            'merged_transcripts': Dict of merged transcript information,
            'has_merges': Boolean indicating if any transcripts were merged
        }

    Example:
        >>> from isoform_utils import parse_gtf_and_calculate_hashes
        >>> result = parse_gene_gtf_cached('/path/to/data.gtf', 'LRP2', parse_gtf_and_calculate_hashes)
        >>> print(f"Found {len(result['results'])} transcripts for LRP2")
    """
    cache = get_cache()
    cache_key = f"{gtf_path}:{gene_name}"

    # Check cache first
    cached_data = cache.get_gene_data(cache_key)
    if cached_data is not None:
        print(f"[CACHE HIT] Using cached data for gene {gene_name}")
        return cached_data

    print(f"[CACHE MISS] Parsing GTF for gene {gene_name}...")

    # Extract only lines for this gene
    gene_gtf_content = extract_gene_gtf_content(gtf_path, gene_name)

    # Handle case where gene is not found
    if not gene_gtf_content:
        print(f"[WARNING] No data found for gene {gene_name} in {gtf_path}")
        empty_result = {
            'results': [],
            'merged_transcripts': {},
            'has_merges': False
        }
        cache.set_gene_data(cache_key, empty_result)
        return empty_result

    # Parse the filtered content
    parse_result = parse_function(gene_gtf_content)

    # Cache and return
    cache.set_gene_data(cache_key, parse_result)
    num_transcripts = len(parse_result.get('results', []))
    print(f"[CACHE] Stored parsed data for gene {gene_name} ({num_transcripts} transcripts)")

    return parse_result


def validate_gtf_file(gtf_path: str) -> tuple[bool, str]:
    """
    Validate that a GTF/GFF file has the expected format.

    Args:
        gtf_path: Path to the GTF/GFF file

    Returns:
        Tuple of (is_valid, error_message)

    Example:
        >>> is_valid, error = validate_gtf_file('/path/to/data.gtf')
        >>> if not is_valid:
        ...     print(f"Invalid GTF file: {error}")
    """
    if not os.path.exists(gtf_path):
        return False, f"File does not exist: {gtf_path}"

    if not os.path.isfile(gtf_path):
        return False, f"Path is not a file: {gtf_path}"

    try:
        with open(gtf_path, 'r') as f:
            # Read first few non-comment lines
            line_count = 0
            for line in f:
                if line.startswith('#'):
                    continue

                line_count += 1
                parts = line.strip().split('\t')

                # GTF/GFF should have 9 tab-separated columns
                if len(parts) != 9:
                    return False, f"Invalid GTF format: expected 9 columns, found {len(parts)}"

                # Check if we have enough lines to validate
                if line_count >= 5:
                    break

            if line_count == 0:
                return False, "File appears to be empty (no data lines found)"

            return True, ""

    except Exception as e:
        return False, f"Error reading file: {str(e)}"


# Helper Functions
# ----------------

def _extract_attribute_value(attributes: str, key: str) -> Optional[str]:
    """
    Extract a specific attribute value from GTF attributes string.

    Args:
        attributes: The attributes column from a GTF line
        key: The attribute key to extract (e.g., 'gene_name')

    Returns:
        The attribute value if found, None otherwise

    Example:
        >>> attrs = 'gene_id "ENSG123"; gene_name "LRP2"; transcript_id "ENST456";'
        >>> _extract_attribute_value(attrs, 'gene_name')
        'LRP2'
    """
    pattern = f'{key} "'
    if pattern not in attributes:
        return None

    start = attributes.find(pattern) + len(pattern)
    end = attributes.find('"', start)

    if end > start:
        return attributes[start:end]

    return None


def get_file_metadata(file_path: str) -> Dict[str, any]:
    """
    Get metadata about a user-uploaded file.

    Args:
        file_path: Path to the file

    Returns:
        Dictionary with file metadata (size, name, extension, etc.)
    """
    if not os.path.exists(file_path):
        return {}

    stat = os.stat(file_path)
    return {
        'filename': os.path.basename(file_path),
        'size_bytes': stat.st_size,
        'size_mb': round(stat.st_size / (1024 * 1024), 2),
        'extension': os.path.splitext(file_path)[1],
        'is_gzipped': file_path.endswith('.gz')
    }
