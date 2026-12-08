"""
Preprocessing script to convert counts matrices to IsoformGazer-compatible format.

This script:
1. Reads existing counts matrices with metadata columns
2. Extracts transcript_id and expression columns (counts/cpm/tpm)
3. Reformats column names to: {sample_id}_{tissue}_{count_type}
4. Outputs IsoformGazer-compatible matrix

Usage:
    python 261023_prepare_counts_matrix.py input_file.txt output_file.txt [--tissue-col COLUMN]

    Or for files with tissue_sampleid_type format:
    python 261023_prepare_counts_matrix.py input_file.txt output_file.txt --flip-format
"""

import pandas as pd
import sys
import argparse
import os
import re


def identify_metadata_columns(df):
    """
    Identify metadata columns (non-expression columns).

    Expression columns typically end with _counts, _cpm, or _tpm.
    """
    metadata_cols = []
    expression_cols = []

    for col in df.columns:
        if col.endswith(('_counts', '_cpm', '_tpm', '_count')):
            expression_cols.append(col)
        else:
            metadata_cols.append(col)

    return metadata_cols, expression_cols


def parse_column_name(col_name):
    """
    Parse column name to extract components.

    Handles two formats:
    1. {tissue}_{sample_id}_{type} (e.g., HepG2_ENCFF427JDY_counts)
    2. {sample_id}_{type} (e.g., ENCFF427JDY_counts)
    """
    parts = col_name.split('_')

    # Check if it ends with a count type
    if parts[-1] in ['counts', 'count', 'cpm', 'tpm']:
        count_type = parts[-1]

        # If there are 3+ parts, assume first is tissue
        if len(parts) >= 3:
            tissue = parts[0]
            sample_id = '_'.join(parts[1:-1])
            return {
                'tissue': tissue,
                'sample_id': sample_id,
                'count_type': count_type,
                'format': 'tissue_sample_type'
            }
        # If only 2 parts, just sample_id and type
        elif len(parts) == 2:
            sample_id = parts[0]
            return {
                'tissue': None,
                'sample_id': sample_id,
                'count_type': count_type,
                'format': 'sample_type'
            }

    return None


def reformat_columns_flip(expression_cols):
    """
    Reformat columns from {tissue}_{sample_id}_{type} to {sample_id}_{tissue}_{type}.
    """
    renamed_cols = {}

    for col in expression_cols:
        parsed = parse_column_name(col)

        if parsed and parsed['format'] == 'tissue_sample_type':
            # Flip to sample_tissue_type
            new_name = f"{parsed['sample_id']}_{parsed['tissue']}_{parsed['count_type']}"
            renamed_cols[col] = new_name
            print(f"  {col} -> {new_name}")
        else:
            # Keep as is if can't parse or already in correct format
            renamed_cols[col] = col
            print(f"  {col} -> {col} (unchanged)")

    return renamed_cols


def load_tissue_mapping(mapping_file):
    """
    Load tissue mapping from CSV file.

    Expected format:
    - Sample_id column with format "{sample_id}.{cell_type}"
    - Organ column with tissue/organ name

    Returns dict mapping sample_id -> tissue/organ
    """
    print(f"\nLoading tissue mapping from: {mapping_file}")
    mapping_df = pd.read_csv(mapping_file)

    tissue_map = {}
    for _, row in mapping_df.iterrows():
        sample_full = row['Sample_id']
        # Extract sample ID (part before the '.')
        sample_id = sample_full.split('.')[0]
        tissue = row['Organ']
        tissue_map[sample_id] = tissue

    print(f"Loaded {len(tissue_map)} sample-to-tissue mappings")
    return tissue_map


def reformat_columns_with_tissue(expression_cols, tissue_name):
    """
    Reformat columns from {sample_id}_{type} to {sample_id}_{tissue}_{type}.
    """
    renamed_cols = {}

    for col in expression_cols:
        parsed = parse_column_name(col)

        if parsed and parsed['format'] == 'sample_type':
            # Add tissue name
            new_name = f"{parsed['sample_id']}_{tissue_name}_{parsed['count_type']}"
            renamed_cols[col] = new_name
            print(f"  {col} -> {new_name}")
        else:
            # Keep as is
            renamed_cols[col] = col
            print(f"  {col} -> {col} (unchanged)")

    return renamed_cols


def reformat_columns_with_mapping(expression_cols, tissue_map):
    """
    Reformat columns from {sample_id}_{type} to {sample_id}_{tissue}_{type}
    using a mapping dictionary.
    """
    renamed_cols = {}
    missing_samples = []

    for col in expression_cols:
        parsed = parse_column_name(col)

        if parsed and parsed['format'] == 'sample_type':
            sample_id = parsed['sample_id']

            # Look up tissue in mapping
            if sample_id in tissue_map:
                tissue = tissue_map[sample_id]
                new_name = f"{sample_id}_{tissue}_{parsed['count_type']}"
                renamed_cols[col] = new_name
                print(f"  {col} -> {new_name} (tissue: {tissue})")
            else:
                # Sample not in mapping - keep as is but warn
                renamed_cols[col] = col
                missing_samples.append(sample_id)
                print(f"  {col} -> {col} (WARNING: sample not in mapping)")
        else:
            # Keep as is
            renamed_cols[col] = col
            print(f"  {col} -> {col} (unchanged)")

    if missing_samples:
        print(f"\n[WARNING] {len(missing_samples)} samples not found in mapping:")
        for sample in missing_samples[:10]:  # Show first 10
            print(f"  - {sample}")
        if len(missing_samples) > 10:
            print(f"  ... and {len(missing_samples) - 10} more")

    return renamed_cols


def convert_counts_matrix(input_file, output_file, flip_format=False, tissue_name=None,
                         tissue_mapping_file=None, keep_metadata_cols=None):
    """
    Convert counts matrix to IsoformGazer format.

    Args:
        input_file: Path to input counts matrix
        output_file: Path to output file
        flip_format: If True, flip from tissue_sample_type to sample_tissue_type
        tissue_name: Tissue name to add if columns don't have tissue info
        tissue_mapping_file: Path to CSV with sample-to-tissue mapping
        keep_metadata_cols: List of metadata columns to keep (besides transcript_id)
    """
    print(f"\nReading input file: {input_file}")
    df = pd.read_csv(input_file, sep='\t', low_memory=False)

    print(f"Input shape: {df.shape}")
    print(f"Columns: {len(df.columns)}")

    # Identify metadata vs expression columns
    metadata_cols, expression_cols = identify_metadata_columns(df)

    print(f"\nFound {len(metadata_cols)} metadata columns")
    print(f"Found {len(expression_cols)} expression columns")

    # Check if transcript_id column exists
    if 'transcript_id' not in df.columns:
        raise ValueError("Input file must have a 'transcript_id' column")

    # Determine which metadata columns to keep
    # Always keep transcript_id and gene_name (required for IsoformGazer)
    if keep_metadata_cols is None:
        # Default: keep transcript_id and gene_name
        cols_to_keep = ['transcript_id']
        if 'gene_name' in df.columns:
            cols_to_keep.append('gene_name')
    else:
        cols_to_keep = ['transcript_id']
        if 'gene_name' in df.columns and 'gene_name' not in keep_metadata_cols:
            cols_to_keep.append('gene_name')
        cols_to_keep.extend([c for c in keep_metadata_cols if c in df.columns and c != 'transcript_id'])

    # Reformat expression column names
    print(f"\nReformatting column names:")

    if flip_format:
        renamed_cols = reformat_columns_flip(expression_cols)
    elif tissue_mapping_file:
        tissue_map = load_tissue_mapping(tissue_mapping_file)
        renamed_cols = reformat_columns_with_mapping(expression_cols, tissue_map)
    elif tissue_name:
        renamed_cols = reformat_columns_with_tissue(expression_cols, tissue_name)
    else:
        raise ValueError("Must specify either --flip-format, --tissue-name, or --tissue-mapping")

    # Create output dataframe
    output_df = df[cols_to_keep].copy()

    # Add renamed expression columns
    for old_col, new_col in renamed_cols.items():
        output_df[new_col] = df[old_col]

    # Normalize 'counts' to 'count' in column names for consistency
    output_df.columns = [col.replace('_counts', '_count') if col.endswith('_counts') else col
                         for col in output_df.columns]

    print(f"\nOutput shape: {output_df.shape}")
    print(f"Output columns: {len(output_df.columns)}")

    # Save output
    print(f"\nSaving to: {output_file}")
    output_df.to_csv(output_file, sep='\t', index=False)

    print(f"\n[SUCCESS] Conversion complete!")
    print(f"Output file: {output_file}")

    # Validate output
    from src.isoformgazer.data_loading_utils import validate_counts_matrix_format
    print(f"\nValidating output format...")
    is_valid, error = validate_counts_matrix_format(output_file)

    if is_valid:
        print("[PASS] Output file is IsoformGazer-compatible!")
    else:
        print(f"[WARN] Validation warning: {error}")
        print("You may need to manually adjust the output file.")

    return output_df


def main():
    parser = argparse.ArgumentParser(
        description='Convert counts matrix to IsoformGazer-compatible format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Flip format from tissue_sample_type to sample_tissue_type:
  python prepare_counts_matrix.py input.txt output.txt --flip-format

  # Add tissue name to sample_type format:
  python prepare_counts_matrix.py input.txt output.txt --tissue-name HepG2

  # Keep additional metadata columns:
  python prepare_counts_matrix.py input.txt output.txt --flip-format \\
      --keep-cols gene_name,gene_type
"""
    )

    parser.add_argument('input_file', help='Input counts matrix file')
    parser.add_argument('output_file', help='Output counts matrix file')
    parser.add_argument('--flip-format', action='store_true',
                       help='Flip from tissue_sample_type to sample_tissue_type format')
    parser.add_argument('--tissue-name', type=str,
                       help='Tissue name to add for columns without tissue info')
    parser.add_argument('--tissue-mapping', type=str,
                       help='Path to CSV file with sample-to-tissue mapping')
    parser.add_argument('--keep-cols', type=str,
                       help='Comma-separated list of metadata columns to keep (besides transcript_id)')

    args = parser.parse_args()

    # Check that at least one transformation is specified
    if not args.flip_format and not args.tissue_name and not args.tissue_mapping:
        parser.error("Must specify either --flip-format, --tissue-name, or --tissue-mapping")

    # Parse keep_cols if provided
    keep_metadata_cols = None
    if args.keep_cols:
        keep_metadata_cols = [c.strip() for c in args.keep_cols.split(',')]

    # Check if input file exists
    if not os.path.exists(args.input_file):
        print(f"Error: Input file not found: {args.input_file}")
        sys.exit(1)

    # Run conversion
    try:
        convert_counts_matrix(
            args.input_file,
            args.output_file,
            flip_format=args.flip_format,
            tissue_name=args.tissue_name,
            tissue_mapping_file=args.tissue_mapping,
            keep_metadata_cols=keep_metadata_cols
        )
    except Exception as e:
        print(f"\n[ERROR] Conversion failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
