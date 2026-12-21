"""
User Data Parsing Module

One-pass, memory-efficient indexing of user-uploaded files:

* ``GTFIndex``          - compact (numpy-backed) exon/transcript/gene index of a GTF
* ``ExpressionMatrix``  - counts/CPM/TPM matrix streamed into a float32 memmap so
                          that the rows of any gene can be fetched instantly without
                          re-reading a multi-GB text file

Neither class imports Dash or Plotly.
"""

import errno
import hashlib
import io
import warnings
import os
import re
import tempfile
from array import array
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_loading_utils import (
    JUNCTION_ID_COLUMN,
    PSI_TYPE,
    classify_counts_columns,
    detect_separator,
    is_gzipped,
    open_binary_with_progress,
    open_text,
    validate_counts_matrix_format,
)


# Where the binary copies of counts matrices are written (set_cache_dir() is called by the app).
# They never go next to the user's own file, which may live in a read-only or shared directory.
_CACHE_DIR = None

# Hallmarks of a gzip/zlib stream that has been damaged (a truncated or interrupted upload, a bad
# file transfer, a half-written archive) rather than a file whose *contents* are wrong. These come
# from gzip.BadGzipFile, zlib.error and EOFError, whose wording differs between Python versions.
_DAMAGED_ARCHIVE_SIGNS = (
    'crc check failed',
    'incorrect length',
    'invalid distance',
    'invalid code lengths',
    'invalid block type',
    'invalid stored block',
    'invalid bit length repeat',
    'compressed file ended before',
    'not a gzipped file',
    'unknown compression method',
    'error -3 while decompressing',
)


def _archive_damage(path: str) -> Optional[BaseException]:
    """
    Decompress a gzip file from start to finish and return the error if it is damaged.

    Only used once a read has already failed: garbage from a damaged archive can trip the parser in
    ways that say nothing about gzip (pandas, for one, can raise a bare IndexError on it), and the
    user needs to hear "the archive is damaged", not that.
    """
    if not is_gzipped(path):
        return None
    try:
        import gzip
        with gzip.open(path, 'rb') as handle:
            while handle.read(8 * 1024 * 1024):
                pass
    except Exception as exc:
        return exc
    return None


def _damaged_archive_message(path: str, exc: BaseException) -> Optional[str]:
    """
    A message explaining a damaged gzip archive, or ``None`` if the error is something else.

    A damaged archive decompresses correctly up to the point of the damage and then yields
    garbage or stops, so it shows up as unreadable values, impossible numbers or a failed
    checksum - all of which look like a data problem until you know the archive itself is broken.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    if not any(sign in text for sign in _DAMAGED_ARCHIVE_SIGNS):
        return None
    return (
        f"'{os.path.basename(path)}' is a damaged gzip archive: it stopped decompressing partway "
        f"through ({exc}). This is almost always an incomplete or interrupted upload rather than a "
        "problem with your data, so please upload the file again. If it keeps happening, run "
        "'gzip -t' on your own copy - when that reports an error too, the copy you are uploading is "
        "damaged and needs to be re-downloaded or re-compressed from the uncompressed file. "
        "An uncompressed .txt matrix can also be uploaded directly."
    )


def set_cache_dir(path: str) -> None:
    global _CACHE_DIR
    _CACHE_DIR = path


def get_cache_dir() -> str:
    path = _CACHE_DIR or os.path.join(tempfile.gettempdir(), 'isoformgazer_uploads', '_cache')
    os.makedirs(path, exist_ok=True)
    return path


class UserDataError(Exception):
    """A problem with an uploaded file that should be reported back to the user."""


# ---------------------------------------------------------------------------
# GTF
# ---------------------------------------------------------------------------

# Works for GTF (key "value";) and for GFF-style key=value attributes.
_TRANSCRIPT_ID_RE = re.compile(r'(?:^|[;\s])transcript_id[ =]"?([^";]+)"?')
_GENE_ID_RE = re.compile(r'(?:^|[;\s])gene_id[ =]"?([^";]+)"?')
_GENE_NAME_RE = re.compile(r'(?:^|[;\s])gene_name[ =]"?([^";]+)"?')

_GENE_CACHE_SIZE = 64


class GTFIndex:
    """
    Compact in-memory index of the exon records of a GTF file.

    The file is streamed once. Exon coordinates are stored in flat int32 arrays
    (roughly 12 bytes per exon), so even a full GENCODE-sized annotation only
    needs a few tens of MB.

    Genes are keyed by ``gene_name`` when the attribute is present and by
    ``gene_id`` otherwise. Transcripts are reconstructed from their ``exon``
    records, so files without explicit ``transcript`` lines work too.
    """

    PROGRESS_EVERY_LINES = 200000

    def __init__(self, gtf_path: str, progress=None):
        """``progress(fraction, detail)`` is called periodically while the file is read (optional)."""
        self.path = gtf_path
        self._progress = progress
        self.genes: List[str] = []          # sorted gene keys (for the dropdown)
        self._genes_lower: List[str] = []
        self._gene_code: Dict[str, int] = {}
        self._gene_ids: List[str] = []      # gene code -> gene_id
        self._gene_keys: List[str] = []     # gene code -> gene key
        self.transcript_ids: List[str] = []
        self._tx_gene = np.zeros(0, dtype=np.int32)
        self._tx_chrom = np.zeros(0, dtype=np.int32)
        self._tx_strand = np.zeros(0, dtype=np.int8)
        self._chroms: List[str] = []
        self._exon_start = np.zeros(0, dtype=np.int32)
        self._exon_end = np.zeros(0, dtype=np.int32)
        self._exon_ptr = np.zeros(1, dtype=np.int64)
        self._gene_tx = np.zeros(0, dtype=np.int32)
        self._gene_ptr = np.zeros(1, dtype=np.int64)
        self._gene_cache: 'OrderedDict[str, List[Dict]]' = OrderedDict()
        self._build()

    # -- construction -------------------------------------------------------

    def _build(self) -> None:
        if not self.path or not os.path.isfile(self.path):
            raise UserDataError("The structure file could not be found on the server. Please upload it again.")

        tx_index: Dict[str, int] = {}
        tx_gene = array('i')
        tx_chrom = array('i')
        tx_strand = array('b')
        chrom_code: Dict[str, int] = {}
        exon_tx = array('i')
        exon_start = array('i')
        exon_end = array('i')

        data_lines = 0
        malformed_lines = 0

        try:
            binary, fraction_read = open_binary_with_progress(self.path)
            with io.TextIOWrapper(binary, encoding='utf-8', errors='replace') as handle:
                for line in handle:
                    if not line or line[0] == '#' or line == '\n':
                        continue
                    data_lines += 1
                    if self._progress is not None and data_lines % self.PROGRESS_EVERY_LINES == 0:
                        self._progress(fraction_read(), f"{data_lines:,} lines read")
                    # cheap pre-filter: most lines of a full annotation are not exon records
                    if '\texon\t' not in line:
                        if line.count('\t') < 8:
                            malformed_lines += 1
                        continue
                    fields = line.rstrip('\r\n').split('\t')
                    if len(fields) < 9:
                        malformed_lines += 1
                        continue
                    if fields[2] != 'exon':
                        continue

                    attributes = fields[8]
                    match = _TRANSCRIPT_ID_RE.search(attributes)
                    if not match:
                        continue
                    transcript_id = match.group(1).strip()

                    try:
                        start = int(fields[3])
                        end = int(fields[4])
                    except ValueError:
                        malformed_lines += 1
                        continue
                    if end < start:
                        start, end = end, start

                    ti = tx_index.get(transcript_id)
                    if ti is None:
                        gene_id_match = _GENE_ID_RE.search(attributes)
                        gene_name_match = _GENE_NAME_RE.search(attributes)
                        gene_id = gene_id_match.group(1).strip() if gene_id_match else ''
                        gene_key = gene_name_match.group(1).strip() if gene_name_match else gene_id
                        if not gene_key:
                            continue
                        gi = self._gene_code.get(gene_key)
                        if gi is None:
                            gi = len(self._gene_keys)
                            self._gene_code[gene_key] = gi
                            self._gene_keys.append(gene_key)
                            self._gene_ids.append(gene_id or gene_key)

                        chrom = fields[0]
                        ci = chrom_code.get(chrom)
                        if ci is None:
                            ci = len(self._chroms)
                            chrom_code[chrom] = ci
                            self._chroms.append(chrom)

                        ti = len(self.transcript_ids)
                        tx_index[transcript_id] = ti
                        self.transcript_ids.append(transcript_id)
                        tx_gene.append(gi)
                        tx_chrom.append(ci)
                        tx_strand.append(-1 if fields[6] == '-' else 1)

                    exon_tx.append(ti)
                    exon_start.append(start)
                    exon_end.append(end)
        except UserDataError:
            raise
        except Exception as exc:  # OSError / EOFError / zlib.error / UnicodeError
            damaged = _damaged_archive_message(self.path, exc)
            if damaged:
                raise UserDataError(damaged)
            if not isinstance(exc, (OSError, EOFError, UnicodeError)):
                raise
            raise UserDataError(f"The structure file could not be read: {exc}")
        except MemoryError:
            raise UserDataError("The structure file is too large to index with the memory available on the server.")

        if not self.transcript_ids:
            if data_lines == 0:
                raise UserDataError("The structure file is empty.")
            if malformed_lines >= data_lines:
                raise UserDataError(
                    "The structure file does not look like a GTF: expected 9 tab-separated columns per line."
                )
            raise UserDataError(
                "No 'exon' records with a transcript_id attribute were found in the structure file. "
                "Please upload a GTF with exon features."
            )

        # Exons sorted by (transcript, start) with CSR-style pointers per transcript
        n_tx = len(self.transcript_ids)
        e_tx = np.frombuffer(exon_tx, dtype=np.int32)
        e_start = np.frombuffer(exon_start, dtype=np.int32)
        e_end = np.frombuffer(exon_end, dtype=np.int32)
        order = np.lexsort((e_start, e_tx))
        self._exon_start = e_start[order].copy()
        self._exon_end = e_end[order].copy()
        counts = np.bincount(e_tx, minlength=n_tx)
        self._exon_ptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)

        self._tx_gene = np.frombuffer(tx_gene, dtype=np.int32).copy()
        self._tx_chrom = np.frombuffer(tx_chrom, dtype=np.int32).copy()
        self._tx_strand = np.frombuffer(tx_strand, dtype=np.int8).copy()

        # Transcripts grouped by gene (stable: keeps file order within a gene)
        n_genes = len(self._gene_keys)
        self._gene_tx = np.argsort(self._tx_gene, kind='stable').astype(np.int32)
        gene_counts = np.bincount(self._tx_gene, minlength=n_genes)
        self._gene_ptr = np.concatenate(([0], np.cumsum(gene_counts))).astype(np.int64)
        self._transcripts_per_gene = gene_counts

        self.genes = sorted(self._gene_keys, key=lambda g: g.upper())
        self._genes_lower = [g.lower() for g in self.genes]
        self._tx_index = tx_index

    # -- summary ------------------------------------------------------------

    @property
    def n_genes(self) -> int:
        return len(self._gene_keys)

    @property
    def n_transcripts(self) -> int:
        return len(self.transcript_ids)

    @property
    def n_exons(self) -> int:
        return int(self._exon_start.shape[0])

    @property
    def median_transcripts_per_gene(self) -> float:
        if not len(self._transcripts_per_gene):
            return 0.0
        return float(np.median(self._transcripts_per_gene))

    def has_gene(self, gene: str) -> bool:
        return gene in self._gene_code

    def has_transcript(self, transcript_id: str) -> bool:
        return transcript_id in self._tx_index

    def gene_id(self, gene: str) -> str:
        gi = self._gene_code.get(gene)
        return self._gene_ids[gi] if gi is not None else ''

    def gene_key_for_id(self, gene_id: str) -> Optional[str]:
        """Gene key of a gene_id, ignoring the version suffix (``ENSG00000100320.23`` -> ``RBFOX2``)."""
        by_id = getattr(self, '_gene_key_by_id', None)
        if by_id is None:
            by_id = {}
            for key, identifier in zip(self._gene_keys, self._gene_ids):
                by_id.setdefault(identifier.split('.')[0], key)
            self._gene_key_by_id = by_id
        return by_id.get(str(gene_id).split('.')[0]) if gene_id else None

    def n_gene_transcripts(self, gene: str) -> int:
        gi = self._gene_code.get(gene)
        return int(self._transcripts_per_gene[gi]) if gi is not None else 0

    # -- queries ------------------------------------------------------------

    def search_genes(self, query: Optional[str] = None, limit: int = 50) -> List[str]:
        """Gene keys matching ``query`` (case-insensitive): prefix matches first, then substring matches."""
        if not query:
            return self.genes[:limit]
        needle = query.strip().lower()
        if not needle:
            return self.genes[:limit]
        prefix, contains = [], []
        for gene, lowered in zip(self.genes, self._genes_lower):
            position = lowered.find(needle)
            if position == 0:
                prefix.append(gene)
                if len(prefix) >= limit:
                    break
            elif position > 0 and len(contains) < limit:
                contains.append(gene)
        return (prefix + contains)[:limit]

    def gene_transcripts(self, gene: str) -> List[Dict]:
        """
        Transcripts of a gene, in file order.

        Each entry is a dict with ``id`` (1-based, stable row id within the gene),
        ``transcript_id``, ``gene_id``, ``chrom``, ``strand``, ``start``, ``end``
        and ``exons`` (list of 1-based inclusive ``(start, end)`` tuples sorted by
        position). Transcripts on a different chromosome than the majority of the
        gene's transcripts are dropped.
        """
        cached = self._gene_cache.get(gene)
        if cached is not None:
            self._gene_cache.move_to_end(gene)
            return cached

        gi = self._gene_code.get(gene)
        if gi is None:
            return []

        tx_indices = self._gene_tx[self._gene_ptr[gi]:self._gene_ptr[gi + 1]]
        chrom_codes = self._tx_chrom[tx_indices]
        primary_chrom = int(np.bincount(chrom_codes).argmax())

        transcripts = []
        for ti in tx_indices:
            ti = int(ti)
            if int(self._tx_chrom[ti]) != primary_chrom:
                continue
            lo, hi = int(self._exon_ptr[ti]), int(self._exon_ptr[ti + 1])
            starts = self._exon_start[lo:hi].tolist()
            ends = self._exon_end[lo:hi].tolist()
            exons = _merge_duplicate_exons(starts, ends)
            transcripts.append({
                'id': len(transcripts) + 1,
                'transcript_id': self.transcript_ids[ti],
                'gene_id': self._gene_ids[gi],
                'chrom': self._chroms[primary_chrom],
                'strand': '-' if self._tx_strand[ti] < 0 else '+',
                'start': exons[0][0],
                'end': max(e for _, e in exons),
                'exons': exons,
            })

        self._gene_cache[gene] = transcripts
        if len(self._gene_cache) > _GENE_CACHE_SIZE:
            self._gene_cache.popitem(last=False)
        return transcripts


def _merge_duplicate_exons(starts: List[int], ends: List[int]) -> List[Tuple[int, int]]:
    """Drop exact duplicate exon records (some GTFs repeat exons per CDS/UTR part)."""
    exons: List[Tuple[int, int]] = []
    previous = None
    for exon in zip(starts, ends):
        if exon != previous:
            exons.append(exon)
        previous = exon
    return exons


def quick_validate_gtf(gtf_path: str, max_lines: int = 200) -> Tuple[bool, str]:
    """Cheap sanity check of the first lines of an uploaded structure file."""
    lowered = os.path.basename(gtf_path).lower()
    if lowered.endswith(('.bed', '.bed.gz', '.psl', '.psl.gz')):
        return False, "BED/PSL files are not supported yet - please upload a GTF (.gtf or .gtf.gz)."
    try:
        seen = 0
        with open_text(gtf_path) as handle:
            for line in handle:
                if line.startswith('#') or not line.strip():
                    continue
                seen += 1
                if len(line.rstrip('\r\n').split('\t')) < 9:
                    return False, "This does not look like a GTF: expected 9 tab-separated columns per line."
                if seen >= max_lines:
                    break
        if seen == 0:
            return False, "The file appears to be empty."
        return True, ""
    except Exception as exc:
        return False, f"Could not read the file: {exc}"


# ---------------------------------------------------------------------------
# Counts / expression matrix
# ---------------------------------------------------------------------------

def _chunk_to_float32(frame: pd.DataFrame, columns: List, first_row: int,
                      examples: List[Tuple], max_examples: int = 5) -> Tuple[np.ndarray, int]:
    """
    Convert a chunk of sample columns to float32, tolerating values that are not numbers.

    Real counts matrices occasionally carry a stray token in an otherwise numeric column - a
    repeated header line from a concatenated export, a placeholder, a stray word. Rather than
    refusing the whole file, every such value is turned into 0 and counted, and the first few are
    recorded in ``examples`` as ``(column, data row, value)`` so they can be reported and found.

    Returns ``(values, number of values that were not numbers)``.
    """
    try:
        return frame.to_numpy(dtype=np.float32), 0  # fast path: the whole chunk is numeric
    except (ValueError, TypeError):
        pass

    values = np.empty((len(frame), len(columns)), dtype=np.float32)
    n_coerced = 0
    for i, column in enumerate(columns):
        raw = frame[column]
        numbers = pd.to_numeric(raw, errors='coerce')
        if numbers.isna().any():
            # a value that was present but could not be read as a number
            blank = raw.isna() | (raw.astype(str).str.strip() == '')
            unreadable = numbers.isna() & ~blank
            positions = np.flatnonzero(unreadable.to_numpy())
            n_coerced += positions.size
            for position in positions[:max(0, max_examples - len(examples))]:
                examples.append((str(column), first_row + int(position) + 1,
                                 str(raw.iloc[int(position)])[:40]))
        values[:, i] = numbers.to_numpy(dtype=np.float32, na_value=np.float32('nan'))
    return values, int(n_coerced)


class ExpressionMatrix:
    """
    A user-uploaded counts matrix, streamed once into a float32 memmap.

    While streaming, the per-column library sizes are accumulated over *all*
    rows of the file, so raw-count columns can later be normalised to
    counts-per-million correctly even though only the rows of a single gene are
    ever pulled back into memory.

    Attributes:
        id_column:  the first column's name, lower case: ``transcript_id`` / ``isoform_id``
                    (transcript level) or ``junction_id`` (junction level)
        samples:    one dict per sample, in file order, with ``column``, ``sample_id``,
                    ``tissue`` (the sample group), ``has_group``, ``count_type`` (as
                    uploaded), ``label`` (display name) and ``was_normalized``
        ignored_columns:    annotation columns that were skipped
        superseded_columns: ``(dropped, kept)`` pairs for sample columns dropped because the
                            same sample had an already normalised column
        n_coerced_values:   values that were present but not readable as numbers (read as 0)
        coercion_examples:  up to five ``(column, data row, value)`` examples of those
    """

    CHUNK_ROWS = 20000

    def __init__(self, counts_path: str, allow_junction_ids: bool = False, progress=None):
        """``progress(fraction, detail)`` is called after every chunk while the file is read (optional)."""
        self._progress = progress
        self.path = counts_path
        self.allow_junction_ids = allow_junction_ids
        self.id_column = ''
        self.samples: List[Dict] = []
        self.ignored_columns: List[str] = []
        self.superseded_columns: List[Tuple[str, str]] = []
        self.n_coerced_values = 0
        self.coercion_examples: List[Tuple[str, int, str]] = []
        self.n_rows = 0
        self._row_of: Dict[str, int] = {}
        self._col_sums = np.zeros(0, dtype=np.float64)
        self._scale = np.ones(0, dtype=np.float64)
        self._memmap_path = ''
        self._matrix: Optional[np.memmap] = None
        self._build()

    # -- construction -------------------------------------------------------

    def _build(self) -> None:
        if not self.path or not os.path.isfile(self.path):
            raise UserDataError("The counts matrix could not be found on the server. Please upload it again.")

        is_valid, message = validate_counts_matrix_format(self.path, allow_junction_ids=self.allow_junction_ids)
        if not is_valid:
            raise UserDataError(f"Counts matrix '{os.path.basename(self.path)}': {message}")

        sep = detect_separator(self.path)
        compression = 'gzip' if is_gzipped(self.path) else None
        n_rows = 0
        stat = os.stat(self.path)
        identity = f"{os.path.abspath(self.path)}|{stat.st_mtime_ns}|{stat.st_size}|{self.allow_junction_ids}"
        self._memmap_path = os.path.join(get_cache_dir(), hashlib.sha1(identity.encode()).hexdigest()[:24] + '.f32')

        try:
            header = pd.read_csv(self.path, sep=sep, nrows=0, compression=compression)
        except Exception as exc:
            damaged = _damaged_archive_message(self.path, exc)
            if damaged:
                raise UserDataError(damaged)
            raise UserDataError(f"The counts matrix could not be read: {exc}")

        raw_columns = list(header.columns)
        id_raw = raw_columns[0]
        self.id_column = str(id_raw).strip().lower()
        allow_psi = self.id_column == JUNCTION_ID_COLUMN

        # Columns ending in a count type are samples; the rest are annotation and are skipped.
        # Only the chosen columns are read, so a matrix carrying both _counts and _cpm for every
        # sample costs half the parse time and half the on-disk index of reading all of them.
        classified = classify_counts_columns(raw_columns[1:], allow_psi=allow_psi)
        self.samples = classified['samples']
        self.ignored_columns = classified['ignored']
        self.superseded_columns = classified['superseded']
        sample_columns = [sample['column'] for sample in self.samples]

        n_cols = len(sample_columns)
        col_sums = np.zeros(n_cols, dtype=np.float64)
        n_rows = 0

        # Scale the chunk size to the number of samples so that one chunk stays around 4M values
        # (~32 MB as float64) whether the matrix has 8 or 2,000 sample columns
        chunk_rows = int(min(self.CHUNK_ROWS, max(500, 4_000_000 // max(1, n_cols))))
        binary = None
        try:
            binary, fraction_read = open_binary_with_progress(self.path)
            reader = pd.read_csv(
                binary,
                sep=sep,
                usecols=[id_raw] + sample_columns,
                dtype={id_raw: str},
                chunksize=chunk_rows,
            )
            with warnings.catch_warnings(), open(self._memmap_path, 'wb') as out:
                # pandas warns when a column holds mixed types; values that are not numbers are
                # counted and reported below instead, so the warning itself is noise
                warnings.simplefilter('ignore', pd.errors.DtypeWarning)
                # numpy's 'overflow encountered in cast' for values beyond float32's range. A damaged
                # archive can produce thousands of these, which used to bury the real error at the end
                # of the console; genuine out-of-range values are reported as the infinities they
                # become, and the damaged-archive check above explains the common case.
                warnings.simplefilter('ignore', RuntimeWarning)
                for chunk in reader:
                    ids = chunk[id_raw].tolist()
                    values, n_coerced = _chunk_to_float32(
                        chunk[sample_columns], sample_columns, n_rows, self.coercion_examples
                    )
                    self.n_coerced_values += n_coerced
                    if n_coerced > 0.5 * values.size:
                        # Stop at the first block that is mostly not numbers instead of grinding
                        # through the rest of a file that has turned to garbage.
                        shown = '; '.join(f"{column} at data row {row:,}: '{value}'"
                                          for column, row, value in self.coercion_examples[-3:])
                        archive_error = _archive_damage(self.path) if compression else None
                        if archive_error is not None:
                            raise UserDataError(_damaged_archive_message(self.path, archive_error)
                                                or f"'{os.path.basename(self.path)}' is a damaged archive "
                                                   f"({archive_error}). Please upload it again.")
                        cause = "Please check that every row has the same columns as the header."
                        raise UserDataError(
                            f"Counts matrix '{os.path.basename(self.path)}': from about data row {n_rows + 1:,} "
                            f"onward most values are not numbers. {cause} Examples - {shown}"
                        )
                    np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                    col_sums += values.sum(axis=0, dtype=np.float64)
                    np.ascontiguousarray(values).tofile(out)
                    for offset, feature_id in enumerate(ids):
                        if isinstance(feature_id, str):
                            self._row_of.setdefault(feature_id.strip(), n_rows + offset)
                    n_rows += len(ids)
                    if self._progress is not None:
                        self._progress(fraction_read(), f"{n_rows:,} rows x {n_cols:,} samples read")
        except UserDataError:
            self._remove_memmap()
            raise
        except MemoryError:
            self._remove_memmap()
            raise UserDataError("The counts matrix is too large to process with the memory available on the server.")
        except OSError as exc:
            self._remove_memmap()
            if exc.errno == errno.ENOSPC:
                raise UserDataError(
                    f"The disk ran out of space while indexing '{os.path.basename(self.path)}' "
                    f"(working folder: {get_cache_dir()}). Free up space or start Isoform Gazer with "
                    "ISOFORMGAZER_UPLOAD_DIR pointing to a larger disk."
                )
            damaged = _damaged_archive_message(self.path, exc)  # gzip.BadGzipFile is an OSError
            if damaged:
                raise UserDataError(damaged)
            raise UserDataError(f"Counts matrix '{os.path.basename(self.path)}' could not be read ({exc})")
        except Exception as exc:
            self._remove_memmap()
            damaged = _damaged_archive_message(self.path, exc)  # zlib.error, EOFError
            if not damaged:
                # the parser can fail on the garbage before the decompressor reports the damage
                archive_error = _archive_damage(self.path)
                if archive_error is not None:
                    damaged = _damaged_archive_message(self.path, archive_error)
            if damaged:
                raise UserDataError(damaged)
            raise UserDataError(
                f"Counts matrix '{os.path.basename(self.path)}' could not be read "
                f"({type(exc).__name__}: {exc})"
            )
        finally:
            if binary is not None:
                try:
                    binary.close()
                except Exception:
                    pass

        if n_rows == 0:
            self._remove_memmap()
            raise UserDataError(f"Counts matrix '{os.path.basename(self.path)}' has a header but no data rows.")

        # A few stray values are tolerated (and reported), but a matrix that is mostly unreadable is
        # a different file than it claims to be - a wrong delimiter, say - so it is refused outright.
        total_values = n_rows * max(1, n_cols)
        if self.n_coerced_values > 0.2 * total_values:
            self._remove_memmap()
            shown = '; '.join(f"{column} at data row {row:,}: '{value}'"
                              for column, row, value in self.coercion_examples[:3])
            raise UserDataError(
                f"Counts matrix '{os.path.basename(self.path)}': {self.n_coerced_values:,} of "
                f"{total_values:,} values could not be read as numbers. Please check the file's "
                f"delimiter and columns. Examples - {shown}"
            )

        self.n_rows = n_rows
        self._col_sums = col_sums
        # Raw counts -> counts per million using the full library size of each sample
        scale = np.ones(n_cols, dtype=np.float64)
        for i, sample in enumerate(self.samples):
            if sample['count_type'] == 'count':
                scale[i] = 1e6 / col_sums[i] if col_sums[i] > 0 else 0.0
        self._scale = scale
        self._matrix = np.memmap(self._memmap_path, dtype=np.float32, mode='r', shape=(n_rows, n_cols))

    def _remove_memmap(self) -> None:
        try:
            if self._memmap_path and os.path.exists(self._memmap_path):
                os.remove(self._memmap_path)
        except OSError:
            pass

    def close(self) -> None:
        """Release the memmap and delete its backing file."""
        self._matrix = None
        self._remove_memmap()

    # -- queries ------------------------------------------------------------

    @property
    def n_samples(self) -> int:
        return len(self.samples)

    @property
    def sample_labels(self) -> List[str]:
        return [sample['label'] for sample in self.samples]

    @property
    def is_junction_level(self) -> bool:
        return self.id_column == JUNCTION_ID_COLUMN

    @property
    def has_raw_counts(self) -> bool:
        return any(sample['count_type'] == 'count' for sample in self.samples)

    @property
    def has_sample_groups(self) -> bool:
        """True when the sample column names carry a sample group / tissue of their own."""
        return any(sample['has_group'] for sample in self.samples)

    @property
    def has_replicates(self) -> bool:
        """True when the sample column names carry a replicate number (``..._rep{N}_{type}``)."""
        return any(sample.get('replicate') is not None for sample in self.samples)

    def tissue_of(self) -> Dict[str, str]:
        """Map display label -> sample group (the sample's own ID when the names carry no group)."""
        return {sample['label']: sample['tissue'] for sample in self.samples}

    def replicate_group_of(self) -> Dict[str, str]:
        """Map display label -> the name shared by the replicates of that sample."""
        return {sample['label']: sample.get('replicate_group') or sample['label'] for sample in self.samples}

    def tissue_of_replicate_group(self) -> Dict[str, str]:
        """Map replicate group name -> sample group."""
        return {sample.get('replicate_group') or sample['label']: sample['tissue'] for sample in self.samples}

    # -- junction-level matrices: rows by genomic position ----------------------

    @staticmethod
    def _chrom_key(chrom: str) -> str:
        """Chromosome name without a 'chr' prefix, so 'chr1' in the GTF finds '1' in the matrix and vice versa."""
        chrom = str(chrom).strip()
        return chrom[3:] if chrom.lower().startswith('chr') else chrom

    def junction_positions(self) -> Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, List[str]]]:
        """
        Rows of a junction-level matrix by position: ``{(chromosome, strand): (starts, ends, ids)}``
        with the rows sorted by start. IDs are ``chrom_start_end_strand``; rows whose ID does not
        have that form (or whose strand is not ``+`` / ``-``) are left out. Built on first use.
        """
        index = getattr(self, '_junction_positions', None)
        if index is not None:
            return index
        collected: Dict[Tuple[str, str], List[Tuple[int, int, str]]] = {}
        if self.is_junction_level:
            for junction_id in self._row_of:
                parts = junction_id.rsplit('_', 3)  # chromosome names may contain underscores
                if len(parts) != 4 or parts[3] not in ('+', '-'):
                    continue
                try:
                    start, end = int(parts[1]), int(parts[2])
                except ValueError:
                    continue
                collected.setdefault((self._chrom_key(parts[0]), parts[3]), []).append((start, end, junction_id))
        index = {}
        for key, entries in collected.items():
            entries.sort()
            index[key] = (np.array([e[0] for e in entries], dtype=np.int64),
                          np.array([e[1] for e in entries], dtype=np.int64),
                          [e[2] for e in entries])
        self._junction_positions = index
        return index

    def junctions_between(self, chrom: str, strand: str, region_start: int, region_end: int) -> List[Tuple[int, int, str]]:
        """``(start, end, id)`` of the matrix's junctions lying entirely inside a region of one strand."""
        entry = self.junction_positions().get((self._chrom_key(chrom), strand))
        if entry is None:
            return []
        starts, ends, ids = entry
        first = int(np.searchsorted(starts, region_start, side='left'))
        last = int(np.searchsorted(starts, region_end, side='right'))
        return [(int(starts[i]), int(ends[i]), ids[i]) for i in range(first, last) if ends[i] <= region_end]

    def psi_labels(self) -> List[str]:
        return [sample['label'] for sample in self.samples if sample['count_type'] == PSI_TYPE]

    def n_matching(self, feature_ids) -> int:
        return sum(1 for feature_id in feature_ids if feature_id in self._row_of)

    def rows(self, feature_ids: List[str], normalize: bool = True) -> pd.DataFrame:
        """
        Fetch the rows for ``feature_ids`` (missing IDs are skipped).

        Returns a float64 DataFrame indexed by feature ID with one column per
        sample (display labels). With ``normalize=True`` raw-count columns are
        converted to counts-per-million; cpm/tpm/psi columns are returned as-is.
        """
        labels = self.sample_labels
        found = [(feature_id, self._row_of[feature_id]) for feature_id in feature_ids if feature_id in self._row_of]
        if not found or self._matrix is None:
            return pd.DataFrame(columns=labels, dtype=np.float64)

        row_indices = np.array([row for _, row in found], dtype=np.int64)
        order = np.argsort(row_indices, kind='stable')
        values = np.empty((len(found), len(labels)), dtype=np.float64)
        values[order] = np.asarray(self._matrix[row_indices[order]], dtype=np.float64)
        if normalize:
            values *= self._scale

        return pd.DataFrame(values, index=[feature_id for feature_id, _ in found], columns=labels)
    