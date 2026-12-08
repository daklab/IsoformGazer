"""
Low-level file helpers for user-uploaded data in IsoformGazer.

Note that this has been implemented without Dash / Plotly specific calls for ease of unit testing! 

ASSUMPTIONS ON COUNTS MATRIX FORMAT EXPECTED FROM USERS:
----------------------------------------
* Tab-delimited OR comma-delimited (auto-detected). 

* Optionally the file can be gzipped.

* First column MUST be named (a) ``transcript_id`` or (b) ``isoform_id``, and is assumed to hold 
  the transcript identifiers. A junction-level short-read matrix uses ``junction_id`` instead.

* A sample column is any column whose name ends in a count type: ``count`` / ``counts``
  (raw counts, normalised to counts-per-million on the backend), ``cpm`` or ``tpm``
  (already normalised, used as-is in processing). 

* Sample column names must have one of the following formats, depending on the data included:
  (1) ``{sample_id}_{sample group}_rep{N}_{count type}`` (e.g. ``ENCFF427JDY_HepG2_rep1_counts``,
  ``Jurkat261013_Jurkat_rep4_cpm``, etc...);

  (2) ``{sample_id}_rep{N}_{count type}`` when the samples are all replicates of the same sample 
  group (e.g. ``donor1_rep2_TPM``);

  (3) ``{sample_id}_{sample_group}_{count type}`` when the samples are grouped but not replicated 
  (e.g. ``Jurkat261013_Jurkat_cpm``);

  (4) ``{sample_id}_{count type}`` when the samples are not grouped (e.g. ``HG00097_cpm``), 
  in which case each sample is its own group.

* Every column that does not end in a count type is ignored as annotation, so matrices
  that carry extra columns (``hash_id``, ``structural_category``, ...) can be accepted.

* When the same sample has both a raw count column and a cpm/tpm column, the already
  normalised one is used and the raw one ignored, so no sample's data is read/processed twice.
"""

import re
import gzip
import io
from typing import Dict, List, Optional, Tuple

# count-type suffix (lower case) -> canonical count type
COUNT_TYPE_ALIASES = {
    'count': 'count',
    'counts': 'count',
    'cpm': 'cpm',
    'tpm': 'tpm',
}
PSI_TYPE = 'psi'

# Accepted names for the first column of a counts matrix (lower case). Either spelling of the
# transcript-level name is fine; a junction-level short-read matrix uses JUNCTION_ID_COLUMN.
TRANSCRIPT_ID_COLUMNS = ('transcript_id', 'isoform_id')
JUNCTION_ID_COLUMN = 'junction_id'


def is_gzipped(filepath: str) -> bool:
    """Check if a file is gzipped based on its extension or magic bytes."""
    if str(filepath).endswith('.gz'):
        return True
    try:
        with open(filepath, 'rb') as handle:
            return handle.read(2) == b'\x1f\x8b'
    except OSError:
        return False


def open_text(filepath: str) -> io.TextIOBase:
    """Open a plain or gzipped text file for reading."""
    if is_gzipped(filepath):
        return gzip.open(filepath, 'rt', encoding='utf-8', errors='replace')
    return open(filepath, 'r', encoding='utf-8', errors='replace')


class _BackgroundDecompressor(io.RawIOBase):
    """
    A gzip file decompressed on a background thread and read like any binary stream.

    zlib releases the interpreter lock while it works, so decompressing on one thread and parsing
    on another uses two cores instead of one. For a large counts matrix, where decompression is
    about half of the total cost, that nearly halves the time. Blocks are handed over through a
    small bounded queue, so we keep memory use at a few blocks however large the file is.

    A damaged archive raises the same exception from ``read`` that ``gzip`` itself would raise
    (after everything before the damage has been delivered). Closing the stream early stops
    the thread.
    """

    BLOCK_BYTES = 4 * 1024 * 1024
    QUEUE_BLOCKS = 8

    def __init__(self, raw):
        super().__init__()
        import queue
        import threading
        self._raw = raw
        self._queue = queue.Queue(maxsize=self.QUEUE_BLOCKS)
        self._stop = threading.Event()
        self._block = memoryview(b'')
        self._finished = False
        self._thread = threading.Thread(target=self._decompress, name='gzip-reader', daemon=True)
        self._thread.start()

    def _put(self, item) -> bool:
        import queue
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _decompress(self) -> None:
        try:
            with gzip.GzipFile(fileobj=self._raw) as source:
                while True:
                    block = source.read(self.BLOCK_BYTES)
                    if not block:
                        break
                    if not self._put(block):
                        return
            self._put(None)
        except BaseException as exc:  # handed to the reading thread, which raises it
            self._put(exc)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while not len(self._block):
            if self._finished:
                return 0
            item = self._queue.get()
            if item is None:
                self._finished = True
                return 0
            if isinstance(item, BaseException):
                self._finished = True
                raise item
            self._block = memoryview(item)
        n = min(len(buffer), len(self._block))
        buffer[:n] = self._block[:n]
        self._block = self._block[n:]
        return n

    def close(self) -> None:
        if not self.closed:
            self._stop.set()
            try:
                self._raw.close()
            except Exception:
                pass
        super().close()


def open_binary_with_progress(filepath: str):
    """
    Open a plain or gzipped file as a decompressed *binary* stream.

    Returns ``(stream, fraction_read)`` where ``fraction_read()`` reports how much of
    the file on disk has been consumed so far (0-1), which works for gzipped files too
    because it looks at the position in the compressed file. Gzipped files are
    decompressed on a background thread (see ``_BackgroundDecompressor``).
    """
    import os
    size = max(1, os.path.getsize(filepath))
    raw = open(filepath, 'rb')
    if is_gzipped(filepath):
        stream = io.BufferedReader(_BackgroundDecompressor(raw), buffer_size=1024 * 1024)
    else:
        stream = raw

    def fraction_read() -> float:
        try:
            return min(1.0, raw.tell() / size)
        except (OSError, ValueError):
            return 1.0

    return stream, fraction_read


def detect_separator(filepath: str, max_lines: int = 5) -> str:
    """Detect whether a delimited text file uses tabs or commas."""
    try:
        lines = []
        with open_text(filepath) as handle:
            for line in handle:
                if line.startswith('#') or not line.strip():
                    continue
                lines.append(line)
                if len(lines) >= max_lines:
                    break
        tab_count = sum(line.count('\t') for line in lines)
        comma_count = sum(line.count(',') for line in lines)
        return '\t' if tab_count >= comma_count else ','
    except OSError:
        return '\t'


# Optional replicate token of a sample column name: rep1, Rep02, ...
_REPLICATE_TOKEN_RE = re.compile(r'^rep(\d+)$', re.IGNORECASE)


def parse_counts_column_name(column_name: str, allow_psi: bool = False) -> Optional[Dict]:
    """
    Parse a sample column name.

    Accepted formats (the tissue / sample group and the replicate number are both optional)::

        {sample_id}_{tissue}_rep{N}_{type}      {sample_id}_{tissue}_{type}
        {sample_id}_rep{N}_{type}               {sample_id}_{type}

    The count type is the last ``_``-separated token and an optional ``rep{N}`` token comes
    right before it. Of what is left, the last token is the tissue / sample group when there
    are two or more tokens (so sample IDs may contain underscores and group names may not).
    A single token (sample ID of an ungrouped sample) becomes its own group.

    Returns: dict with ``sample_id``, ``tissue`` (the sample group; the sample ID itself
    when the name carries no group), ``has_group``, ``replicate`` (the replicate number as
    text, ``None`` without a ``rep{N}`` token), ``replicate_group`` (the name shared by the
    replicates of one sample), ``count_type`` (``count``, ``cpm``, ``tpm`` or - only when
    ``allow_psi`` - ``psi``) and ``label``, or ``None`` when the name does not end in a
    count type.

    >>> parse_counts_column_name("ENCFF427JDY_HepG2_counts")['count_type']
    'count'
    >>> parse_counts_column_name("Jurkat261013_Jurkat_cpm")['tissue']
    'Jurkat'
    >>> parse_counts_column_name("HG00097_cpm")['has_group']
    False
    >>> parsed = parse_counts_column_name("donor1_liver_rep2_TPM")
    >>> parsed['tissue'], parsed['replicate'], parsed['replicate_group'], parsed['label']
    ('liver', '2', 'donor1_liver', 'donor1_liver_rep2')
    >>> parsed = parse_counts_column_name("donor1_rep2_counts")
    >>> parsed['has_group'], parsed['replicate'], parsed['replicate_group']
    (False, '2', 'donor1')
    >>> parse_counts_column_name("hash_id") is None
    True
    """
    parts = str(column_name).strip().split('_')
    if len(parts) < 2:
        return None

    suffix = parts[-1].lower()
    if suffix in COUNT_TYPE_ALIASES:
        count_type = COUNT_TYPE_ALIASES[suffix]
    elif allow_psi and suffix == PSI_TYPE:
        count_type = PSI_TYPE
    else:
        return None

    body = parts[:-1]
    replicate = None
    replicate_match = _REPLICATE_TOKEN_RE.match(body[-1]) if len(body) >= 2 else None
    if replicate_match:
        replicate = replicate_match.group(1)
        body = body[:-1]

    if len(body) == 1:
        sample_id = body[0]
        if not sample_id:
            return None
        # no group in the name: the sample is its own group
        tissue, has_group, replicate_group = sample_id, False, sample_id
    else:
        tissue = body[-1]
        sample_id = '_'.join(body[:-1])
        if not tissue or not sample_id:
            return None
        has_group, replicate_group = True, f'{sample_id}_{tissue}'

    return {
        'sample_id': sample_id,
        'tissue': tissue,
        'has_group': has_group,
        'replicate': replicate,
        'replicate_group': replicate_group,
        'count_type': count_type,
        'label': replicate_group if replicate is None else f'{replicate_group}_rep{replicate}',
    }


# Preference when one sample has several columns: an already normalised value beats raw counts
COUNT_TYPE_PREFERENCE = (PSI_TYPE, 'tpm', 'cpm', 'count')


def classify_counts_columns(columns: List, allow_psi: bool = False) -> Dict:
    """
    Split the columns that follow a counts matrix's identifier column into samples and annotation.

    ``columns`` are the column names as they appear in the file (everything after the first
    column). A column is a sample when its name ends in a count type (see
    ``parse_counts_column_name``); every other column is annotation and is ignored. Where one
    sample has several columns, the most processed value wins (psi > tpm > cpm > raw counts)
    so that a matrix carrying both ``_counts`` and ``_cpm`` for each sample is read once.

    Returns a dict with:
        ``samples``:     one entry per sample, in the order the columns appear, each with
                         ``column`` (the name exactly as in the file), ``sample_id``,
                         ``tissue``, ``has_group``, ``replicate``, ``replicate_group``,
                         ``count_type``, ``label`` and ``was_normalized`` (True when raw
                         counts will be scaled to CPM)
        ``ignored``:     names of the annotation columns that were skipped
        ``superseded``:  names of sample columns dropped in favour of a better column for the
                         same sample, as ``(dropped, kept)`` pairs
    """
    by_sample: Dict[tuple, Dict[str, Dict]] = {}
    order: List[tuple] = []
    ignored: List[str] = []

    for column in columns:
        name = str(column).strip()
        parsed = parse_counts_column_name(name, allow_psi=allow_psi)
        if parsed is None:
            ignored.append(name)
            continue
        key = (parsed['sample_id'], parsed['tissue'], parsed['replicate'])
        if key not in by_sample:
            by_sample[key] = {}
            order.append(key)
        parsed['column'] = column
        parsed['name'] = name
        # keep the first column of each type (a repeated name is the file's own duplicate)
        by_sample[key].setdefault(parsed['count_type'], parsed)

    samples: List[Dict] = []
    superseded: List[Tuple[str, str]] = []
    used_labels = set()

    for key in order:
        candidates = by_sample[key]
        chosen_type = next((t for t in COUNT_TYPE_PREFERENCE if t in candidates), None)
        if chosen_type is None:  # cannot happen: every entry has a known type
            continue
        chosen = candidates[chosen_type]
        for count_type, other in candidates.items():
            if count_type != chosen_type:
                superseded.append((other['name'], chosen['name']))

        label = chosen['label']
        base, n = label, 2
        while label in used_labels:  # two different samples with the same display name
            label = f'{base}_{n}'
            n += 1
        used_labels.add(label)

        samples.append({
            'column': chosen['column'],
            'name': chosen['name'],
            'sample_id': chosen['sample_id'],
            'tissue': chosen['tissue'],
            'has_group': chosen['has_group'],
            'replicate': chosen['replicate'],
            'replicate_group': chosen['replicate_group'],
            'count_type': chosen_type,
            'label': label,
            'was_normalized': chosen_type == 'count',
        })

    return {'samples': samples, 'ignored': ignored, 'superseded': superseded}


def read_counts_header(counts_path: str) -> List[str]:
    """Return the column names of a counts matrix without reading its body."""
    sep = detect_separator(counts_path)
    with open_text(counts_path) as handle:
        for line in handle:
            if not line.strip():
                continue
            return [name.strip().strip('"').strip("'") for name in line.rstrip('\r\n').split(sep)]
    return []


def validate_counts_matrix_format(counts_path: str, allow_junction_ids: bool = False) -> Tuple[bool, str]:
    """
    Check the header of a counts matrix against the expected format.

    Only the header line is read, so this is cheap enough to run the moment an
    upload finishes.

    Returns ``(is_valid, error_message)``.
    """
    try:
        columns = read_counts_header(counts_path)
    except Exception as exc:  # unreadable / not text
        return False, f"Could not read the file: {exc}"

    if not columns:
        return False, "The file appears to be empty."

    if len(columns) < 2:
        return False, (
            "Only one column was found. The matrix must be tab- or comma-delimited with a "
            "'transcript_id' (or 'isoform_id') column followed by at least one sample column."
        )

    id_column = columns[0].lower()
    allowed_ids = list(TRANSCRIPT_ID_COLUMNS) + ([JUNCTION_ID_COLUMN] if allow_junction_ids else [])
    if id_column not in allowed_ids:
        expected = "' or '".join(allowed_ids)
        return False, f"The first column must be named '{expected}' (found '{columns[0]}')."

    allow_psi = allow_junction_ids and id_column == JUNCTION_ID_COLUMN
    classified = classify_counts_columns(columns[1:], allow_psi=allow_psi)

    if not classified['samples']:
        types = "'_counts', '_cpm' or '_tpm'" + (", or '_psi'" if allow_psi else '')
        shown = ', '.join(f"'{c}'" for c in classified['ignored'][:3])
        more = f" (+{len(classified['ignored']) - 3} more)" if len(classified['ignored']) > 3 else ''
        return False, (
            f"No sample columns were found. Every sample column's name must end in {types}, "
            "as in 'ENCFF427JDY_HepG2_counts' (sample, sample group, type) or 'HG00097_cpm' "
            f"(sample, type). The columns found were: {shown}{more}."
        )

    return True, ""
