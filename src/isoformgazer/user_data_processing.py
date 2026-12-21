"""
User Data Processing Module

Main methods for processing user-uploaded long-read / short-read data files into 
formats for app views as efficiently/fast as possible for a given queried gene: 

* Structure plot: transcript structures and splice junctions 
* Clustergram(s): expression (TPM) and junction PSI matrices
* LR and/or SR master table(s): row and column definitions, in-memory filtering /
  sorting of those tables
* Gene-level diversity metrics (perplexity) via isoplex

The heavy lifting (parsing / indexing the uploaded files) happens exactly once
per file in ``user_data_parsing`` and is then cached keyed by file identity, so
callbacks only operate on data rows for that gene at a given time. 
"""

import math
import os
import re
import shutil
import threading
import time
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_loading_utils import validate_counts_matrix_format
from user_data_parsing import ExpressionMatrix, GTFIndex, UserDataError, quick_validate_gtf
from gencode_reference import GENCODE_SOURCE, get_reference_index, release_label, valid_release

__all__ = [
    'UserDataError', 'UserDataset', 'apply_table_query', 'validate_table_filter',
    'cross_filter_rows', 'compute_perplexity_metrics', 'clear_user_data_caches',
    'cleanup_old_uploads', 'validate_uploaded_file', 'column_is_numeric',
    'start_preprocessing_job', 'get_preprocessing_job', 'remove_session_uploads',
]

LONGREAD = 'longread'
SHORTREAD = 'shortread'

DEFAULT_LONGREAD_NAME = 'Long-read data'
DEFAULT_SHORTREAD_NAME = 'Short-read data'

TPM_COLUMN_PREFIX = 'tpm__'
MAX_TABLE_EXPRESSION_COLUMNS = 40
# isoplex computes per-sample metrics one sample at a time; above this many samples the (identical)
# vectorised built-in implementation is used for the per-sample values instead
MAX_ISOPLEX_SAMPLES = 50

# ---------------------------------------------------------------------------
# Server-side caches (parsed files + per-gene results)
# ---------------------------------------------------------------------------

_LOCK = threading.RLock()
_MAX_CACHED_FILES = 8
_MAX_CACHED_RESULTS = 256
_GTF_CACHE: 'OrderedDict[tuple, GTFIndex]' = OrderedDict()
_EXPRESSION_CACHE: 'OrderedDict[tuple, ExpressionMatrix]' = OrderedDict()
_RESULT_CACHE: 'OrderedDict[tuple, object]' = OrderedDict()


def _file_key(path: str) -> tuple:
    stat = os.stat(path)
    return (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)


_BUILD_LOCKS: Dict[tuple, threading.Lock] = {}


def _build_lock(key: tuple) -> threading.Lock:
    """One lock per file, so indexing a large upload never blocks requests that use other files."""
    with _LOCK:
        return _BUILD_LOCKS.setdefault(key, threading.Lock())


def get_gtf_index(path: str, progress: Optional[Callable[[float, str], None]] = None) -> GTFIndex:
    """Parse (or fetch the cached parse of) an uploaded GTF."""
    if not path or not os.path.isfile(path):
        raise UserDataError("An uploaded structure file is no longer available on the server. Please upload it again.")
    key = _file_key(path)
    with _LOCK:
        index = _GTF_CACHE.get(key)
        if index is not None:
            _GTF_CACHE.move_to_end(key)
            return index
    with _build_lock(key):
        with _LOCK:
            index = _GTF_CACHE.get(key)  # built by another thread while we were waiting?
        if index is None:
            index = GTFIndex(path, progress=progress)
            with _LOCK:
                _GTF_CACHE[key] = index
                while len(_GTF_CACHE) > _MAX_CACHED_FILES:
                    _GTF_CACHE.popitem(last=False)
        return index


def get_expression_matrix(path: str, allow_junction_ids: bool = False,
                          progress: Optional[Callable[[float, str], None]] = None) -> ExpressionMatrix:
    """Index (or fetch the cached index of) an uploaded counts matrix."""
    if not path or not os.path.isfile(path):
        raise UserDataError("An uploaded counts matrix is no longer available on the server. Please upload it again.")
    key = _file_key(path) + (allow_junction_ids,)
    with _LOCK:
        matrix = _EXPRESSION_CACHE.get(key)
        if matrix is not None:
            _EXPRESSION_CACHE.move_to_end(key)
            return matrix
    with _build_lock(key):
        with _LOCK:
            matrix = _EXPRESSION_CACHE.get(key)
        if matrix is None:
            matrix = ExpressionMatrix(path, allow_junction_ids=allow_junction_ids, progress=progress)
            with _LOCK:
                _EXPRESSION_CACHE[key] = matrix
                while len(_EXPRESSION_CACHE) > _MAX_CACHED_FILES:
                    _, evicted = _EXPRESSION_CACHE.popitem(last=False)
                    evicted.close()
        return matrix


# ---------------------------------------------------------------------------
# Background preprocessing jobs (so large uploads never tie up a single long HTTP request)
# ---------------------------------------------------------------------------

_JOBS: 'OrderedDict[str, Dict]' = OrderedDict()
_MAX_JOBS = 32


def start_preprocessing_job(upload: Dict) -> str:
    """
    Parse and index an upload in a background thread.

    Returns a job id; poll it with ``get_preprocessing_job``. The job dict has
    ``state`` (``running`` / ``done`` / ``error``), ``message`` and ``fraction``
    (progress of the current step, 0-1) while running, ``summary`` when done and
    ``error`` (a message for the user) when it failed.
    """
    import uuid
    job_id = uuid.uuid4().hex
    job = {'state': 'running', 'message': 'Starting...', 'fraction': 0.0, 'started': time.time(),
           'summary': None, 'error': None, 'upload': dict(upload or {})}
    with _LOCK:
        _JOBS[job_id] = job
        while len(_JOBS) > _MAX_JOBS:
            _JOBS.popitem(last=False)

    def report(message: str, fraction: Optional[float]) -> None:
        job['message'] = message
        job['fraction'] = fraction

    def run() -> None:
        try:
            dataset = UserDataset.from_upload(job['upload'])
            job['summary'] = dataset.preprocess(progress=report)
            job['state'] = 'done'
        except UserDataError as exc:
            job['error'] = str(exc)
            job['state'] = 'error'
        except Exception as exc:  # unexpected: keep the details for the user and the terminal
            import traceback
            traceback.print_exc()
            job['error'] = f"Unexpected error while processing your files ({type(exc).__name__}: {exc})"
            job['state'] = 'error'

    threading.Thread(target=run, name=f'user-data-preprocess-{job_id[:8]}', daemon=True).start()
    return job_id


def get_preprocessing_job(job_id: Optional[str]) -> Optional[Dict]:
    """Snapshot of a preprocessing job (``None`` if the id is unknown, e.g. after a server restart)."""
    with _LOCK:
        job = _JOBS.get(job_id) if job_id else None
        return dict(job) if job is not None else None


def _memo(key: tuple, compute: Callable[[], object]):
    with _LOCK:
        if key in _RESULT_CACHE:
            _RESULT_CACHE.move_to_end(key)
            return _RESULT_CACHE[key]
    value = compute()
    with _LOCK:
        _RESULT_CACHE[key] = value
        while len(_RESULT_CACHE) > _MAX_CACHED_RESULTS:
            _RESULT_CACHE.popitem(last=False)
    return value


def clear_user_data_caches() -> None:
    """Drop every cached parse / per-gene result (uploaded files are left alone)."""
    with _LOCK:
        _GTF_CACHE.clear()
        for matrix in _EXPRESSION_CACHE.values():
            matrix.close()
        _EXPRESSION_CACHE.clear()
        _RESULT_CACHE.clear()


def cleanup_old_uploads(upload_root: str, max_age_hours: float = 24.0) -> int:
    """
    Delete upload session folders under ``upload_root`` that have not been
    touched for ``max_age_hours``. Returns the number of folders removed.
    """
    removed = 0
    if not upload_root or not os.path.isdir(upload_root):
        return removed
    cutoff = time.time() - max_age_hours * 3600
    root = os.path.realpath(upload_root)
    for entry in os.scandir(root):
        try:
            if not entry.is_dir(follow_symlinks=False):
                continue
            if entry.name == '_cache':
                # binary indexes of counts matrices: expire them one by one
                for child in os.scandir(entry.path):
                    if child.is_file() and child.stat().st_mtime < cutoff:
                        os.remove(child.path)
                        removed += 1
                continue
            newest = entry.stat().st_mtime
            for child in os.scandir(entry.path):
                newest = max(newest, child.stat().st_mtime)
            if newest < cutoff:
                shutil.rmtree(entry.path, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def remove_session_uploads(upload_root: str, session_id: str, keep_paths=()) -> int:
    """
    Delete the upload folders of one upload session (named ``<session_id>_...``) right away, except
    folders that still hold a file listed in ``keep_paths`` (the dataset currently being viewed).
    Returns the number of folders removed.
    """
    removed = 0
    if not session_id or not upload_root or not os.path.isdir(upload_root):
        return removed
    root = os.path.realpath(upload_root)
    keep_dirs = {os.path.dirname(os.path.realpath(path)) for path in keep_paths if path}
    for entry in os.scandir(root):
        try:
            if entry.is_dir(follow_symlinks=False) and entry.name.startswith(f"{session_id}_"):
                if os.path.realpath(entry.path) in keep_dirs:
                    continue
                shutil.rmtree(entry.path, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def validate_uploaded_file(path: str, kind: str, modality: str = LONGREAD) -> Tuple[bool, str]:
    """
    Cheap check that runs the moment an upload finishes.

    ``kind`` is ``'structure'`` or ``'counts'``. Returns ``(is_valid, message)``.
    """
    if not path or not os.path.isfile(path):
        return False, "The upload did not reach the server - please try again."
    if kind == 'structure':
        return quick_validate_gtf(path)
    return validate_counts_matrix_format(path, allow_junction_ids=(modality == SHORTREAD))


# ---------------------------------------------------------------------------
# Isoform hashing (re-uses the hash implementation from isoform_utils)
# ---------------------------------------------------------------------------

# Set this to override the hash implementation (used by the tests).
HASH_FUNCTION: Optional[Callable[[list, list], str]] = None


def _get_hash_function() -> Callable[[list, list], str]:
    global HASH_FUNCTION
    if HASH_FUNCTION is None:
        from isoform_utils import calculate_single_isoform_hash
        HASH_FUNCTION = calculate_single_isoform_hash
    return HASH_FUNCTION


def isoform_hash(exons: List[Tuple[int, int]]) -> str:
    """
    Hash ID of a transcript from its exons (1-based inclusive GTF coordinates).

    Mirrors ``isoform_utils.parse_gtf_and_calculate_hashes``: coordinates are
    shifted to the 0-based PSL convention before hashing, and mono-exonic
    transcripts (no splice junctions) get no hash.
    """
    if len(exons) < 2:
        return ''
    tstarts = [start - 1 for start, _ in exons]
    blocksizes = [end - (start - 1) for start, end in exons]
    try:
        return _get_hash_function()(tstarts, blocksizes)
    except Exception as exc:  # never let a single odd transcript break the table
        print(f"[USER DATA] Could not hash transcript: {exc}")
        return ''


_ENSEMBL_TRANSCRIPT_RE = re.compile(r'^ENS[A-Z]*T\d+')
# An Ensembl/GENCODE transcript ID anywhere inside a transcript ID (e.g. ``L2HGDH::ENST00000267436.9``).
_EMBEDDED_ENSEMBL_TRANSCRIPT_RE = re.compile(r'ENS[A-Z]*T\d+')


def _embedded_transcript_ids(transcript_id: str) -> List[str]:
    """Unversioned Ensembl/GENCODE transcript IDs contained in ``transcript_id``."""
    return _EMBEDDED_ENSEMBL_TRANSCRIPT_RE.findall(transcript_id or '')


# ---------------------------------------------------------------------------
# Perplexity (isoplex)
# ---------------------------------------------------------------------------

def compute_perplexity_metrics(expression: pd.DataFrame, gene_id: str = 'gene') -> Optional[Dict]:
    """
    Isoform-diversity metrics of one gene from a transcripts x samples TPM table.

    Uses ``isoplex`` (https://github.com/fairliereese/isoplex) when it is
    installed and otherwise an equivalent built-in implementation of the same
    definitions (isoform ratio pi, Shannon entropy in bits, perplexity =
    2**entropy, effective isoforms = top round(perplexity) isoforms by pi).
    The "global" values are computed on TPMs summed across samples, exactly as
    isoplex's ``compute_multi_sample_isoform_metrics`` does; per-sample
    perplexities are computed sample by sample.

    Returns: 
        * ``None`` when the gene has no expression at all
        * Otherwise returns a dict with ``engine``, ``gene_potential``, 
          ``entropy``, ``perplexity``, ``n_effective``, ``pi`` / ``effective`` 
          (per transcript), ``sample_perplexity`` (per sample), ``n_samples``
          and ``n_expressed_samples``.
    """
    if expression is None or expression.empty:
        return None

    expression = expression.loc[~expression.index.duplicated(keep='first')]
    expression = expression.clip(lower=0).fillna(0.0)
    n_samples = expression.shape[1]
    expressed = expression.loc[:, expression.sum(axis=0) > 0]
    if expressed.shape[1] == 0:
        return None

    metrics = None
    try:
        import isoplex  # noqa: F401  (optional dependency)
    except ImportError:
        isoplex = None

    if isoplex is not None:
        try:
            metrics = _perplexity_with_isoplex(isoplex, expressed, gene_id)
        except Exception as exc:
            print(f"[USER DATA] isoplex failed ({exc}); falling back to the built-in perplexity implementation")

    if metrics is None:
        metrics = _perplexity_builtin(expressed)

    metrics['n_samples'] = int(n_samples)
    metrics['n_expressed_samples'] = int(expressed.shape[1])
    metrics['gene_average_tpm'] = float(expression.sum(axis=0).mean())
    return metrics


def _perplexity_with_isoplex(isoplex, expression: pd.DataFrame, gene_id: str) -> Dict:
    """
    Per-sample and global metrics with isoplex's ``compute_global_isoform_metrics``.

    This is what ``isoplex.compute_multi_sample_isoform_metrics`` does internally
    (one call per sample, then one call on the TPMs summed across samples); the
    cross-sample extras of that wrapper (breadth, variance) are not needed here.
    """
    def run(values: pd.Series) -> pd.DataFrame:
        table = pd.DataFrame({
            'gene_id': gene_id,
            'transcript_id': [str(t) for t in values.index],
            'tpm_input': values.to_numpy(dtype=float),
        })
        return isoplex.compute_global_isoform_metrics(
            table, gene_col='gene_id', feature_col='transcript_id', expression_type='tpm'
        )

    if expression.shape[1] > MAX_ISOPLEX_SAMPLES:
        sample_perplexity = _sample_perplexities(expression)
    else:
        sample_perplexity = {}
        for sample in expression.columns:
            if expression[sample].sum() <= 0:
                continue
            sample_perplexity[str(sample)] = float(run(expression[sample])['perplexity'].iloc[0])

    global_df = run(expression.sum(axis=1))
    first = global_df.iloc[0]
    return {
        'engine': 'isoplex',
        'gene_potential': int(first['n_detected_features']),
        'entropy': float(first['entropy']),
        'perplexity': float(first['perplexity']),
        'n_effective': int(first['n_effective']),
        'pi': dict(zip(global_df['transcript_id'], global_df['pi'].astype(float))),
        'effective': dict(zip(global_df['transcript_id'], global_df['effective'].astype(bool))),
        'sample_perplexity': sample_perplexity,
    }


def _entropy_bits(values: np.ndarray) -> float:
    values = values[values > 0]
    if values.size == 0:
        return float('nan')
    pi = values / values.sum()
    return float(-(pi * np.log2(pi)).sum())


def _sample_perplexities(expression: pd.DataFrame) -> Dict[str, float]:
    """Per-sample perplexity (2 ** Shannon entropy of the isoform ratios), vectorised over samples."""
    values = expression.to_numpy(dtype=float)
    totals = values.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        pi = np.where(totals > 0, values / totals, 0.0)
        terms = np.where(pi > 0, pi * np.log2(pi), 0.0)
    perplexity = 2.0 ** (-terms.sum(axis=0))
    return {str(sample): float(p) for sample, p, total in zip(expression.columns, perplexity, totals) if total > 0}


def _perplexity_builtin(expression: pd.DataFrame) -> Dict:
    sample_perplexity = _sample_perplexities(expression)

    totals = expression.sum(axis=1)
    totals = totals[totals > 0]
    pi = totals / totals.sum()
    entropy = _entropy_bits(totals.to_numpy(dtype=float))
    perplexity = float(2 ** entropy)
    n_effective = int(round(perplexity))
    ranks = pi.rank(method='first', ascending=False).astype(int)
    return {
        'engine': 'built-in',
        'gene_potential': int(len(totals)),
        'entropy': entropy,
        'perplexity': perplexity,
        'n_effective': n_effective,
        'pi': {str(k): float(v) for k, v in pi.items()},
        'effective': {str(k): bool(v <= n_effective) for k, v in ranks.items()},
        'sample_perplexity': sample_perplexity,
    }


# ---------------------------------------------------------------------------
# Junction helpers
# ---------------------------------------------------------------------------

def _collect_junctions(transcripts: List[Dict]) -> 'OrderedDict[Tuple[int, int], List[str]]':
    """
    Splice junctions implied by a set of transcripts.

    A junction is ``(last base of the upstream exon, first base of the downstream
    exon)`` in 1-based GTF coordinates - the same convention Isoform Gazer uses
    when it matches its own junctions against GENCODE. Returns
    ``{(start, end): [transcript_id, ...]}`` sorted by position.
    """
    junctions: Dict[Tuple[int, int], List[str]] = {}
    for transcript in transcripts:
        exons = transcript['exons']
        for (_, upstream_end), (downstream_start, _) in zip(exons, exons[1:]):
            if downstream_start - upstream_end < 2:  # overlapping / abutting exons: no intron
                continue
            junctions.setdefault((upstream_end, downstream_start), []).append(transcript['transcript_id'])
    return OrderedDict(sorted(junctions.items()))


def _splice_site_clusters(junction_keys: List[Tuple[int, int]]) -> List[int]:
    """Cluster junctions that share a donor or acceptor site (LeafCutter-style). Returns a cluster id per junction."""
    parent = list(range(len(junction_keys)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_site: Dict[Tuple[str, int], int] = {}
    for i, (start, end) in enumerate(junction_keys):
        for site in (('s', start), ('e', end)):
            j = by_site.setdefault(site, i)
            if j != i:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(junction_keys))]


# ---------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------

def _chrom_name(chrom: str) -> str:
    """Chromosome name without UCSC / Ensembl style differences ('chr1' == '1', 'chrM' == 'MT')."""
    name = str(chrom)
    if name.lower().startswith('chr'):
        name = name[3:]
    return 'MT' if name.upper() in ('M', 'MT') else name.upper()


def _existing(path: Optional[str]) -> Optional[str]:
    return path if path and os.path.isfile(path) else None


def _sanitize_column_id(label: str) -> str:
    return re.sub(r'[^0-9A-Za-z]+', '_', str(label)).strip('_') or 'sample'


def _round(value, digits: int = 4):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, digits)


class UserDataset:
    """
    One user upload: a long-read GTF (+ optional counts matrix) and/or a
    short-read GTF (+ optional counts matrix).

    Instances are cheap to create because only hold file paths. Parsed indices
    are fetched lazily from the module-level cache, so the same object can be
    rebuilt from the small ``dcc.Store`` payloads inside every callback.
    """

    def __init__(self,
                 longread_gtf: Optional[str] = None,
                 longread_counts: Optional[str] = None,
                 shortread_gtf: Optional[str] = None,
                 shortread_counts: Optional[str] = None,
                 longread_name: str = '',
                 shortread_name: str = '',
                 species: str = 'Human',
                 gencode_release: Optional[str] = None):
        self.longread_gtf = _existing(longread_gtf)
        self.longread_counts = _existing(longread_counts)
        self.shortread_gtf = _existing(shortread_gtf)
        self.shortread_counts = _existing(shortread_counts)
        self.longread_name = (longread_name or '').strip() or DEFAULT_LONGREAD_NAME
        self.shortread_name = (shortread_name or '').strip() or DEFAULT_SHORTREAD_NAME
        self.species = species or 'Human'
        # GENCODE release merged into the upload (always one of the releases offered for the species)
        self.gencode_release = valid_release(self.species, gencode_release)

    # -- construction -------------------------------------------------------

    @classmethod
    def from_upload(cls, upload: Optional[Dict]) -> 'UserDataset':
        """Build from the single dict kept in the pending / processed upload stores."""
        upload = upload or {}
        return cls(
            longread_gtf=upload.get('longread_structure_path'),
            longread_counts=upload.get('longread_counts_path'),
            shortread_gtf=upload.get('shortread_structure_path'),
            shortread_counts=upload.get('shortread_counts_path'),
            longread_name=upload.get('longread_name', ''),
            shortread_name=upload.get('shortread_name', ''),
            species=upload.get('species', 'Human'),
            gencode_release=upload.get('gencode_release'),
        )

    # -- what was uploaded --------------------------------------------------

    @property
    def has_longread(self) -> bool:
        return self.longread_gtf is not None

    @property
    def has_shortread(self) -> bool:
        return self.shortread_gtf is not None

    @property
    def has_longread_counts(self) -> bool:
        return self.has_longread and self.longread_counts is not None

    @property
    def has_shortread_counts(self) -> bool:
        return self.has_shortread and self.shortread_counts is not None

    @property
    def is_empty(self) -> bool:
        return not (self.has_longread or self.has_shortread)

    @property
    def cache_key(self) -> tuple:
        # the GENCODE release only counts once it is loaded: results computed while it was still being
        # prepared (without GENCODE transcripts) must not be served after it is ready
        active_release = self.gencode_release if self.reference_index() is not None else None
        return (self.longread_gtf, self.longread_counts, self.shortread_gtf, self.shortread_counts, active_release)

    @property
    def reference_label(self) -> str:
        """'GENCODE V50' etc."""
        return release_label(self.gencode_release)

    def layout_config(self) -> Dict:
        """Which panels of the Query view should be visible for this upload."""
        return {
            'show_structure': not self.is_empty,
            'show_longread_clustergram': self.has_longread_counts,
            'show_shortread_clustergram': self.has_shortread_counts,
            'show_isoform_table': self.has_longread,
            'show_junction_table': self.has_shortread,
            'longread_name': self.longread_name,
            'shortread_name': self.shortread_name,
        }

    # -- lazily parsed files ------------------------------------------------

    def index(self, modality: str, progress=None) -> Optional[GTFIndex]:
        path = self.longread_gtf if modality == LONGREAD else self.shortread_gtf
        return get_gtf_index(path, progress=progress) if path else None

    def expression(self, modality: str, progress=None) -> Optional[ExpressionMatrix]:
        if modality == LONGREAD:
            if not self.has_longread_counts:
                return None
            return get_expression_matrix(self.longread_counts, progress=progress)
        if not self.has_shortread_counts:
            return None
        return get_expression_matrix(self.shortread_counts, allow_junction_ids=True, progress=progress)

    # -- preprocessing (runs when the user hits Submit) ----------------------

    def check_inputs(self) -> None:
        """Raise ``UserDataError`` unless the combination of uploaded files makes sense."""
        if self.is_empty:
            raise UserDataError(
                "Please upload a GTF for at least one modality (long-read and/or short-read)."
            )

    def preprocess(self, progress: Optional[Callable[[str, Optional[float]], None]] = None) -> Dict:
        """
        Parse and index every uploaded file (cached) and return a summary:
        ``{'n_genes': int, 'modalities': [ {...}, ... ], 'warnings': [str, ...]}``.

        ``progress(message, fraction)`` is called while the files are read.
        """
        self.check_inputs()
        summary = {'n_genes': 0, 'modalities': [], 'warnings': []}
        genes = set()

        def step(label: str):
            if progress is None:
                return None
            progress(f"{label}...", 0.0)
            return lambda fraction, detail: progress(f"{label}: {detail}", fraction)

        for modality, name in ((LONGREAD, self.longread_name), (SHORTREAD, self.shortread_name)):
            if (self.longread_gtf if modality == LONGREAD else self.shortread_gtf) is None:
                continue
            index = self.index(modality, progress=step(f"Indexing the {name} GTF"))
            if index is None:
                continue
            genes.update(index.genes)
            entry = {
                'modality': modality,
                'name': name,
                'n_genes': index.n_genes,
                'n_transcripts': index.n_transcripts,
                'median_transcripts_per_gene': index.median_transcripts_per_gene,
                'has_counts': False,
            }

            matrix = self.expression(modality, progress=step(f"Reading the {name} counts matrix"))
            if matrix is not None:
                if progress is not None:
                    progress(f"Matching {name} transcripts to the counts matrix...", 1.0)
                entry.update({
                    'has_counts': True,
                    'n_samples': matrix.n_samples,
                    'n_features': matrix.n_rows,
                    'normalized_from_counts': matrix.has_raw_counts,
                    'junction_level': matrix.is_junction_level,
                    'has_sample_groups': matrix.has_sample_groups,
                    'n_ignored_columns': len(matrix.ignored_columns),
                    'ignored_columns': matrix.ignored_columns[:6],
                    'n_superseded_columns': len(matrix.superseded_columns),
                    'superseded_example': matrix.superseded_columns[0] if matrix.superseded_columns else None,
                    'n_coerced_values': matrix.n_coerced_values,
                    'coercion_examples': matrix.coercion_examples[:3],
                })
                if not matrix.samples:  # cannot happen (validation ran first), but never show an empty matrix
                    raise UserDataError(f"No sample columns were found in the {name} counts matrix.")
                if not matrix.is_junction_level:
                    matched = matrix.n_matching(index.transcript_ids)
                    entry['n_matched_transcripts'] = matched
                    if matched == 0:
                        raise UserDataError(
                            f"None of the transcript IDs in the {name} counts matrix match the transcript_id "
                            "values in its GTF. Please check that both files use the same identifiers."
                        )
                    if matched < index.n_transcripts:
                        summary['warnings'].append(
                            f"{name}: {index.n_transcripts - matched:,} of {index.n_transcripts:,} GTF transcripts "
                            "are missing from the counts matrix and will be shown with zero expression."
                        )
                if matrix.ignored_columns:
                    shown = ', '.join(matrix.ignored_columns[:6])
                    print(f"[USER DATA] {name}: {len(matrix.ignored_columns)} column(s) read as annotation, "
                          f"not as samples: {shown}", flush=True)
                if matrix.superseded_columns:
                    dropped, kept = matrix.superseded_columns[0]
                    print(f"[USER DATA] {name}: {len(matrix.superseded_columns)} raw count column(s) skipped in "
                          f"favour of normalized values (e.g. {dropped} -> {kept})", flush=True)
                if matrix.n_coerced_values:
                    print(f"[USER DATA] {name}: {matrix.n_coerced_values:,} value(s) could not be read as numbers "
                          "and were treated as 0:", flush=True)
                    for column, row, value in matrix.coercion_examples:
                        print(f"[USER DATA]     {column} at data row {row:,}: '{value}'", flush=True)
            summary['modalities'].append(entry)

        summary['n_genes'] = len(genes)

        # the GENCODE annotation merged into the upload (downloaded and indexed once per server)
        if self.gencode_release:
            def reference_progress(message: str, fraction: Optional[float]) -> None:
                if progress is not None:
                    progress(message, fraction)
            try:
                reference = get_reference_index(self.gencode_release, prepare=True, progress=reference_progress)
                summary['gencode'] = {'label': self.reference_label, 'n_genes': reference.n_genes,
                                      'n_transcripts': reference.n_transcripts}
            except UserDataError as exc:
                summary['warnings'].append(
                    f"{exc} Your data is shown without GENCODE transcripts; pick a release in the Query tab to retry."
                )

        if progress is not None:
            progress("Done", 1.0)
        return summary

    # -- genes --------------------------------------------------------------

    def has_user_gene(self, gene: str) -> bool:
        """True when the gene is in one of the uploaded GTFs."""
        return any(
            index is not None and index.has_gene(gene)
            for index in (self.index(LONGREAD), self.index(SHORTREAD))
        )

    def has_gene(self, gene: str) -> bool:
        """True when the gene is in the upload or in the merged GENCODE annotation."""
        if self.has_user_gene(gene):
            return True
        reference = self.reference_index()
        return (reference is not None and reference.has_gene(gene)
                and gene not in self._reference_genes_of_user_genes())

    def search_genes(self, query: Optional[str] = None, limit: int = 50, include: Optional[str] = None) -> List[str]:
        """
        Gene names for the dropdowns (union of both modalities and the merged GENCODE annotation),
        always containing ``include`` if it exists.
        """
        merged: List[str] = []
        seen = set()
        if include and self.has_gene(include):
            merged.append(include)
            seen.add(include)
        candidates: List[str] = []
        for modality in (LONGREAD, SHORTREAD):
            index = self.index(modality)
            if index is not None:
                candidates.extend(index.search_genes(query, limit))
        reference = self.reference_index()
        if reference is not None:
            # a GENCODE gene the upload lists under another key (e.g. its gene_id) is found under that key
            user_key_of = {name: key for key, name in self._reference_gene_map().items()}
            candidates.extend(user_key_of.get(g, g) for g in reference.search_genes(query, limit))
        needle = (query or '').strip().lower()
        candidates.sort(key=lambda g: (not g.lower().startswith(needle), g.upper()))
        for gene in candidates:
            if gene not in seen:
                seen.add(gene)
                merged.append(gene)
            if len(merged) >= limit + (1 if include else 0):
                break
        return merged

    # -- structures ---------------------------------------------------------

    def structure_modality(self, gene: str) -> Optional[str]:
        """Modality whose transcripts are drawn in the structure plot (long-read wins when both have the gene)."""
        for modality in (LONGREAD, SHORTREAD):
            index = self.index(modality)
            if index is not None and index.has_gene(gene):
                return modality
        return None

    def junction_modality(self, gene: str) -> Optional[str]:
        """
        Modality the junctions come from: the short-read GTF when uploaded, else imputed from long-read,
        else (a gene only GENCODE has) imputed from the GENCODE transcripts.
        """
        for modality in (SHORTREAD, LONGREAD):
            index = self.index(modality)
            if index is not None and index.has_gene(gene):
                return modality
        if self.reference_transcripts(gene):
            return GENCODE_SOURCE
        return None

    def transcripts(self, gene: str, modality: Optional[str] = None) -> List[Dict]:
        """Transcripts of a gene in one uploaded GTF (``GENCODE_SOURCE``: the GENCODE transcripts the upload lacks)."""
        modality = modality or self.structure_modality(gene)
        if modality == GENCODE_SOURCE:
            return self.reference_transcripts(gene)
        index = self.index(modality) if modality else None
        return index.gene_transcripts(gene) if index is not None else []

    # -- merged GENCODE annotation -------------------------------------------

    def reference_index(self) -> Optional[GTFIndex]:
        """The parsed GENCODE release of this upload, or ``None`` while it is not prepared yet."""
        try:
            return get_reference_index(self.gencode_release) if self.gencode_release else None
        except UserDataError:
            return None

    def _reference_genes_of_user_genes(self) -> set:
        """GENCODE gene names that the upload already lists under another key (e.g. its gene_id)."""
        return set(self._reference_gene_map().values())

    def _reference_gene_map(self) -> Dict[str, str]:
        """
        Uploaded gene key -> GENCODE gene name, for uploaded genes whose key is not itself a GENCODE
        gene name but whose gene_id (or key) is a GENCODE gene_id, version suffix ignored.
        """
        def compute() -> Dict[str, str]:
            reference = self.reference_index()
            mapping: Dict[str, str] = {}
            if reference is None:
                return mapping
            for modality in (LONGREAD, SHORTREAD):
                index = self.index(modality)
                if index is None:
                    continue
                for gene in index.genes:
                    if gene in mapping or reference.has_gene(gene):
                        continue
                    key = reference.gene_key_for_id(index.gene_id(gene)) or reference.gene_key_for_id(gene)
                    if key is not None:
                        mapping[gene] = key
            return mapping
        if self.reference_index() is None:
            return {}
        return _memo((self.cache_key, 'reference_gene_map'), compute)

    def reference_gene(self, gene: str) -> Optional[str]:
        """GENCODE gene name of a gene shown in the app (``None`` when GENCODE does not have it)."""
        reference = self.reference_index()
        if reference is None or not gene:
            return None
        mapped = self._reference_gene_map().get(gene)
        if mapped is not None:
            return mapped
        return gene if reference.has_gene(gene) else None

    def reference_transcripts(self, gene: str) -> List[Dict]:
        """
        GENCODE transcripts of a gene that the upload does not already have, in GENCODE order.

        A GENCODE transcript is left out when an uploaded transcript of the gene has the same ID
        (version ignored), contains its ID (e.g. ``L2HGDH::ENST00000267436.9``) or has exactly the
        same exons. Entries look like ``GTFIndex.gene_transcripts``
        entries with ``source`` = ``GENCODE_SOURCE``; their chromosome is written like the upload's.
        """
        reference = self.reference_index()
        if reference is None:
            return []

        def compute() -> List[Dict]:
            key = self.reference_gene(gene)
            if key is None:
                return []
            uploaded = self.transcripts(gene, LONGREAD) + self.transcripts(gene, SHORTREAD)
            uploaded_ids = {t['transcript_id'].split('.')[0] for t in uploaded}
            for t in uploaded:  # GENCODE IDs embedded in uploaded IDs, e.g. L2HGDH::ENST00000267436.9
                uploaded_ids.update(_embedded_transcript_ids(t['transcript_id']))
            uploaded_chains = {tuple(t['exons']) for t in uploaded}
            chrom = uploaded[0]['chrom'] if uploaded else None
            extra = []
            for transcript in reference.gene_transcripts(key):
                if chrom is not None and _chrom_name(chrom) != _chrom_name(transcript['chrom']):
                    return []  # same name, different locus: not the uploaded gene
                if (transcript['transcript_id'].split('.')[0] in uploaded_ids
                        or tuple(transcript['exons']) in uploaded_chains):
                    continue
                extra.append(dict(transcript, chrom=chrom or transcript['chrom'], source=GENCODE_SOURCE))
            return extra
        return _memo((self.cache_key, 'reference_transcripts', gene), compute)

    def display_transcripts(self, gene: str) -> List[Dict]:
        """
        Every transcript drawn for a gene: the uploaded ones (structure GTF, ``source`` = its modality)
        followed by the GENCODE transcripts the upload lacks. ``id`` values continue across both, so
        they match the rows of the isoform master table.
        """
        def compute() -> List[Dict]:
            modality = self.structure_modality(gene)
            uploaded = [dict(t, source=modality) for t in self.transcripts(gene, modality)] if modality else []
            next_id = max((t['id'] for t in uploaded), default=0) + 1
            extra = [dict(t, id=next_id + i) for i, t in enumerate(self.reference_transcripts(gene))]
            return uploaded + extra
        return _memo((self.cache_key, 'display_transcripts', gene), compute)

    def reference_annotation(self, gene: str) -> Optional[Dict]:
        """
        The gene in the merged GENCODE release, in the shape the tables and plots use to flag annotated
        isoforms / junctions: ``{'available', 'hashes', 'junctions', 'transcript_ids', 'label'}``.
        ``None`` while the release is not prepared (callers then fall back to the database reference).
        """
        reference = self.reference_index()
        if reference is None:
            return None

        def compute() -> Dict:
            key = self.reference_gene(gene)
            transcripts = reference.gene_transcripts(key) if key else []
            hashes, junctions, transcript_ids = set(), set(), set()
            for transcript in transcripts:
                transcript_ids.add(transcript['transcript_id'])
                transcript_ids.add(transcript['transcript_id'].split('.')[0])
                hash_id = isoform_hash(transcript['exons'])
                if hash_id:
                    hashes.add(hash_id)
                junctions.update(_collect_junctions([transcript]).keys())
            return {
                'available': bool(transcripts),
                'hashes': frozenset(hashes),
                'junctions': frozenset(junctions),
                'transcript_ids': frozenset(transcript_ids),
                'label': self.reference_label,
            }
        return _memo((self.cache_key, 'reference_annotation', gene), compute)

    def gene_info(self, gene: str) -> Dict:
        transcripts = self.display_transcripts(gene)
        if not transcripts:
            return {}
        return {
            'gene_name': gene,
            'gene_id': transcripts[0]['gene_id'],
            'chrom': transcripts[0]['chrom'],
            'strand': transcripts[0]['strand'],
            'start': min(t['start'] for t in transcripts),
            'end': max(t['end'] for t in transcripts),
        }

    def junctions(self, gene: str) -> List[Dict]:
        """
        Splice junctions of a gene.

        Each entry: ``junction_id`` (``chrom_start_end_strand``), ``start``, ``end``,
        ``source`` (modality they were derived from), ``transcripts`` (supporting
        transcripts in the source GTF) and ``matched_transcripts`` (long-read
        transcripts using the same junction when a long-read GTF was uploaded,
        otherwise the same as ``transcripts``).

        With a junction-level short-read counts matrix, ``in_gtf`` tells the junctions of the
        GTF's transcripts apart from novel ones: junctions that are only in the matrix, lie
        inside the gene on its strand and have reads in at least one sample. ``matrix_id`` is
        the junction's row in that matrix (``None`` when the matrix does not have it).
        """
        return _memo((self.cache_key, 'junctions', gene), lambda: self._junctions(gene))

    def _junctions(self, gene: str) -> List[Dict]:
        source = self.junction_modality(gene)
        if source is None:
            return []
        source_transcripts = self.transcripts(gene, source)
        if not source_transcripts:
            return []
        chrom = source_transcripts[0]['chrom']
        strand = source_transcripts[0]['strand']
        collected = _collect_junctions(source_transcripts)

        longread_map = None
        if source == SHORTREAD and self.has_longread:
            longread_map = _collect_junctions(self.transcripts(gene, LONGREAD))

        # rows of a junction-level short-read matrix inside the gene, in Isoform Gazer coordinates
        matrix_ids: Dict[Tuple[int, int], str] = {}
        matrix = self.expression(SHORTREAD) if source == SHORTREAD and self.has_shortread_counts else None
        if matrix is not None and matrix.is_junction_level:
            offset = self.junction_coordinate_offset()
            gene_start = min(t['start'] for t in source_transcripts)
            gene_end = max(t['end'] for t in source_transcripts)
            for start, end, matrix_id in matrix.junctions_between(chrom, strand, gene_start, gene_end + offset):
                matrix_ids.setdefault((start - offset, end + offset), matrix_id)
        else:
            matrix = None

        junctions = []
        for (start, end), supporting in collected.items():
            matched = longread_map.get((start, end), []) if longread_map is not None else supporting
            junctions.append({
                'junction_id': f"{chrom}_{start}_{end}_{strand}",
                'chrom': chrom,
                'strand': strand,
                'start': start,
                'end': end,
                'source': source,
                'transcripts': list(supporting),
                'matched_transcripts': list(matched),
                'in_gtf': True,
                'matrix_id': matrix_ids.get((start, end)),
            })

        # novel junctions: in the counts matrix but not in the GTF, with reads in at least one sample
        novel = [(key, matrix_id) for key, matrix_id in matrix_ids.items() if key not in collected]
        if novel:
            values = matrix.rows([matrix_id for _, matrix_id in novel], normalize=False)
            values = values.loc[~values.index.duplicated(keep='first')]
            with np.errstate(invalid='ignore'):
                has_reads = (values.to_numpy(dtype=float) > 0).any(axis=1)
            supported = {matrix_id for matrix_id, keep in zip(values.index, has_reads) if keep}
            for (start, end), matrix_id in novel:
                if matrix_id not in supported or end - start < 2:
                    continue
                junctions.append({
                    'junction_id': f"{chrom}_{start}_{end}_{strand}",
                    'chrom': chrom,
                    'strand': strand,
                    'start': start,
                    'end': end,
                    'source': source,
                    'transcripts': [],
                    'matched_transcripts': list(longread_map.get((start, end), [])) if longread_map is not None else [],
                    'in_gtf': False,
                    'matrix_id': matrix_id,
                })
            junctions.sort(key=lambda junction: (junction['start'], junction['end']))
        return junctions

    def junction_coordinate_offset(self) -> int:
        """
        How the junction IDs of a junction-level short-read matrix relate to Isoform Gazer's
        junction coordinates (last base of the upstream exon, first base of the downstream exon).

        Aligners report the intron instead (its first and last base, as in STAR's ``SJ.out.tab``),
        which is one base further in on both sides. Both conventions are accepted: the one under
        which more of the GTF's junctions are found in the matrix is used. Returns 0 (exon
        boundaries) or 1 (intron coordinates).
        """
        return _memo((self.cache_key, 'junction_coordinate_offset'), self._junction_coordinate_offset)

    def _junction_coordinate_offset(self) -> int:
        matrix = self.expression(SHORTREAD) if self.has_shortread_counts else None
        index = self.index(SHORTREAD)
        if matrix is None or index is None or not matrix.is_junction_level:
            return 0
        known = {}
        for (chrom, strand), (starts, ends, _) in matrix.junction_positions().items():
            known[(chrom, strand)] = set(zip(starts.tolist(), ends.tolist()))
        hits = [0, 0]
        checked = 0
        for gene in index.genes:
            transcripts = index.gene_transcripts(gene)
            if not transcripts:
                continue
            present = known.get((matrix._chrom_key(transcripts[0]['chrom']), transcripts[0]['strand']))
            if not present:
                continue
            for start, end in _collect_junctions(transcripts):
                checked += 1
                hits[0] += (start, end) in present
                hits[1] += (start + 1, end - 1) in present
            if checked >= 20000:
                break
        offset = 1 if hits[1] > hits[0] else 0
        print(f"[USER DATA] junction IDs of {self.shortread_name}: "
              f"{'intron coordinates (as reported by aligners)' if offset else 'exon-boundary coordinates'} "
              f"({hits[offset]:,} of {checked:,} GTF junctions checked were found)", flush=True)
        return offset

    # -- expression ---------------------------------------------------------

    def isoform_expression(self, gene: str, modality: str = LONGREAD) -> Optional[pd.DataFrame]:
        """
        Transcripts x samples expression (TPM; raw counts are normalised to CPM
        with the full library size) for the gene's transcripts, in GTF order.
        Transcripts missing from the matrix are zero-filled. ``None`` when no
        transcript-level matrix was uploaded for the modality or the gene is absent.
        """
        return _memo((self.cache_key, 'isoform_expression', gene, modality),
                     lambda: self._isoform_expression(gene, modality))

    def _isoform_expression(self, gene: str, modality: str) -> Optional[pd.DataFrame]:
        matrix = self.expression(modality)
        if matrix is None or matrix.is_junction_level:
            return None
        transcript_ids = [t['transcript_id'] for t in self.transcripts(gene, modality)]
        if not transcript_ids:
            return None
        values = matrix.rows(transcript_ids)
        values = values.loc[~values.index.duplicated(keep='first')]
        return values.reindex(transcript_ids).fillna(0.0)

    def isoform_abundance(self, gene: str, modality: str = LONGREAD,
                          tissue: Optional[str] = None) -> Optional[pd.Series]:
        """
        Average TPM per transcript of the gene: across all samples, or across the samples of
        one tissue / cell line. ``None`` without a transcript-level counts matrix.
        """
        expression = self.isoform_expression(gene, modality)
        if expression is None or expression.empty:
            return None
        if tissue:
            tissue_of = self.expression(modality).tissue_of()
            columns = [label for label in expression.columns if tissue_of.get(label) == tissue]
            if columns:
                return expression[columns].mean(axis=1)
        return expression.mean(axis=1)

    def junction_psi(self, gene: str) -> Optional[pd.DataFrame]:
        """
        Junctions x samples PSI for the gene, or ``None`` without short-read counts.

        * transcript-level short-read matrix: PSI is imputed as (expression of the
          transcripts that use the junction) / (expression of the transcripts
          whose span covers the junction).
        * junction-level matrix (first column ``junction_id``): ``*_psi`` columns
          are used as-is; count columns are divided by the total of the junctions
          sharing a splice site with it (LeafCutter-style cluster).

        Undefined values (zero denominator) are NaN.
        """
        return _memo((self.cache_key, 'junction_psi', gene), lambda: self._junction_psi(gene))

    def _junction_psi(self, gene: str) -> Optional[pd.DataFrame]:
        matrix = self.expression(SHORTREAD)
        if matrix is None:
            return None
        junctions = self.junctions(gene)
        if not junctions or junctions[0]['source'] != SHORTREAD:
            return None
        junction_ids = [j['junction_id'] for j in junctions]

        if matrix.is_junction_level:
            # rows are looked up by position (so either coordinate convention and either chromosome
            # naming works); junctions the matrix does not have count as zero reads
            matrix_ids = [j.get('matrix_id') for j in junctions]
            raw = matrix.rows([m for m in matrix_ids if m], normalize=False)
            raw = raw.loc[~raw.index.duplicated(keep='first')].reindex(matrix_ids)
            raw.index = junction_ids
            psi_columns = set(matrix.psi_labels())
            clusters = np.array(_splice_site_clusters([(j['start'], j['end']) for j in junctions]))
            result = pd.DataFrame(index=junction_ids, columns=raw.columns, dtype=float)
            for label in raw.columns:
                column = raw[label].to_numpy(dtype=float)
                if label in psi_columns:
                    result[label] = column
                    continue
                counts = np.nan_to_num(column, nan=0.0)
                totals = np.zeros_like(counts)
                for cluster in np.unique(clusters):
                    member = clusters == cluster
                    totals[member] = counts[member].sum()
                with np.errstate(divide='ignore', invalid='ignore'):
                    result[label] = np.where(totals > 0, counts / totals, np.nan)
            return result

        expression = self.isoform_expression(gene, SHORTREAD)
        if expression is None or expression.empty:
            return None
        transcripts = self.transcripts(gene, SHORTREAD)
        position = {t['transcript_id']: i for i, t in enumerate(transcripts)}
        n_junctions, n_transcripts = len(junctions), len(transcripts)
        uses = np.zeros((n_junctions, n_transcripts), dtype=float)
        spans = np.zeros((n_junctions, n_transcripts), dtype=float)
        tx_start = np.array([t['start'] for t in transcripts])
        tx_end = np.array([t['end'] for t in transcripts])
        for j, junction in enumerate(junctions):
            for transcript_id in junction['transcripts']:
                uses[j, position[transcript_id]] = 1.0
            spans[j] = (tx_start <= junction['start']) & (tx_end >= junction['end'])
        values = expression.to_numpy(dtype=float)
        numerator = uses @ values
        denominator = spans @ values
        with np.errstate(divide='ignore', invalid='ignore'):
            psi = np.where(denominator > 0, numerator / denominator, np.nan)
        return pd.DataFrame(psi, index=junction_ids, columns=expression.columns)

    def junction_detected(self, gene: str) -> Optional[Dict[str, bool]]:
        """
        Whether each junction of the gene was captured by the short-read data: ``{junction_id: bool}``.

        A junction is detected when it has support (reads, or a PSI above zero) in at least one
        sample. ``None`` when there is no short-read counts matrix to tell.
        """
        psi = self.junction_psi(gene)
        if psi is None:
            return None
        with np.errstate(invalid='ignore'):
            detected = (psi.to_numpy(dtype=float) > 0).any(axis=1)
        return {junction_id: bool(flag) for junction_id, flag in zip(psi.index, detected)}

    def gene_metrics(self, gene: str) -> Optional[Dict]:
        """Perplexity metrics from the long-read matrix (or the short-read transcript matrix if that is all there is)."""
        def compute():
            for modality in (LONGREAD, SHORTREAD):
                expression = self.isoform_expression(gene, modality)
                if expression is not None and not expression.empty:
                    index = self.index(modality)
                    metrics = compute_perplexity_metrics(expression, index.gene_id(gene) or gene)
                    if metrics is not None:
                        metrics['modality'] = modality
                    return metrics
            return None
        return _memo((self.cache_key, 'gene_metrics', gene), compute)

    # -- sizes (for plot heights) -------------------------------------------

    def feature_counts(self, gene: str) -> Dict[str, int]:
        return {
            'n_transcripts': len(self.display_transcripts(gene)),
            'n_junctions': len(self.junctions(gene)),
            'n_isoform_rows': len(self.transcripts(gene, LONGREAD)) if self.has_longread_counts else 0,
            'n_junction_rows': len(self.junctions(gene)) if self.has_shortread_counts else 0,
        }

    # -- master tables ------------------------------------------------------

    def tissues(self, modality: str = LONGREAD) -> List[str]:
        """Tissues / cell lines of the samples in a modality's counts matrix (in file order)."""
        matrix = self.expression(modality)
        if matrix is None:
            return []
        return list(dict.fromkeys(sample['tissue'] for sample in matrix.samples))

    def _expression_columns(self) -> List[Tuple[str, str, List[str]]]:
        """
        Expression columns of the isoform table as ``[(column id, column name, [sample labels]), ...]``.

        Up to ``MAX_TABLE_EXPRESSION_COLUMNS`` samples get one TPM column each. Larger
        cohorts get one average-TPM column per tissue / cell line instead (if those fit),
        because a DataTable with hundreds of columns - and the megabytes of row data behind
        it - makes the browser unusable. The full matrix stays available through the
        clustergram and the "Download Expression Data" button.
        """
        matrix = self.expression(LONGREAD)
        if matrix is None or matrix.is_junction_level:
            return []

        if matrix.n_samples <= MAX_TABLE_EXPRESSION_COLUMNS:
            groups = [(f'{label} TPM', [label]) for label in matrix.sample_labels]
        else:
            by_tissue: Dict[str, List[str]] = {}
            for sample in matrix.samples:
                by_tissue.setdefault(sample['tissue'], []).append(sample['label'])
            if len(by_tissue) > MAX_TABLE_EXPRESSION_COLUMNS:
                return []
            groups = [(f'{tissue} Average TPM (n={len(labels)})', labels) for tissue, labels in by_tissue.items()]

        columns, used = [], set()
        for name, labels in groups:
            column_id = TPM_COLUMN_PREFIX + _sanitize_column_id(name)
            base, n = column_id, 2
            while column_id in used:
                column_id = f"{base}_{n}"
                n += 1
            used.add(column_id)
            columns.append((column_id, name, labels))
        return columns

    def isoform_columns(self) -> Tuple[List[Dict], List[str]]:
        """DataTable column definitions (and hidden column ids) of the long-read isoform master table."""
        columns = [
            {'name': 'id', 'id': 'id', 'type': 'numeric'},
            {'name': 'Gene Name', 'id': 'gene_name', 'type': 'text'},
            {'name': 'Gene Id', 'id': 'gene_id', 'type': 'text'},
            {'name': 'Transcript Id', 'id': 'transcript_id', 'type': 'text'},
            {'name': 'Hash Id', 'id': 'hash_id', 'type': 'text'},
            {'name': 'Source', 'id': 'transcript_source', 'type': 'text'},
            {'name': 'Isoform Annotated', 'id': 'isoform_annotated', 'type': 'numeric'},
            {'name': 'Isoform Number Of Exons', 'id': 'isoform_number_of_exons', 'type': 'numeric'},
        ]
        has_expression = self.expression(LONGREAD) is not None and not self.expression(LONGREAD).is_junction_level
        if has_expression:
            columns.extend([
                {'name': 'Isoform Average TPM', 'id': 'isoform_average_tpm', 'type': 'numeric'},
                {'name': 'Isoform Max TPM', 'id': 'isoform_max_tpm', 'type': 'numeric'},
                {'name': 'Isoform Expressed Samples', 'id': 'isoform_expressed_samples', 'type': 'numeric'},
                {'name': 'Isoform Ratio', 'id': 'isoform_ratio', 'type': 'numeric'},
                {'name': 'Isoform Effective', 'id': 'isoform_effective', 'type': 'numeric'},
            ])
            columns.extend(
                {'name': name, 'id': column_id, 'type': 'numeric'}
                for column_id, name, _ in self._expression_columns()
            )
        return columns, ['id']

    def junction_columns(self) -> Tuple[List[Dict], List[str]]:
        """DataTable column definitions (and hidden column ids) of the short-read junction master table."""
        columns = [
            {'name': 'id', 'id': 'id', 'type': 'numeric'},
            {'name': 'Gene Name', 'id': 'gene_name', 'type': 'text'},
            {'name': 'Gene Id', 'id': 'gene_id', 'type': 'text'},
            {'name': 'Junction Id', 'id': 'junction_id', 'type': 'text'},
            {'name': 'Junction Annotated', 'id': 'junction_annotated', 'type': 'numeric'},
            {'name': 'Junction Transcript Count', 'id': 'junction_transcript_count', 'type': 'numeric'},
        ]
        if self.has_shortread_counts:
            columns.append({'name': 'Junction In GTF', 'id': 'junction_in_gtf', 'type': 'numeric'})
            columns.append({'name': 'Junction Detected', 'id': 'junction_detected', 'type': 'numeric'})
            columns.append({'name': 'Junction Average PSI', 'id': 'junction_average_psi', 'type': 'numeric'})
        columns.append({'name': 'Matched Transcript Ids', 'id': 'matched_transcript_ids', 'type': 'text'})
        return columns, ['id', 'matched_transcript_ids']

    def isoform_table(self, gene: str, reference: Optional[Dict] = None) -> List[Dict]:
        """
        Rows of the long-read isoform master table for a gene: the uploaded long-read transcripts,
        then the GENCODE transcripts the upload lacks (no expression values, ``transcript_source``
        names the release).

        ``reference`` (optional) carries ``hashes`` and ``transcript_ids`` of the
        Isoform Gazer / GENCODE reference for the same gene; a transcript counts
        as annotated when its ID is an Ensembl transcript ID, matches a reference
        transcript ID, or its hash matches a reference isoform.
        """
        if not self.has_longread:
            return []
        transcripts = self.transcripts(gene, LONGREAD)
        reference_transcripts = [t for t in self.display_transcripts(gene) if t.get('source') == GENCODE_SOURCE]
        if not transcripts and not reference_transcripts:
            return []

        reference = reference or {}
        reference_hashes = reference.get('hashes') or set()
        reference_ids = reference.get('transcript_ids') or set()

        expression = self.isoform_expression(gene, LONGREAD) if transcripts else None
        metrics = self.gene_metrics(gene) if expression is not None else None
        if metrics is not None and metrics.get('modality') != LONGREAD:
            metrics = None
        expression_columns = []
        if expression is not None:
            position = {label: i for i, label in enumerate(expression.columns)}
            expression_columns = [
                (column_id, [position[label] for label in labels if label in position])
                for column_id, _, labels in self._expression_columns()
            ]

        rows = []
        for transcript in transcripts:
            transcript_id = transcript['transcript_id']
            hash_id = isoform_hash(transcript['exons'])
            annotated = bool(
                _ENSEMBL_TRANSCRIPT_RE.match(transcript_id)
                or transcript_id in reference_ids
                or transcript_id.split('.')[0] in reference_ids
                or any(t in reference_ids for t in _embedded_transcript_ids(transcript_id))
                or (hash_id and hash_id in reference_hashes)
            )
            row = {
                'id': transcript['id'],
                'gene_name': gene,
                'gene_id': transcript['gene_id'],
                'transcript_id': transcript_id,
                'hash_id': hash_id,
                'transcript_source': self.longread_name,
                'isoform_annotated': int(annotated),
                'isoform_number_of_exons': len(transcript['exons']),
            }
            if expression is not None:
                values = expression.loc[transcript_id].to_numpy(dtype=float)
                row['isoform_average_tpm'] = _round(values.mean()) if values.size else 0.0
                row['isoform_max_tpm'] = _round(values.max()) if values.size else 0.0
                row['isoform_expressed_samples'] = int((values > 0).sum())
                if metrics is not None:
                    row['isoform_ratio'] = _round(metrics['pi'].get(transcript_id, 0.0))
                    row['isoform_effective'] = int(bool(metrics['effective'].get(transcript_id, False)))
                else:
                    row['isoform_ratio'] = None
                    row['isoform_effective'] = None
                for column_id, positions in expression_columns:
                    row[column_id] = _round(values[positions].mean()) if positions else None
            rows.append(row)

        if expression is not None:
            rows.sort(key=lambda r: -(r.get('isoform_average_tpm') or 0.0))

        # GENCODE transcripts the uploaded data lacks are listed after the uploaded ones, without expression values
        for transcript in reference_transcripts:
            row = {
                'id': transcript['id'],
                'gene_name': gene,
                'gene_id': transcript['gene_id'],
                'transcript_id': transcript['transcript_id'],
                'hash_id': isoform_hash(transcript['exons']),
                'transcript_source': self.reference_label,
                'isoform_annotated': 1,
                'isoform_number_of_exons': len(transcript['exons']),
            }
            if expression is not None:
                row.update({'isoform_average_tpm': None, 'isoform_max_tpm': None, 'isoform_expressed_samples': None,
                            'isoform_ratio': None, 'isoform_effective': None})
                for column_id, _ in expression_columns:
                    row[column_id] = None
            rows.append(row)
        return rows

    def junction_table(self, gene: str, reference: Optional[Dict] = None) -> List[Dict]:
        """
        Rows of the short-read junction master table for a gene (empty without a short-read GTF).

        ``reference['junctions']`` is an optional set of ``(start, end)`` reference
        junctions used to fill the ``junction_annotated`` column.
        """
        if not self.has_shortread:
            return []
        junctions = self.junctions(gene)
        if not junctions or junctions[0]['source'] != SHORTREAD:
            return []

        reference = reference or {}
        reference_junctions = reference.get('junctions')
        gene_id = self.index(SHORTREAD).gene_id(gene)
        psi = self.junction_psi(gene)
        average_psi = None
        if psi is not None and not psi.empty:
            with np.errstate(invalid='ignore'):
                average_psi = psi.mean(axis=1, skipna=True)

        detected = self.junction_detected(gene) or {}

        rows = []
        for i, junction in enumerate(junctions):
            row = {
                'id': i + 1,
                'gene_name': gene,
                'gene_id': gene_id,
                'junction_id': junction['junction_id'],
                'junction_annotated': (
                    int((junction['start'], junction['end']) in reference_junctions)
                    if reference_junctions is not None and reference.get('available') else None
                ),
                'junction_transcript_count': len(junction['transcripts']),
                'matched_transcript_ids': '|'.join(junction['matched_transcripts']),
            }
            if self.has_shortread_counts:
                row['junction_in_gtf'] = int(junction.get('in_gtf', True))
                row['junction_detected'] = int(detected.get(junction['junction_id'], False))
                row['junction_average_psi'] = (
                    _round(average_psi.get(junction['junction_id'])) if average_psi is not None else None
                )
            rows.append(row)

        if self.has_shortread_counts:
            rows.sort(key=lambda r: (r['junction_average_psi'] is None, -(r['junction_average_psi'] or 0.0)))
        return rows

    # -- summary ------------------------------------------------------------

    def gene_summary(self, gene: str, reference_summary: Optional[Dict] = None) -> Dict[str, List[Tuple[str, str]]]:
        """
        ``{'gene': [(label, value), ...], 'orf': [(label, value), ...]}`` for the
        Gene-Level / ORF-Level summary blocks.

        ``reference_summary`` holds the Isoform Gazer reference values for the
        gene (``gene_protein_category``, ``gene_perplexity``, ``orf_potential``,
        ``orf_perplexity``, ``orf_expressed_samples``) or is empty/None when the
        gene is not part of the reference.
        """
        reference_summary = reference_summary or {}
        gene_items: List[Tuple[str, str]] = []
        orf_items: List[Tuple[str, str]] = []

        def fmt(value, digits=2):
            rounded = _round(value, digits)
            return 'N/A' if rounded is None else f"{rounded:.{digits}f}"

        def fmt_int(value):
            try:
                return str(int(value))
            except (TypeError, ValueError):
                return 'N/A'

        category = reference_summary.get('gene_protein_category')
        if category is not None:
            gene_items.append(('Gene Protein Category:', str(category)))
        gene_items.append(('ENCODE4 Gene Perplexity:', fmt(reference_summary.get('gene_perplexity'))))

        metrics = self.gene_metrics(gene)
        if metrics is not None:
            name = self.longread_name if metrics.get('modality') == LONGREAD else self.shortread_name
            sample_values = list(metrics['sample_perplexity'].values())
            gene_items.extend([
                ('Number of detected transcripts:', fmt_int(metrics['gene_potential'])),
                (f'{name} Gene Perplexity:', fmt(metrics['perplexity'])),
                ('Effective isoforms:', fmt_int(metrics['n_effective'])),
                ('Median per-sample Gene Perplexity:',
                 fmt(float(np.median(sample_values))) if sample_values else 'N/A'),
                ('Gene Average TPM:', fmt(metrics['gene_average_tpm'])),
                ('Gene Expressed Samples:', f"{metrics['n_expressed_samples']} / {metrics['n_samples']}"),
            ])
        elif self.has_longread_counts or self.has_shortread_counts:
            gene_items.append(('Gene Perplexity:', 'N/A'))
        else:
            gene_items.append(('Gene Perplexity:', 'N/A (no counts matrix)'))

        junctions = self.junctions(gene)
        if junctions and junctions[0]['source'] == SHORTREAD:
            # only junctions the user measured; those imputed from the transcripts are not a result
            gene_items.append(('Number of junctions:', str(len(junctions))))

        if reference_summary:
            orf_items = [
                ('ENCODE4 number of detected ORFs:', fmt_int(reference_summary.get('orf_potential'))),
                ('ENCODE4 ORF Perplexity:', fmt(reference_summary.get('orf_perplexity'))),
                ('ENCODE4 ORF Expressed Samples:', fmt_int(reference_summary.get('orf_expressed_samples'))),
            ]
        return {'gene': gene_items, 'orf': orf_items}


# ---------------------------------------------------------------------------
# In-memory table querying (filter_query / sort_by of dash_table.DataTable)
# ---------------------------------------------------------------------------

_FILTER_EXPRESSION_RE = re.compile(
    r'^\s*\{(?P<column>[^}]+)\}\s+(?P<operator>[si]?(?:contains|>=|<=|!=|=|>|<)|eq|ne|gt|lt|ge|le)\s+(?P<value>.*?)\s*$',
    re.S,
)
_OPERATOR_ALIASES = {
    'contains': 'contains', '=': 'eq', 'eq': 'eq', '!=': 'ne', 'ne': 'ne',
    '>': 'gt', 'gt': 'gt', '<': 'lt', 'lt': 'lt', '>=': 'ge', 'ge': 'ge', '<=': 'le', 'le': 'le',
}
_MULTI_VALUE_COLUMNS = {'transcript_id', 'junction_id', 'hash_id'}


def column_is_numeric(columns: List[Dict], column_id: str) -> bool:
    return any(c['id'] == column_id and c.get('type') == 'numeric' for c in columns)


def _parse_filter_query(filter_query: Optional[str]) -> Tuple[List[Tuple[str, str, str]], List[str]]:
    """Split a DataTable ``filter_query`` into ``(column, operator, raw value)`` triples plus unparsable chunks."""
    parsed, unparsed = [], []
    if not filter_query or not filter_query.strip():
        return parsed, unparsed
    for expression in filter_query.split(' && '):
        if not expression.strip():
            continue
        match = _FILTER_EXPRESSION_RE.match(expression)
        if not match:
            unparsed.append(expression.strip())
            continue
        operator = match.group('operator')
        if operator not in _OPERATOR_ALIASES and operator[0] in 'si':
            operator = operator[1:]
        value = match.group('value').strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'`':
            value = value[1:-1]
        parsed.append((match.group('column').strip(), _OPERATOR_ALIASES[operator], value))
    return parsed, unparsed


def validate_table_filter(columns: List[Dict], filter_query: Optional[str]) -> Tuple[bool, Dict[str, str]]:
    """Validate a filter query against a set of DataTable columns. Returns ``(is_valid, {column: message})``."""
    errors: Dict[str, str] = {}
    parsed, unparsed = _parse_filter_query(filter_query)
    for chunk in unparsed:
        errors[chunk] = "Unrecognised filter expression."
    known = {c['id'] for c in columns}
    for column, operator, value in parsed:
        if column not in known:
            errors[column] = "Unknown column."
            continue
        if column_is_numeric(columns, column):
            try:
                float(value)
            except ValueError:
                errors[column] = f"Expected a number (optionally prefixed with =, >, <, >= or <=), got '{value}'."
        elif operator in ('gt', 'lt', 'ge', 'le'):
            errors[column] = "Comparison operators (>, <, >=, <=) only work on numeric columns."
    return (not errors), errors


def _row_matches(row: Dict, column: str, operator: str, value: str, numeric: bool) -> bool:
    cell = row.get(column)
    if numeric:
        if cell is None:
            return False
        try:
            target = float(value)
            cell = float(cell)
        except (TypeError, ValueError):
            return False
        if operator in ('eq', 'contains'):
            return math.isclose(cell, target, rel_tol=1e-9, abs_tol=1e-9)
        if operator == 'ne':
            return not math.isclose(cell, target, rel_tol=1e-9, abs_tol=1e-9)
        return {'gt': cell > target, 'lt': cell < target, 'ge': cell >= target, 'le': cell <= target}[operator]

    text = '' if cell is None else str(cell)
    if column in _MULTI_VALUE_COLUMNS and ',' in value and operator in ('contains', 'eq'):
        return text in {v.strip() for v in value.split(',') if v.strip()}
    if operator == 'contains':
        return value.lower() in text.lower()
    if operator == 'eq':
        return text == value
    if operator == 'ne':
        return text != value
    return False


def apply_table_query(rows: List[Dict],
                      columns: List[Dict],
                      filter_query: Optional[str] = None,
                      sort_by: Optional[List[Dict]] = None) -> List[Dict]:
    """
    Filter and sort table rows in memory, mimicking what the SQL-backed master
    tables do for the built-in data.

    ``filter_query`` uses the DataTable syntax (``{col} scontains abc && {col2} s> 5``);
    text filters are case-insensitive substring matches, numeric columns accept
    ``=, !=, >, <, >=, <=``. ``sort_by`` is the DataTable ``sort_by`` list.
    Rows are never mutated; a new list is returned.
    """
    result = list(rows or [])
    parsed, _ = _parse_filter_query(filter_query)
    known = {c['id'] for c in columns}
    for column, operator, value in parsed:
        if column not in known:
            continue
        numeric = column_is_numeric(columns, column)
        result = [row for row in result if _row_matches(row, column, operator, value, numeric)]

    for spec in reversed(sort_by or []):
        column = spec.get('column_id')
        if column not in known:
            continue
        descending = spec.get('direction') == 'desc'
        numeric = column_is_numeric(columns, column)
        present = [row for row in result if row.get(column) is not None]
        missing = [row for row in result if row.get(column) is None]
        if numeric:
            present.sort(key=lambda row: float(row[column]), reverse=descending)
        else:
            present.sort(key=lambda row: str(row[column]).lower(), reverse=descending)
        result = present + missing
    return result


def cross_filter_rows(isoform_rows: List[Dict],
                      junction_rows: List[Dict],
                      has_isoform_filter: bool,
                      has_junction_filter: bool) -> Tuple[List, List]:
    """
    Bidirectional filtering between the two (already filtered) master tables,
    linking junctions to isoforms through ``matched_transcript_ids``.

    Returns ``(isoform row ids, junction ids)`` to keep. Mirrors the behaviour of
    the built-in data: a filter on one table narrows the other table to the
    features connected to the surviving rows; if nothing is connected the other
    table is left untouched.
    """
    isoform_ids = [row.get('id') for row in isoform_rows or [] if row.get('id') is not None]
    junction_ids = [row.get('junction_id') for row in junction_rows or [] if row.get('junction_id')]

    if not (isoform_rows and junction_rows) or not (has_isoform_filter or has_junction_filter):
        return isoform_ids, junction_ids

    def matched(row: Dict) -> set:
        return {t for t in str(row.get('matched_transcript_ids') or '').split('|') if t}

    final_isoform_ids, final_junction_ids = isoform_ids, junction_ids

    if has_isoform_filter:
        kept_transcripts = {row.get('transcript_id') for row in isoform_rows}
        connected = [row['junction_id'] for row in junction_rows if matched(row) & kept_transcripts]
        if connected:
            final_junction_ids = connected

    if has_junction_filter:
        connected_transcripts = set()
        for row in junction_rows:
            connected_transcripts |= matched(row)
        connected = [row['id'] for row in isoform_rows if row.get('transcript_id') in connected_transcripts]
        if connected:
            final_isoform_ids = connected

    return final_isoform_ids, final_junction_ids
