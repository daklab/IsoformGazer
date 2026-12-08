<table>
<tr>
<td>
  <img src="src/isoformgazer/assets/Isoform-Gazer-Logo.png" alt="Isoform Gazer Logo" width="1000">
</td>
<td>
  <h1 style="margin-bottom:0;">Isoform Gazer</h1>
  <p style="margin-top:5px;"><em>A webtool for visualizing alternative RNA isoforms across publicly available integrated long-read RNA-seq and short-read RNA-seq data or custom uploaded RNA-seq data.</em></p>
</td>
</tr>
</table>

<div align="center">

[![Live Application](https://img.shields.io/badge/Live_Application-isoformgazer.nygenome.org-9b59b6?style=for-the-badge&logo=firefox&logoColor=white)](https://isoformgazer.nygenome.org)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-8e44ad?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-9b59b6?style=for-the-badge)](LICENSE)

</div>

## Quick Start

**For most users, we recommend using the live web application at [isoformgazer.nygenome.org](https://isoformgazer.nygenome.org)**.

The web application provides full access to all features without any installation required.

For local deployment or development, please see the installation instructions below. Please note that the local version utilizes SQLite out of necessity and lacks the same optimized Redis caching and efficiency of the deployed application's PostgreSQL database. Additionally, the resultant SQLite file created based on the prerelease data is large (>10GB).

## Inbuilt Data Overview

Isoform Gazer integrates two complementary data modalities using a shared GTF reference to provide integration across sequencing technologies and datasets: 

### Long-Read Isoform Data (Human & Mouse)

- **Data Sources:** ENCODE4 PacBio long-read RNA-seq
- **Data Overview:** 199,406 RNA transcripts across 55 human cell types and 170,977 transcripts across 9 mouse cell types
- **Data Processing:**
  - Raw reads aligned with Minimap2 and filtered for high-quality mappings (MAPQ ≥ 60)
  - Full-length reads selected based on annotated first and last exon overlap
  - Isoforms collapsed using FLAIR logic based on shared internal junction coordinates
  - High-confidence transcripts required ≥10 supporting reads across all samples
  - Novel isoforms assigned reproducible hash-based identifiers (SHA256)

For a full description of the data processing pipeline, please refer to the associated preprint by [Schertzer, M., Park, S., et al. (2025)](https://www.biorxiv.org/content/10.1101/2025.07.02.662769v1) and [its accompanying repository](https://github.com/daklab/Perplexity_Isoform_MasterTable) for all analysis scripts.

### Single-Cell Smart-seq2 Junction Data (Human & Mouse)

- **Data Sources:** Publicly available Smart-seq2 datasets from:
  - Tabula Sapiens V2 (human)
  - Tabula Muris Senis (mouse)
  - Allen Brain Atlas human brain single-nuclei Smart-seq2
  - Allen Brain Atlas mouse single-nuclei RNA-seq
- **Data Overview:**: 12,491,650 junctions across 50 human cell types and 14,462,791 junctions across 50+ mouse cell types
- **Data Processing:**
  - Splice junctions extracted using Regtools and ATSEmapper pipeline
  - Validated canonical splice site motifs (GT-AG, GC-AG, AT-AC)
  - Annotated relative to long-read derived GTF files for direct integration
  - Alternative Transcript Structure Events (ATSEs) identified via splice graph construction
  - Single-cell counts aggregated into pseudobulk profiles by cell type

For a full description of the data processing pipeline, please refer to the associated LeafletFA preprint by [Isaev, K. (2025)](https://www.biorxiv.org/content/10.64898/2025.12.30.697080v1.abstract) and [the accompanying ATSEmapper pipeline repository](https://github.com/daklab/ATSEmapper) for all analysis scripts.

## Data Availability

To run Isoform Gazer locally, master table data is available through the [v0.0.0 prerelease](https://github.com/daklab/IsoformGazer/releases/tag/v0.0.0).

#### Option 1: Automatic Download (Recommended)
```bash
python src/isoformgazer/download_master_table_data.py
```

#### Option 2: Manual Download

Download the data files from the prerelease and place them in the `src/isoformgazer/data/` directory.

## Installation

> **Note:** Installation is currently supported for **Linux** and **macOS**.

### Option 1: Poetry (Recommended)

**1. Ensure Python 3.12 or greater is installed**
```bash
python3 --version
```

**2. Clone the repository**
```bash
git clone https://github.com/daklab/IsoformGazer.git
cd IsoformGazer
```

**3. Install Poetry** (if not already installed)

Via pipx:
```bash
python3 -m pip install pipx
python3 -m pipx ensurepath
pipx install poetry
```

Or via curl:
```bash
curl -sSL https://install.python-poetry.org | python3 -
```

**4. Install dependencies**
```bash
poetry install
```

> **Tip:** After running `git pull` to update Isoform Gazer, always rerun `poetry install` to ensure dependencies are up to date.

**5. Explore Poetry options** (optional)
```bash
poetry show --help
```

### Option 2: Conda (Coming Soon)

A bioconda recipe and environment creation instructions will be added in a future release.


## Usage

After installing dependencies, launch Isoform Gazer locally:

```bash
poetry run python src/isoformgazer/app.py
```

This will start the application on localhost. Open the displayed address (e.g., `http://127.0.0.1:8050/`) in your browser.


## Visualizing Your Own Data

In addition to visualizing publicly available data, you can use Isoform Gazer to visualize your own long-read and/or short-read RNA-seq data! (Note: this is currently only supported for local usage, but will soon be available at the Isoform Gazer site as well.)

In the app layout, click **Custom User Data** in the header to begin uploading your own long-read and/or short-read data. For each modality you want to view, **a GTF is required and a counts matrix is optional**. Plot defaults will vary depending on what data you upload: 

| Uploaded | Structure plot | Clustergram | Master table |
|---|---|---|---|
| Long-read GTF | Transcripts with junctions inferred from the transcript structure (flagged GENCODE-annotated vs novel) | – | isoforms only |
| Long-read GTF + counts | Same as above, but with transcripts colored by abundance | isoform TPM / log TPM / ratio | isoforms with TPM columns |
| Short-read GTF | GENCODE transcripts + junctions from short-read GTF | – | junctions only |
| Short-read GTF + junction counts | Same as above, but with junctions colored by average PSI, novel junctions in counts but not reference appear in hover data | junction PSI | junctions with average PSI |

Please note the following: 
- If you do not upload a counts / expression matrix for a given modality, Isoform Gazer will not be able to visualize a corresponding expression clustergram. 
- The layout of the application is dynamic and depends on what data was uploaded. For example, when only one modality (or only one counts matrix) is uploaded, its clustergram / master table spans the full width.

### Input files

You may upload the following file types. A single file is accepted for long-read GTF, long-read counts, short-read GTF, and short-read counts. **It is highly recommended that uploaded files are compressed (`.gz`) to speed up data upload and processing.** 

| File | Accepted | Required content |
|---|---|---|
| GTF | `.gtf` or `.gtf.gz` | `exon` records with `transcript_id` and `gene_id` attributes |
| Long-read counts matrix | `.tsv`, `.txt` or `.csv`, optionally `.gz` | `transcript_id` column followed by one column per sample |
| Short-read counts matrix | `.tsv`, `.txt` or `.csv`, optionally `.gz` | `junction_id` column followed by one column per sample (recommended), or transcript-level as a fallback |

- **GTF**: `gene_name` is used for the gene search when present (otherwise `gene_id`). Only `exon` records are read.
- **Counts matrices** are tab- or comma-delimited (detected automatically).
- **Long-read counts matrix**: the first column must be named `transcript_id` (or `isoform_id`) and hold the transcript IDs used in the GTF.
- **Sample columns** are recognized by their name, which must end in a value type (see below). Any other column (gene name, hash ID, ...) is treated as annotation and reported but ignored by the plotting. 
- Values that cannot be read as numbers are treated as 0, and reported in the data summary shown after data upload and before you are given the option to query a gene.

### Short-read data: junction counts

Short reads measure splice junctions directly, so the recommended short-read counts matrix is **junction-level** with one row per junction, and one column per sample:

```
junction_id           K562_control_rep1_counts   K562_control_rep2_counts   K562_treated_rep1_counts
chr18_50267664_50272676_-     41                         38                         12
chr18_50269819_50272676_-     7                          9                          30
```

- The first column must be named `junction_id` and hold `chr_start_end_strand` IDs with strand `+` or `-`. Junctions without a strand are skipped.
- `start` and `end` may be either the **first and last base of the intron**, as aligners report them (for example columns 2 and 3 of STAR's `SJ.out.tab`), or the **last base of the upstream exon and first base of the downstream exon**. Which one a file uses is detected by comparing it with the junctions of the GTF. In the app, junctions are always shown with the exon-boundary coordinates.
- Chromosome names are matched with or without the `chr` prefix.
- Sample columns end in `_counts` (read counts) or `_psi` (PSI you computed yourself), and follow the naming rules below. Read counts are converted to PSI within each group of junctions that share a splice site.
- The short-read GTF is still required, as it provides the genes and the transcripts drawn in the structure plot.
<!--->
How the matrix and the GTF are combined for a gene:

| Junction is in | Shown as |
|---|---|
| GTF and matrix, with reads | colored by average PSI |
| matrix only, with reads in at least one sample, inside the gene on its strand | **novel** junction, colored by average PSI |
| GTF only, or no reads in any sample | **greyed out** (not detected in the short-read data) |

The junction table has `Junction In GTF` and `Junction Detected` columns (1 / 0) to filter on.


**Transcript-level fallback.** A short-read matrix whose first column is `transcript_id` (for example Salmon, RSEM
or kallisto TPMs for the transcripts of the GTF) also works. Junction PSI is then derived from the transcript
values: the summed abundance of the transcripts using a junction divided by that of the transcripts spanning it.
There are no novel junctions in this case, and the transcripts themselves are not colored by these values -
transcript abundance is only shown for long-read data.
<!--->

### Naming counts matrix sample columns (tissues and replicates)

Each sample column should be named with the following format:
```
{sample_id}[_{tissue}][_rep{N}]_{type}
```
where the tissue and the replicate number are each optional. The following example combinations are all accepted: 

| Column name | Sample | Tissue / group | Replicate |
|---|---|---|---|
| `donor1_liver_rep1_TPM` | `donor1` | `liver` | 1 |
| `donor1_liver_TPM` | `donor1` | `liver` | – |
| `donor1_rep1_TPM` | `donor1` | – | 1 |
| `donor1_TPM` | `donor1` | – | – |

- **`type`** (required, any capitalization) says what the values are:
  - `counts` (or `count`): raw counts, normalized to counts per million using the column's total over the whole file
  - `cpm` or `tpm`: used as they are
  - `psi`: only in a junction-level short-read matrix
- **`tissue`** is any label that groups samples: a tissue, organ, cell line, cell type or condition.
- **`rep{N}`** is the literal text `rep` followed by a number (`rep1`, `Rep02`). Columns that share a sample ID and
  tissue and differ only in the replicate number are replicates of one sample.
- The parts are separated by underscores, and the name is read from the right: type, then an optional `rep{N}`, then
  the tissue. Everything left of that is the sample ID. So **sample IDs may contain underscores, but tissue names may
  not** - write `HepG2` or `frontal-cortex`, not `frontal_cortex`. For the same reason a sample ID with an underscore
  needs a tissue: `donor_A_rep1_cpm` is read as sample `donor`, tissue `A`.
- A sample without a tissue is its own group.
- If one sample has several columns (for example both `_counts` and `_cpm`), only the most processed one is used
  (`psi` > `tpm` > `cpm` > `counts`).

Options in the **Custom** tab depend on what was uploaded, so an option such as averaging across replicates in the clustergram will only appear if the user-uploaded data supports it.

### Perplexity Calculations on User Data 
Gene-level perplexity for uploaded data is computed with [isoplex](https://github.com/fairliereese/isoplex) when it is installed. However, isoplex currently pins `numpy<2`, which conflictswith this project's `numpy>=2.2`, so it is not listed as a dependency. To use it, you can install it without its pins:

```bash
poetry run pip install --no-deps isoplex
```
If isoplex is not installed directly, we use an equivalent built-in implementation to still display perplexity stats for all uploaded user data in the Gene-Level Summary section of the Query tab. 


<!--->
| Option | Appears when |
|---|---|
| Color by Average PSI | a short-read counts matrix was uploaded (junctions imputed from long-read transcripts have no PSI) |
| Color by Abundance | a long-read counts matrix was uploaded |
| Isoform Clustermap Sample Averaging: By Tissue | the long-read sample columns name a tissue |
| Isoform Clustermap Sample Averaging: By Replicate | the long-read sample columns carry `rep{N}` |
| Tissue Labels | the long-read sample columns name a tissue |
| Cell Type Labels | the short-read sample columns name a cell type / tissue |

Sample averaging defaults to None (every sample is its own column) and is hidden when the long-read columns name
neither tissues nor replicates. Tissues are also what "Sample Group Abundance" colors the transcripts by, and what
the hover text of the clustergrams reports as the sample group.

### Other behavior to know about

- Files are parsed once in the background with a progress display; afterwards each gene only reads its own rows.
- Uploads are kept on the server for 24 hours.
- Without a short-read GTF, junctions are imputed from the long-read transcripts and flagged as GENCODE-annotated
  or novel. With one, the junctions shown are those of the short-read transcripts.
- A transcript counts as annotated when its ID is an Ensembl transcript ID, matches a reference transcript of the
  gene, or has the same exon structure as one.
- With more than 40 samples the isoform table shows one average-TPM column per tissue instead of one column per
  sample (the full matrix stays available in the clustergram and through "Download Expression Data").
- Clustergrams with more than 600 sample columns are drawn without the sample dendrogram, with samples grouped by
  tissue.
- All structure-plot customizations of the built-in data also work on uploaded data: click a transcript or junction
  to give it its own color, and color transcripts by average or sample-group abundance.


**Large files (multi-GB)**

- Uploads are written to `ISOFORMGAZER_UPLOAD_DIR` (default: `<system temp>/isoformgazer_uploads`). Each upload needs
  its own size in free space there, plus about 4 bytes per value of a counts matrix for its index. Point the variable
  at a larger disk if needed: `ISOFORMGAZER_UPLOAD_DIR=/data/ig_uploads poetry run python src/isoformgazer/app.py`
- When Isoform Gazer runs on your own computer you do not need to upload at all: paste the path of the GTF / counts
  matrix into the box under each upload area and the file is read in place. This is on by default when the app is
  started with `python src/isoformgazer/app.py` and off when it is served by a production server
  (`ISOFORMGAZER_ALLOW_LOCAL_PATHS=1` / `0` overrides it - only enable it where every user may read the server's files).
- Gzipped files (`.gtf.gz`, `.tsv.gz`) are read directly and upload far faster.
- `ISOFORMGAZER_MAX_UPLOAD_MB` sets the per-file upload limit (default 20480 = 20 GB).
<!--->

## Contributing

Isoform Gazer is under active development. Please feel free to submit feedback, open issues or pull requests, or contact 
me directly regarding ideas for features.

## License

See [LICENSE](LICENSE) for details.


## Acknowledgments

Isoform Gazer is developed and maintained by the [Knowles Lab](https://daklab.github.io/) at the New York Genome Center: 
- **Julia T. Lewandowski**: Application backend and front-end development, database design and management, deployment
- **Megan D. Schertzer**: ENCODE4 PacBio LRS data processing and analysis
- **Keren Isaev**: Single-cell SRS data processing and analysis
- **Stella H. Park**: ENCODE4 PacBio LRS data processing and analysis
- **David A. Knowles**: Project support, supervision, and funding 

We sincerely thank and acknowledge **Steve Brock** (Principal Scientific System Administrator, New York Genome Center) for his extensive support in the successful deployment of this webtool. 

## Citations 
Reese, F. et al. (2023). The ENCODE4 long-read RNA-seq collection reveals distinct classes of transcript structure diversity. bioRxiv, doi: 10.1101/2023.05.15.540865.

Quake, S. & The Tabula Sapiens Consortium (2024). Tabula Sapiens reveals transcription factor expression, senescence effects, and sex-specific features in cell types from 28 human organs and tissues. bioRxiv, doi: 10.1101/2024.12.03.626516.

The Tabula Muris Consortium (2020). A single-cell transcriptomic atlas characterizes ageing tissues in the mouse. Nature, 583, 590–595. 

Yao, Z., Velthoven N., Nguyen, T., et al. (2021). A taxonomy of transcriptomic cell types across the isocortex and hippocampal formation. Cell, 184, 3222-3241. 

Bakken, T., Jorstad, N., Hu, Q., et al. (2021) Comparative cellular analysis of motor cortex in human, marmoset, and mouse. Nature, 598, 111-119.

Schertzer, M.D., Park, S.H., Su, J. et al. Perplexity as a metric for isoform diversity in the human transcriptome. Genome Biol 27, 373 (2026). https://doi.org/10.1186/s13059-026-04260-2

Isaev et al. (2025). LeafletFA: A comprehensive framework for alternative splicing analysis
from single cell RNA-seq data. bioRxiv, doi: https://doi.org/10.64898/2025.12.30.697080
