# 20 years of UK Biobank

A place to develop analysis and infrastructure related to the history of the UK Biobank —
what its publication corpus contains, how it grew, what it is about, how much of the world's
literature it represents, and what it has led to outside academia.

## Setup

```bash
mamba create -n ukbb20 python=3.12 pip  # once, if the environment does not exist
mamba activate ukbb20
python -m pip install -r requirements-analysis.txt
python -m ipykernel install --user --name ukbb20 --display-name "Python (ukbb20)"
```

In Jupyter or VS Code, select **Python (ukbb20)** as the notebook kernel. Check
`sys.executable` in a notebook cell to confirm it points to that environment;
activating an environment in a terminal does not switch an already running kernel.
Restart the kernel after changing installed packages.

`requirements-analysis.txt` covers the active notebooks, shared analysis helpers and
notebook runner. It preserves the fixed name-inference datasets and patent Louvain
implementation. Use a dedicated environment; it does not include unrelated packages
from a general-purpose base environment. Data-creation pipelines retain their own
requirements files under `src/data_creation/`.

Optional dependencies are installed only for the corresponding features:

- `python -m pip install bitsandbytes` for CUDA 4-bit validation models.
- `python -m pip install anthropic` for explicitly enabled paid collaboration
  classification; analysis of saved labels does not require it.
- `python -m pip install leidenalg` for the optional patent-clustering comparison.
- `python -m pip install xlrd` if loading legacy `.xls` collaboration labels;
  `.xlsx` support is included through `openpyxl`.

Helvetica regular and bold must be installed as system fonts; pip cannot supply
them. Model checkpoints and the research data are also separate from Python packages.

The corpus is `data/showcase/showcase+/showcase_plus_all_endpoint.parquet` (26,109
publications, 2013–2026). **`data/`, `output/`, `logs/` and `doc/` are gitignored**,
so a fresh clone has code and settings only.

Figures are saved under `output/figures/`, including patent figures in
`output/figures/data_analysis/04_non_academic/patent/` and geography/network figures in
`output/figures/data_analysis/05_author_characteristics/geography/` and `network/`.
The legacy root `fig/` directory has been retired; use `FIG_PATENT`, `FIG_GEOGRAPHY`,
and `FIG_NETWORK` from `utils.shared_paths` for these outputs. All notebook PNG exports use
500 dpi, enforced by `PNG_DPI` in `src/utils/shared_style.py`; inline display resolution
is configured separately. All figures use Helvetica; panel headings contain only bold,
left-aligned letters (A, B, C, ...), with no descriptive or figure-wide titles.
Put descriptions in axis labels, legends or notebook captions. The shared title,
display and export helpers enforce this policy. Rerun a notebook to regenerate
existing figures with these settings.

Display figures through `display_figure` or `show_figures` from `utils.shared_style`.
Each figure is followed by its repository-relative export paths and a suggested
caption in the notebook. Captions and methodological footnotes belong below the
image, not in the exported artwork; caption text sidecars are not generated.

Main-paper figure numbers follow the manuscript rather than analysis execution order.
Their canonical stems are defined once in `utils.shared_paths.MAIN_FIGURE_STEMS`:

| manuscript figure | source | output stem |
|---|---|---|
| 1 | supplied UK Biobank overview infographic | `figure_01_evolution_and_research_impact` |
| 2 | `01_growth.ipynb` | `01_01_figure_02_growth_and_reach` |
| 3 | `05_author_characteristics.ipynb` | `05_01_figure_03_author_characteristics` |
| 4 | `02_content.ipynb` | `02_01_figure_04_content_composition` |
| 5 | `03_academic_impact.ipynb` | `03_01_figure_05_academic_impact` |
| 6 | `04_non_academic.ipynb` | `04_01_figure_06_non_academic_reach` |

Figure 1 is stored under `output/figures/manuscript/`; Figures 2-6 remain in their
analysis-specific directories. Supplementary figure numbering is analysis-local and is
not changed by the manuscript main-figure order.

The author-characteristics notebook exports the top 30 authors by individual UK Biobank
h-index to `output/tables/data_analysis/05_author_characteristics/` as
`top_30_authors_by_ukb_h_index.csv` and an editable `.docx` table. The author-indexed
ranking uses 2013–2025 publications and runs immediately after loading the cohort,
before the network and field-normalised citation analyses. Word export uses `python-docx`,
included in `requirements-analysis.txt`.

The consolidated `src/data_analysis/02_content.ipynb` combines BERTopic and category
composition. It exports one main figure (FOR L4 and RCDC above stacked topic shares),
category-detail, coverage/breadth and rank-flow supplements, plus topic robustness when
verified diagnostics are available. Source tables and artifact manifests are retained;
suggested captions appear below the figures in the notebook. The previous
two content notebooks are preserved under `_archived/` and do not run in the batch.

Notebook 02 first checks for a fitted model in the selected window’s output directory,
then for the supplied frozen `output/bertopic/showcase_plus_id_topics.csv`. It verifies
the file hash and training dates before joining assignments to eligible publication IDs.
The frozen model covers 2013–2025. Its time series also requires the current
publication year to fall within the training years. Papers without an assignment still enter the
eligible corpus for the FoR and RCDC panels.
If results are missing, the five-configuration, five-seed robustness analysis runs once;
embeddings and successful parameter/seed runs are cached independently. Set
`RUN_TOPIC_MODELLING = False` to inspect the classification analyses without fitting,
or `FORCE_TOPIC_REFIT = True` to deliberately refit. Plotting cells only read results.
The default grid runs serially. On a machine with enough CPU and memory, optionally set
`UKB_TOPIC_WORKERS=2` (or call `ensure_topic_results(workers=2)`) to use two independent
fit processes. Coherence scoring and checkpoint writes remain in the coordinator;
completed seeds are reused with the same corpus/configuration keys in either mode.

Never hardcode a path. Every notebook opens with the same bootstrap header and takes its
paths from the registry:

```python
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "utils").is_dir())
sys.path.insert(0, str(ROOT / "src"))
from utils import shared_paths as P
P.bootstrap()
```

Load the corpus through `utils.shared_showcase.load_showcase()`, never `pd.read_parquet`
directly — the nested columns are JSON and hand-rolled parsers fail *silently* against them.

Show only project-relative paths in notebook output and logs using `P.raw_path(path)`.
Never display raw absolute paths or `Path` object representations. The shared bootstrap
is silent; print a readable data summary when a notebook needs a status update.

## The analyses

| slug | what it asks | docs |
|---|---|---|
| `00_dataset` | is the corpus clean and complete? | — |
| `01_growth` | how did publication volume grow? | — |
| `02_content` | what is the research about? | [methodology](doc/02_content_methodology.md) · [report](doc/02_content_report.md) |
| `03_academic_impact` | how much of the world's work in a field is UK Biobank's, and does it land better? | [methodology](doc/03_academic_impact_methodology.md) · [report](doc/03_academic_impact_report.md) |
| `04_non_academic` | what has it led to — trials, patents, policy, attention, collaboration? | [methodology](doc/04_non_academic_methodology.md) · [report](doc/04_non_academic_report.md) |
| `05_authors` | who writes it, where, and with whom? | [report](doc/05_authors_report.md) *(partly superseded)* |
| `06_bespoke_analysis` | six conference graphics on growth, scientific reach, clinical trials, patents and policy | [notebook](src/data_analysis/06_bespoke_analysis.ipynb) |

Notebooks run in slug order; within a slug, in numeric order. Several are currently blocked
or broken — [`doc/STATE.md`](doc/STATE.md) lists exactly which, and why.

Set the inclusive `analysis_window.start_date` and `end_date` in
`universal_settings.yml`. The manuscript default is 2013-01-01 through 2025-12-31.
If you change the YAML in Jupyter, restart the kernel and run from the first cell.
For a single run, override either date from the repository root:

```bash
bash run_analysis_notebooks.sh --end-date 2026-12-01 --only 01_growth 02_content 03_academic_impact 04_non_academic 05_author_characteristics
```

Figures, tables, fitted results and run logs are written below
`output/<start-date>_through_<end-date>/`. For example, the command above writes
to `output/2013-01-01_through_2026-12-01/`. Paths to generated analysis products
elsewhere in this guide are relative to that window’s output root. Raw inputs,
the frozen topic model and the locked classifier-validation inputs are shared.

The 1 December 2026 handoff contains 30,199 publication records. The analysis reads
the source flags, LLM votes and work-level publication decisions from
`data/showcase/showcase+/showcase_plus_all_endpoints_wide.parquet`. The local
`local/pre_20261201_handoff/` directory holds backups of inputs the import replaced.
`local/ukb_analysis_inputs_20261201.sha256.json` records the verified paths, sizes
and SHA-256 hashes of all 68 supplied files.
Publication and event dates are filtered separately. Records with only a year
qualify when the entire year is within the selected window. Citation and Altmetric
totals retain their input snapshot values. Changing the cutoff cannot reconstruct
those totals at an earlier date.

Field-reference comparisons use complete calendar years covered by the supplied
benchmarks (2015–2025). The saved topic assignments and gender-reference tables
also have their own coverage. Check the displayed years and denominators when
using these alongside publication counts from 2026.

Part IV of `04_non_academic.ipynb` analyses saved organisation classifications. It can
rebuild the labelled table from a complete cache without credentials. Missing
classifications are reported as missing data; paid classification requires explicitly
setting `UKB_ALLOW_CLASSIFICATION=1` and `ANTHROPIC_API_KEY`; stage 08 of the
data-creation runner is the intended way to (re)build it.

### Run all analysis notebooks

With your analysis environment active:

```bash
bash run_analysis_notebooks.sh --list   # preview filename order
bash run_analysis_notebooks.sh          # run sequentially, continuing after failures
```

To rebuild the UK Biobank conference graphics from the repository root, run
`bash run_analysis_notebooks.sh --only 06_bespoke_analysis`. Notebook 06 uses the Python
[data preparation](src/utils/data_analysis_06_bespoke_analysis_sources.py) and
[figure functions](src/utils/data_analysis_06_bespoke_analysis_figures.py).
For a batch export from Python, set `UKB_ANALYSIS_NOTEBOOK=06_bespoke_analysis` before
importing the analysis helpers, then call the figure module’s `export_all()`.
Notebook 06 defaults to
1 December 2026 via `analysis_window.notebooks.06_bespoke_analysis.end_date` in
`universal_settings.yml`. It reads the results of notebooks 01–05 for that window.
An explicit `--end-date` overrides the conference default. Each graphic is saved
as a vector PDF, a 300 dpi PNG and an SVG under the selected window in
`figures/data_analysis/06_bespoke_analysis/`. The same directory contains a ZIP of all 18 files.

Alternatively, select its interpreter with `PYTHON=/path/to/env/bin/python bash
run_analysis_notebooks.sh`. The runner requires `nbclient`, `nbformat` and `ipykernel`
in addition to the analysis dependencies. It uses that interpreter for every kernel.

Each notebook stops at its first error. Terminal output is one result line per
notebook, with a brief error when needed, followed by totals. Error messages appear in
`output/<start-date>_through_<end-date>/notebook_runs/<run>/summary.csv`, alongside compact logs identifying the
failing cell and executed notebook copies. Tracebacks are omitted, and notebook
outputs are kept in the copies rather than repeated in logs. Original notebooks are
preserved; their code still writes the usual analysis outputs. The script exits nonzero if any notebook fails.
Use `--from 03_academic_impact.ipynb` to start later in the list,
`--only 04_non_academic` to run the complete non-academic-impact analysis, or
`--timeout 3600` to limit each cell to one hour
(the default is unlimited).

The consolidated `00_dataset.ipynb` runs the corpus-agreement workflow, the original
optional six-prompt validation, and the locked development/held-out classifier
validation as two namespace-isolated parts. Exact pre-consolidation copies of both
source notebooks are preserved in `_archived/` and excluded from the batch. Run the
complete analysis with `bash run_analysis_notebooks.sh --only 00_dataset`.

The consolidated `02_content.ipynb` builds the topic/category aggregates once and
displays each distinct figure and summary table once. The publication-panel ledger,
source tables and manifests reuse those same aggregates. Exact pre-consolidation
copies of both source notebooks are preserved in `_archived/` and excluded from the
batch. Run the complete content analysis with
`bash run_analysis_notebooks.sh --only 02_content`.

The consolidated `03_academic_impact.ipynb` runs the field, author, Showcase+ citation,
and publication-panel workflows in four isolated parts. The four previous active `03_`
notebooks are preserved in `_archived/` and excluded from the batch. Run the complete
academic-impact analysis with `bash run_analysis_notebooks.sh --only 03_academic_impact`.

The consolidated `04_non_academic.ipynb` runs the clinical-trial, patent,
policy/Altmetric, collaboration, and publication-panel workflows in five isolated parts.
The five previous active `04_` notebooks are preserved in `_archived/` and excluded from
the batch. Run the complete non-academic-impact analysis with
`bash run_analysis_notebooks.sh --only 04_non_academic`.

The candidate-label input is detected automatically at
`data/analysis/dataset/matched_ukb_full_final_2013_2025_three_model_labels.csv`.
Set `UKB_COMBINED_LABELS_CSV` to override it with another full candidate-level
three-model labels CSV. If the default is absent, the loader searches `data/`
for this filename or a uniquely named `three_model_combined_labels.csv` (including
its original long filename). Showcase+ is not a substitute for this input. Matching
semantic coordinates/metrics are reused. The semantic diagnostic is enabled by
default again, as in the original notebook; set `UKB_RUN_SEMANTIC_ANALYSIS=0` to
skip new encoding. `SEMANTIC_LOCAL_ONLY=True` uses locally cached MiniLM weights;
Qwen, Llama and Mistral deployment labels are never recomputed by this section.

Validation reuses all six `predictions_*.csv` tables under `output/validation/`
(overridable with `UKB_VALIDATION_OUTPUT_DIR`) after checking dates, IDs and labels.
Generating predictions requires `RUN_VALIDATION_INFERENCE = True` (or
`UKB_RUN_VALIDATION_INFERENCE=1`), `UKB_VALIDATION_POSITIVE_CSV`,
`UKB_VALIDATION_NEGATIVE_CSV`, and explicit `UKB_VALIDATION_N_POS` /
`UKB_VALIDATION_N_NEG` evaluation sample sizes. The named labelled files under
`data/validation/` are the default sources. Inputs are checked before model imports
or downloads; there is no interactive login or automatic package installation.
The historical pre-2014 negative filename does not bypass the shared 2013–2025
window. Encoder baselines retain their original in-sample threshold calibration.

The separate locked held-out workflow reads its labelled source datasets from
`data/validation/` and its frozen split, prediction, metric, prompt and revision tables
from `output/validation/ukb_prompt_validation_heldout_v3/tables/`. Its default mode
verifies source hashes, split identity, labels, locked thresholds, prompt selection and
pairwise-agreement tables before regenerating figures; it does not import model stacks,
contact an API or require a GPU. Set `UKB_RERUN_HELDOUT_MODELS=1` only for an explicit
full rerun with CUDA, `HF_TOKEN`, the analysis requirements and `bitsandbytes` available.
The locked benchmark contains 4,000 Showcase-positive and 4,000 pre-2013 negative
papers selected with seed 42. Five few-shot demonstrations are reserved before sampling
and excluded from both the 80% development and 20% held-out splits. Development-set
mean F1 across the four LLMs selects prompt 2 (`p2_balanced`), which is also the prompt
used for production tagging. Precision, recall, F1, confusion matrices and pairwise
agreement are calculated on the held-out set; regeneration recomputes and checks these
statistics from the six supplied held-out prediction files before plotting.

Missing data/results are reported as skipped sections; malformed inputs fail after
both sections have been attempted. The status table is saved to
`output/tables/data_analysis/00_dataset/00_dataset_status.csv`. Agreement tables
use the `three_model_agreement/` subdirectory; validation tables remain under
`output/validation/`. Figures are collected under
`output/figures/data_analysis/00_dataset/` as 500-DPI PNGs and PDFs.
The publication figure set combines candidate agreement and annual trends (`00_01`),
mention/keyword profiles and TF-IDF contrasts (`00_02`), validation performance
(`00_03`), and agreement across six prompts (`00_04`). Semantic maps are combined
in `00_05`. The original manuscript 2×2 layout is restored as
`00_06_figure_consensus_validation`: annual model positives, consensus/rest counts,
keyword profiles and the semantic map with its recomputed silhouette index.
`00_07` restores the detailed consensus-group bar chart. The TF-IDF panels show
25 terms per group again. Every original summary table and the validation rankings
have explicit notebook display cells. Each figure has a matching `_caption.txt`.
If the semantic panel is unavailable, `00_06` is explicitly marked `_incomplete`;
missing validation inputs are listed alongside separate 2×3 agreement and 2×2
performance sections. Old screenshots are not substituted for missing current data.
The locked held-out workflow additionally writes 16 figure designs in PNG and PDF:
six individual and one combined agreement figure, two performance figures, and six
individual plus one combined confusion-matrix figure. These remain under
`output/validation/ukb_prompt_validation_heldout_v3/figures/`; no SVG or JSON figure
sidecars are produced.

`02_content` uses the local Showcase+ parquet, writes topic results to
`output/bertopic/`, and caches embeddings under `data/analysis/content/cache/`.
Figures go to `output/figures/data_analysis/02_content/` and publication tables to
`output/tables/02_content/`. It does not install dependencies automatically.
The content notebook also exports fastest-growing FoR, RCDC and BERTopic categories
as CSV, Excel and editable Word tables under `output/tables/02_content/`. Defaults
compare distinct paper counts in 2018 and 2025, ranked by compound annual growth
rate with at least 10 baseline papers; recent annual growth and composition-share
changes are shown alongside. Separate share-gain rankings retain categories with
small or zero baselines. Configure the comparison years and cutoff in notebook
section 3. Existing topic assignments are reused only after their provenance hash is
verified; the authoritative detailed assignment table takes precedence over a stale
compact convenience export. The merged workflow retains the composition, category,
coverage/breadth, topic-robustness and category-rank-flow figure designs.
Academic field/citation analyses require the original
`data/analysis/academic_impact/for_counts_api/` cache. Set `UKB_FOR_COUNTS_DIR` if
it is stored elsewhere. This contains both UK Biobank and whole-database counts,
the per-paper snapshot (`api_ukbb_records.json`), field-year reference means
(`api_whole.for.parquet`) and thresholds (`field_thresholds.for.csv`). The
Showcase+ corpus alone cannot recreate the whole-database comparison.
The extra citation notebook uses local Showcase+ directly and writes to
`output/non_topic_figures/`.

When canonical non-academic inputs are absent, patents can use the complete legacy
export `data/patent/df_with_iso_aggressive.csv`; existing derived country/topic
columns are recalculated. Clinical-trial and policy CSVs can be recovered from the
complete fetched records embedded in Showcase+, with strict array-alignment and
duplicate checks. Each recovered CSV has a `.provenance.json` sidecar. Unfetched
linked IDs are excluded, so these are snapshot records, not an additional data pull.
The clinical MeSH section reads `mesh_leaf_ids` and `mesh_tree_numbers.pkl`, which
stage 06 of the data-creation runner (below) writes; the notebook never fetches them.

### Rebuild the data

`src/data_creation/run_data_creation.py` rebuilds every input the notebooks read, from the
all-endpoints corpus onward, in one run. It first **moves** every existing output (and its
caches) to `data/archive/<snapshot>/`, so each stage pulls fresh, then runs:

| stage | writes |
|---|---|
| 01 | the all-endpoints wide corpus (`dimensions_endpoint_pipeline.py`, unmodified) and the trials/policy CSVs |
| 05 | the Altmetric export, with PID fallback rounds and a corpus `id` column |
| 06 | clinical-trial MeSH terms, into the corpus's `clinical_trials__` block |
| 07 | field citation thresholds (`for_counts_api/`) and refreshed UK Biobank citation counts in the corpus |
| 08 | the collaborator classification — paid; only with `--allow-classification`; always last |

```bash
python src/data_creation/run_data_creation.py --list
python src/data_creation/run_data_creation.py --dry-run                 # archive plan, keys; changes nothing
UKB_DATA_ROOT=/scratch/copy/of/data python src/data_creation/run_data_creation.py --offline
python src/data_creation/run_data_creation.py --allow-classification   # the live run
python src/data_creation/run_data_creation.py --publications <00-04 output>.parquet
python src/data_creation/run_data_creation.py --resume <run id>        # after a failure
python src/data_creation/run_data_creation.py --restore <snapshot>     # undo a run
```

Keys come from the environment only, under the repository-secret names `DIMENSION_KEY`,
`ALTMETRIC_API_KEY`, `ALTMETRIC_API_SECRET` and `ANTHROPIC_API_KEY`; only the selected stages'
keys are required. `--offline` blocks those keyed services in every stage and replays the
archived caches, so the whole chain can be tested without spending a call. Without
`--publications`, step 01's input is the archived corpus's own publication columns (the same
ids): endpoints are re-pulled, publication fields are not, apart from the citation counts
stage 07 refreshes. The showcase scraper, deduplication, string matching and GPU tagging
(00, 02–04) are upstream and not run. Each run writes per-stage logs, `summary.csv` and
`changes.csv` (headline counts, new against the archive) to `output/data_creation_runs/<run>/`.

## Documentation

`doc/` is local-only (not in git), so its dated correction blocks are the only history those
documents have. **Start here:**

- [`doc/STATE.md`](doc/STATE.md) — where the project is right now: active decisions, the
  ledger of established figures, and the open questions. One page; read it first.
- [`doc/conventions.md`](doc/conventions.md) — this project's deltas from the analyst's
  universal standard: the storage layout, the slugs, the deliberate departures.
- [`doc/data/`](doc/data/) — one file per source: provenance, dictionary, sensitivity tier,
  and traps.
- `doc/decisions_*.md` — the append-only decision log. Do not read it front to back;
  `STATE.md` exists so you do not have to.

**The ledger in `STATE.md` is authority.** A result that contradicts it is reporting a bug
until proven otherwise.

## Layout

```
src/data_creation/    acquisition, dedup, matching, LLM tagging; run_data_creation.py rebuilds the analysis inputs
src/data_analysis/    the numbered analysis notebooks
src/utils/            shared_paths (registry), shared_style, shared_<domain>, per-analysis modules
config/               credentials — *.ini gitignored, *.ini.example committed
universal_settings.yml   the plotting style for the whole project
```
