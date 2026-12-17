# Epiplexity and Transfer in Synthetic Time-Series Pretraining

[Article PDF (19 pages)](main.pdf) · [LaTeX](main.tex) · [Bibliography](references.bib) ·
[Fixed revisions](../README.md#document-history) · [Research notes](../research_notes/README.md)

This earlier study reports the original eleven-generator comparison and
develops the coding and transfer analysis. The [current CPAL paper](../cpal2027/README.md)
is a separate manuscript. It uses some of the shared experiment tables here,
as do the [technical report](../technical_report/README.md) and
[prequential-coding slides](../research_notes/archive/slides/poc_prequential/README.md).

| Supplement | Read | Reproduce |
| --- | --- | --- |
| Target similarity in catch22 feature space (Section 6.5 and Table 6) | [PDF, 3 pages](feature_space/supplement.pdf) | [Analysis from archived feature distances](feature_space/README.md) |
| Temporal identifiability and prequential area (Section 8) | [PDF, 6 pages](temporal_identifiability/supplement.pdf) | [Theory and numerical checks](temporal_identifiability/README.md) |

## Build and reproduce

From this directory, use pdfLaTeX and BibTeX to check the article and both
supplements against their committed tables and figures:

```console
python build_report.py --check
```

This writes only to the ignored `build/` directories, leaving the tracked
PDFs and verification record unchanged. The check enforces the article's
19-page limit and checks all three documents for unresolved references
and overflowing boxes.

To recompute the article and temporal-identifiability results from the
archived inputs, use Python 3.10 or newer:

```console
python -m pip install -r requirements.txt
python reproduce.py
```

Run `python build_report.py` without `--check` when intentionally updating
the tracked article and temporal supplement PDFs. The article build writes
the PDF and source hashes to `data/build_verification.json`. The catch22
supplement has [its own reproduction commands](feature_space/README.md).

`reproduce.py` runs the following scripts in order:

- `analyze_runs.py` reads committed configurations, batch-mean training curves,
  held-out scores, and GIFT-Eval summaries under `experiments/episynth/` and
  writes the pretraining and transfer table.
- `prepare_tables.py` generates both correlation tables and verifies the Bernoulli
  CRPS/KL ranking reversal from expected scores.
- `make_plots.py` generates the comparison figures, seeded generator samples,
  and GIFT-Eval gallery. The GIFT-Eval figure uses the stored histories below.
- `plot_coding_transfer.py` pairs the archived coding estimates with downstream scores.
- The scripts in `temporal_identifiability/` simulate the lag processes,
  check the two main theorems and render the supplementary tables and plot.

The original training was conducted by Danila Chernousov and archived at commit
`7d2b001d972169efdb19e3c8e256a182ba4c09f8`. Reproduction here recomputes its analysis.
Large checkpoints, per-window vectors, and benchmark datasets have separate
artifact locations documented in [the experiment README](../../experiments/episynth/README.md).

## Coding comparisons

From this directory, run `python plot_coding_transfer.py` to rebuild the three coding comparison figures on CPU from repository data.
The full `reproduce.py` command also runs this step.
To deliberately update the two matching blog assets, run
`python plot_coding_transfer.py --update-blog-images`. The article reproducer
leaves blog files unchanged.

| Figure (PNG and PDF) | Plot data under `data/` |
| --- | --- |
| `figures/v_information_vs_crps` | `v_information_vs_crps.csv`, 23 observations at 2M and 40M windows |
| `figures/requential_vs_crps_2m` | `requential_vs_crps_2m.csv`, 11 observations at 2M windows |
| `figures/prequential_to_requential_crps_2m` | `run_statistics.csv` and `requential_vs_crps_2m.csv`, paired by generator, initialization seed, and window count |

The arrows connect excess prequential loss in million bits to estimated requential KL in million bits per student at the same archived CRPS ratio.
The script checks each run and CRPS ratio against the prequential archive.

## Evidence and figures

| Artifact | Contents |
| --- | --- |
| `data/run_statistics.csv` | Areas, endpoints, transfer scores, and sensitivities for 23 runs |
| `data/correlations.csv` | Full-set and exploratory correlations with bootstrap intervals |
| `data/task_ratios.csv` | Per-configuration forecast scores |
| `data/checkpoint_statistics.csv`, `data/prefix_correlations.csv` | Prefix measurements and final-transfer associations |
| `data/analysis_verification.json` | Input hashes, rounding bounds, baseline checks, and compression comparisons |
| `data/migration_verification.json` | Equality of the five migrated statistical tables with the previous analysis |
| `data/results_table.tex`, `data/correlation_table.tex` | Prequential and forecast results |
| `data/coding_correlation_table.tex` | Full-set prequential, requential, and V-information rank associations with bootstrap intervals |
| `data/counterexample.json`, `data/counterexample.tex` | Direct calculation of the score-ranking reversal |
| `figures/generator_examples.pdf` | Eleven seeded 192-point series in generator-table order, one vector trace per page |
| `figures/generator_gallery.pdf` | Five additional 192-point draws from each of the eleven generators |
| `data/gift_eval_examples.json` | Observations, task IDs, history offsets, and provenance for the 15 GIFT-Eval samples |
| `figures/gift_eval_gallery.pdf` | 192-point history excerpts from 15 evaluated GIFT-Eval configurations |
| `figures/transfer_results.pdf` | Labeled CRPS comparison for all eleven sources and the Waveform repeat |
| `figures/transfer_nll.pdf` | Labeled downstream NLL comparison, with a shared label for the near-overlapping Waveform runs at 40M |
| `figures/training_results.pdf` | Training curves by generator and budget |
| `figures/prefix_results.pdf` | Point correlations across training prefixes |

CRPS and MASE are geometric mean ratios to the seasonal-naive baseline.
Downstream NLL is the arithmetic mean of original-unit nats per target point.
Area uses every saved batch mean and an independent held-out endpoint.
Bootstrap intervals resample generator families. The additional Waveform seed
is shown separately from primary correlations. Exploratory subsets are
identified in the table and text.

The benchmark gallery takes the final 192 positions of the first test-window
history in each selected configuration of the [Salesforce GIFT-Eval Parquet release](https://huggingface.co/datasets/Salesforce/GiftEvalParquet/tree/faad405a631f3082bd3d4e4d47fa8ff976357205).
The stored excerpts preserve missing observations and enable offline plotting.

The requential sweep reports the estimated cumulative KL term for direct
teacher draws. The V-information sweep reports paired NLL gains in bits per
window. Both use archived CRPS from the original pretrained predictors.
Measurements for quantile or diffusion models remain follow-up experiments.
