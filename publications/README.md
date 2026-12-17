# Publications and research material

## Current manuscript

**[Epiplexity and the Predictive Value of Synthetic Time Series](cpal2027/main.pdf)**

CPAL 2027 manuscript. It studies when the cost of describing a learned model
predicts the forecasting benefit of synthetic pretraining.

[Source and reproduction](cpal2027/README.md) ·
[Fixed revision: cpal2027-v9](https://github.com/intsystems/Epiplexity/tree/cpal2027-v9/publications/cpal2027)

## Supporting studies

| Read | Contents | Reproduce |
| --- | --- | --- |
| [Epiplexity and Transfer in Synthetic Time-Series Pretraining](article/main.pdf) | Earlier article with the original eleven-generator comparison and coding analysis | [Article sources and shared tables](article/README.md) |
| [Target similarity in catch22 feature space](article/feature_space/supplement.pdf) | Target-specific feature distances and forecast transfer | [Feature analysis and inputs](article/feature_space/README.md) |
| [Temporal identifiability and prequential area](article/temporal_identifiability/supplement.pdf) | Gaussian lag examples, source selection and bounds for imperfectly aligned mechanisms | [Theory, simulations and checks](article/temporal_identifiability/README.md) |
| [episynth technical report](technical_report/main.pdf) | Library architecture, measurement interfaces and runnable examples | [Build and examples](technical_report/README.md) |

These are separate documents. The two supplements belong to the earlier
article, not the CPAL appendices. The CPAL analysis, technical report and
prequential slides read shared inputs from [`article/data/`](article/data/);
raw runs and provenance are in the [experiment archive](../experiments/episynth/README.md).

## Document history

The PDF links above follow `main`. Use these permanent links when referring
to a particular revision or reproducing its numbers.

| Document | Fixed revision |
| --- | --- |
| CPAL 2027 manuscript | [cpal2027-v9](https://github.com/intsystems/Epiplexity/tree/cpal2027-v9/publications/cpal2027) |
| Earlier article with both supplements | [Integrated revision](https://github.com/intsystems/Epiplexity/tree/009ccdbb566b8885c865c524abf56d1be0247412/publications/article) · [25 Nov 2026 snapshot](https://github.com/intsystems/Epiplexity/tree/cee432ebc194cb79f6761c672aa8b236dfed1c9f/publications/article) |
| Technical report | [9 Dec 2026 snapshot](https://github.com/intsystems/Epiplexity/tree/e28e45755211213efb4a3243eff573e746f2b454/publications/technical_report) |
| Archived training runs | [results-2026-10-19](https://github.com/intsystems/Epiplexity/tree/results-2026-10-19/experiments/episynth) |

For a revision of the same paper, keep its sources and PDF in its existing
directory. Use an immutable commit or a separate `<document>-v<N>` tag to
record a snapshot; keep scratch builds in `build/`. Retain the published
PDFs, archived input data and assets used by standalone documents.

## Other material

- **Exposition:** [blog](blogpost/README.md), [epiplexity talk](slides/talk/epiplexity_talk.pdf),
  and [prequential-coding slides and demo](slides/poc_prequential/README.md).
- **Working research:** [journal PDF](journal/journal.pdf) ([source](journal/journal.tex)),
  [literature review](notes/epiplexity.pdf), [literature notes](research_notes/Epiplexity%20literature%20review/),
  and [information-bottleneck proposal](research_notes/information_bottleneck_epiplexity/README.md).
- **Historical project setup:** [early outline](paper/README.md), [initial roadmap](plan/README.md),
  and [October requirements audit](requirements_check.md).
