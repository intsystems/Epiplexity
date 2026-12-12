# Target similarity in catch22 feature space

Read the [three-page supplement](supplement.pdf) or inspect [the figure comparing matched and off-family rankings](figures/matched.png). This exploratory analysis uses the parent article's [per-task ratios](../data/task_ratios.csv) and [training runs](../data/run_statistics.csv). It keeps all eleven generators at initialization zero. No new models are fitted. All five comparisons use the same real and synthetic fragments.

At 40M training windows, directed 5-NN coverage and Gaussian MMD have mean within-configuration Spearman correlations of 0.473 and 0.411 with relative CRPS. Matching the target improves the mean correlation over the off-family control for all five measures. The mean correlations for both forms of Wasserstein distance are close to zero on the original scale. Global generator rankings can differ from within-target results.

## Reproduce the tables and figures

Use Python 3.12 in a separate environment with the packages in requirements.txt. The parent article has its own environment. The commands below use the included per-length results. They do not require GIFT-Eval downloads, pretrained models or a GPU.

```sh
python -m pip install -r requirements.txt
python analyse.py
python verify.py
python figures.py
bash compile.sh
```

The final step requires pdfLaTeX with Latin Modern. The source is [supplement.tex](supplement.tex). The main manuscript build stays independent. To recompute the per-length measurements from a catch22 feature file, run these commands before the analysis.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python distances.py build/catch22.csv.gz --workers 4
python diagnostic.py build/catch22.csv.gz --workers 4
```

The compressed feature file is a local build artifact. It can be rebuilt from the same local Salesforce/GiftEval snapshot used by the project. This optional step additionally requires the episynth project dependencies. Run `python extract.py /path/to/gift_eval` to generate held-out arrays from the registry, or pass `--synth /path/to/arrays` for the archived float32 files named after each generator. The reported results used the archived arrays. Array generation can depend on the numerical environment. The reference file hash is in data/reference.json.

Real histories are sampled before the first test horizon with NumPy seed 420. We take up to 300 histories per configuration before removing constants. We use linear interpolation with constant edge extension when at most 20% of the selected suffix is missing. Synthetic generation starts at seed 2,000,000,000 and uses 4,096 trajectories per source. For each length the two blocks use the first and second 1,024 nonconstant suffixes. The lengths are 13, 16, 32, 64, 128, 256 and 512. A trajectory can recur across lengths. Standardization of each history uses the population standard deviation. Short histories use pycatch22's built-in replacements for unavailable estimates. The length-restricted analyses provide sensitivity checks.

## Tables

- [by_length.csv](data/by_length.csv) contains 1,650 rows for 75 configuration-length pairs, eleven generators and two synthetic blocks. The column n counts real histories. Computation uses no forecast scores.
- [distances.csv](data/distances.csv) averages per-length values with the real history counts as weights. Block 0 is primary and block 1 uses separate synthetic fragments of the same length.
- [by_task.csv](data/by_task.csv) compares the ranks of errors and distances across generators. For each target t, other is the mean correlation with the distance rankings of configurations outside the target family, holding the error ranking fixed. Frequencies of one dataset share a family. M4, ETT, Bitbrains and Bizitobs variants are grouped, yielding 19 families.
- [summary.csv](data/summary.csv) reports unweighted means, medians, positive counts, off-family gains and the global correlation of mean distance with geometric-mean relative error. Series 1 and 2 denote the 2M and 40M budgets. Subsets all, long, length512 and n30 retain respectively all 55 configurations, lengths at least 128 (49), length 512 only (39), or configurations with at least 30 real histories (35).
- [family_bootstrap.csv](data/family_bootstrap.csv) uses 10,000 paired resamples of the 19 families with seed 420. Each sampled family contributes its configurations. Reference scaling, off-family controls and the trained generators remain fixed. [leave_one_out.csv](data/leave_one_out.csv) removes each generator in turn and recomputes the ranks.
- [reference.json](data/reference.json) records the reference statistics. Gaussian MMD uses the median of all pairwise real distances. mmd_half and mmd_double vary this bandwidth. Sliced Wasserstein uses 256 isotropic unit directions with seed 420, repeated with seed 421. The same directions apply to all samples.
- [coordinate_bound.csv](data/coordinate_bound.csv) gives the lower bound on W1 using the embedding_dist coordinate. Files prefixed with percentile_ repeat the analysis after mapping each coordinate through the real empirical mid-distribution function and standardizing again. This diagnostic was added after observing feature extremes.

The [numerical checks](verify.py) compare transport with assignment and one-dimensional reference calculations, verify the empirical kernel and neighbor estimators, and recover the original 5-NN results. The prose and table in the PDF describe the archived inputs and need review if those inputs change.
