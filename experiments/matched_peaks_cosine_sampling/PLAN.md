# Plan: sample spectrum pairs across matched peaks and modified cosine

Execute this plan. Do not change the cosine definition, the matched-peak definition, the fingerprint, the RSS definition, or the decision to keep every fold in one pool. Do not overwrite the cosine-only sample, the Tanimoto–cosine sample, or the stratum tables already stored under `data/spectra_first_sampling`, `experiments/spectra_first_sampling`, `data/tanimoto_cosine_sampling`, and `experiments/tanimoto_cosine_sampling`.

The machine has 48 CPUs and about 150 GB of free RAM. Modified-cosine scoring in the Tanimoto–cosine run reached about 50,000 scores per second with 32 forked workers. MCS on that 500,000-pair sample finished in about 96 minutes.

## Why this experiment exists

The Tanimoto–cosine sample (`data/tanimoto_cosine_sampling`) drew 5,000 spectrum pairs in each of 100 joint cells (500,000 pairs, 303,020 molecule pairs). That grid balanced RDKit Tanimoto against modified cosine. Matched-peak count on that sample still varied widely inside every cosine bin, and the later stratum run (`experiments/tanimoto_cosine_sampling/fragmentation_size_strata`) showed that cosine–Tanimoto and cosine–RSS correlations change with `n_matched`.

This follow-up balances the same library on both the greedy matched-peak count and modified cosine at once, with 500,000 pairs, so RSS and Tanimoto can be compared across a matched-peak × cosine grid rather than across a Tanimoto grid.

## Library

Source table: `/data/molhighlighter_yan/data/ms2deepscore/data.tsv` (342,140 spectra).

Columns used: `identifier`, `mzs`, `intensities`, `smiles`, `inchikey`, `precursor_mz`, `fold`.

- 33,995 distinct 14-character InChIKey connectivity blocks. 49,147 distinct SMILES. Stereoisomers share an InChIKey-14 and can differ in SMILES.
- Spectra per molecule: median 3, maximum 580. Peak counts: median 15. 59.63% of spectra have fewer than 21 peaks, so a `21+` match is possible only when both spectra are in the remaining 40.37%.
- Folds, for the record only: train 308,984, validation 16,725, test 16,431. Write `fold_1` and `fold_2` on each pair. Do not split the sample.

A molecule pair is an unordered pair of InChIKey-14 values. Reject a pair when the two spectra have the same InChIKey-14. Self-pairs make Tanimoto and RSS trivial and were excluded from the earlier samples.

## Score definitions

Use these exact definitions. They are the ones already checked against the manuscript caches and the Tanimoto–cosine sample.

### Modified cosine

Copy the greedy numba implementation in `data/spectra_first_sampling/sample_modified_cosine_pairs.py` (`modified_cosine`) and the match-count form already used in `experiments/tanimoto_cosine_sampling/pair_distributions.ipynb`. It matches pre-1.0 matchms `ModifiedCosine`:

- tolerance 0.1 Da
- mz power 0, intensity power 1
- no noise filter
- precursor peaks retained
- one-to-one greedy match on direct peaks and on peaks shifted by the precursor difference

Do not call current matchms 1.0 `ModifiedCosine()`. Its defaults remove precursor peaks and apply a noise cutoff, and scores can differ by several tenths.

Decorate numba functions with `cache=False`. The default numba cache directory is not writable here.

The scorer used for sampling must return both the cosine and `n_matched` from the same greedy pass. `n_matched` is the number of accepted one-to-one matches, not the cosine.

Bin edges are left-closed and right-open, width 0.1. The top bin includes 1:

`0` is `[0.0, 0.1)`, …, `8` is `[0.8, 0.9)`, `9` is `[0.9, 1.0]`.

```text
bin = 9 if score >= 1 else 0 if score < 0 else int(score * 10)
```

Clip non-finite scores out of the sample. Finite scores slightly outside `[0, 1]` are clipped before binning.

### Matched-peak count

`n_matched` is an integer. A pair with `n_matched = 0` is scored and then rejected. It is not a sampling bin. Zero matches force cosine 0, and the earlier Tanimoto–cosine sample already placed every zero-match pair in cosine bin 0.

Bins, left-closed and right-open. The last bin has no upper bound:

| Label | `n_matched` | `lo` | `hi` |
| --- | --- | --- | --- |
| `1-2` | 1–2 | 1 | 3 |
| `3-5` | 3–5 | 3 | 6 |
| `6-10` | 6–10 | 6 | 11 |
| `11-20` | 11–20 | 11 | 21 |
| `21+` | 21 and above | 21 | none |

`n_matched` cannot exceed `min(n_peaks_1, n_peaks_2)`. When proposing a pair for a matched-peak bin, skip any spectrum pair whose smaller peak count is below that bin's `lo`.

### Tanimoto similarity

RDKit binary fingerprint, 4,096 bits:

```python
rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=4096)
```

Tanimoto is `DataStructs.TanimotoSimilarity` on the two spectrum SMILES. This fingerprint reproduced the cached figure-3 Tanimoto values with a maximum absolute error of 0 on a checked subset.

Compute the fingerprint on the SMILES stored on each spectrum, not on a single canonical SMILES substituted after the pair is chosen. A representative SMILES may be used only to propose candidates. Tanimoto is stored on every accepted pair. It is not a sampling axis and it does not decide the cell.

### RSS

RSS is `|MCS| / |reference atoms|`. Spectrum 1 is the reference. Choose the reference direction at random before scoring cosine, with the sampling seed, and keep that direction.

MCS settings, from `experiments/spectra_first_sampling/compute_metrics.py` and `experiments/tanimoto_v_rss_1M_pair/compute_mcs.py`:

- `atomCompare=CompareElements`
- `bondCompare=CompareOrderExact`
- `ringMatchesRingOnly=True`
- `completeRingsOnly=True`
- timeout 10 seconds

RSS uses `len(reference.GetSubstructMatch(MolFromSmarts(smarts))) / reference.GetNumAtoms()`. An empty SMARTS or a SMARTS that does not match the reference drops that pair from the plotted arrays. Keep the row in the full metrics table with the error string. On the Tanimoto–cosine sample this dropped 2,850 of 500,000 pairs, all `empty_smarts`. A timeout that still returns a SMARTS is kept and counted as canceled.

There is no predicted RSS and no model.

## Sample size and grid

Default quota: **10,000 spectrum pairs in each of the 50 joint cells** (5 matched-peak bins × 10 cosine bins), so 500,000 pairs if every cell fills.

Rules:

- A short cell stays short. Do not move unused quota into another cell.
- At most 4 accepted spectrum pairs per unordered molecule pair per cell. One molecule pair must not fill a cell. A full cell therefore needs at least 2,500 distinct molecule pairs.
- The same unordered spectrum pair is kept at most once.
- Seed is 42.
- Stop a cell when it reaches 10,000. Stop the whole run when every cell is full or cosine evaluations reach 40,000,000, whichever comes first. Write the partial grid. Do not silently lower the quota.

Random different-molecule pairs are mostly low cosine and low match count. On 40,000 such pairs drawn with seed 0, cosine-bin counts were `[33995, 1969, 977, 592, 440, 343, 313, 325, 414, 632]`, 17,455 pairs had `n_matched = 0`, and the matched-peak × cosine counts among pairs with at least one match were:

```text
          cosine bin
matched    0     1    2    3    4    5    6    7    8    9
1-2     9524   890  452  327  248  190  199  213  277  488
3-5     3646   425  228  131   97   81   57   69   99   94
6-10    1827   274  151   72   51   37   33   23   25   31
11-20   1014   226   85   38   29   23   15   17    6    6
21+      529   154   61   24   15   12    9    3    7   13
```

Stage 1 will fill the `1-2` row and most of cosine bin 0. High match count together with mid or high cosine has to be proposed. On the Tanimoto–cosine sample, median `n_matched` rose from 2 in Tanimoto bins 0–2 to 10 in Tanimoto bins 8–9, so fingerprint partners remain a useful proposal source. They do not decide acceptance.

## Sampling algorithm

Script: `data/matched_peaks_cosine_sampling/sample_joint_pairs.py`.

Outputs in that same directory:

- `pairs.tsv`
- `sampling_summary.json`

Load every spectrum once. Parse `mzs` and `intensities` with `np.fromstring`, sort by m/z, and keep contiguous float64 arrays. The Tanimoto–cosine loader took about 27 seconds. Compile the numba cosine-and-match scorer once in the parent, then set the multiprocessing start method to `fork` and create the pool so workers inherit the arrays. Do not use spawn.

Replay 200 pairs from `data/spectra_first_sampling/pairs.tsv` and fail if the maximum absolute cosine difference is above `1e-8`. Also fail if any replayed `n_matched` differs from a fresh count on those peak lists.

Cache one RDKit fingerprint per distinct SMILES (49,147). Also pick one representative SMILES per InChIKey-14: the most frequent SMILES among its spectra, with the lexicographically smallest SMILES as the tie break. Build a packed fingerprint matrix for those 33,995 representatives. Use it only to propose partners.

### Stage 1 — random spectrum pairs

Draw random ordered pairs of distinct spectra with different InChIKey-14. Score modified cosine and `n_matched`. Accept into the joint cell if `n_matched >= 1`, that cell is under quota, and the molecule pair is under the per-cell cap of 4.

Keep drawing until either:

- every cell whose matched-peak bin is `1-2` is full, and further batches of 20,000 add fewer than 50 accepts, or
- 5,000,000 cosine evaluations have been spent in this stage.

This stage is the one that fills low match counts across the cosine range. Do not spend the whole 40,000,000-evaluation budget here.

### Stage 2 — fingerprint partners for underfilled matched-peak bins

For each representative molecule, compute Tanimoto against the other representatives in blocks and keep at most 40 partner indexes in each of the 10 Tanimoto bins used by the earlier sampler. Store partner indexes, not the full 34,000 × 34,000 matrix. A packed 4,096-bit matrix is about 17 MB. Block popcount Tanimoto of a few thousand queries against 34,000 fingerprints is the intended implementation.

Then, while any cell is short and the global evaluation budget remains:

1. Choose a short cell `(matched_bin, cosine_bin)`, preferring the cell with the largest deficit.
2. Propose molecule pairs from the fingerprint partner lists. For matched-peak bins `11-20` and `21+`, walk Tanimoto bins from 9 down to 0. For matched-peak bins `1-2`, `3-5`, and `6-10`, walk Tanimoto bins from 0 up to 9. A molecule pair that already has 4 accepted spectrum pairs in the target cell is skipped.
3. Draw up to 8 spectrum pairs of those two molecules, skipping spectrum pairs already accepted and skipping pairs whose smaller peak count is below the matched-peak bin's `lo`. The reference molecule for a proposed pair can be either member; choose it with the seed.
4. Score modified cosine and `n_matched`. Accept only when `n_matched >= 1`, both the exact matched-peak bin and the cosine bin equal the target cell, and both quotas allow it. If the scored pair lands in a different short cell, keep it in that cell's pending list and drain the pending list before proposing again.

If a matched-peak bin has no remaining spectrum-pair proposals, record the shortage and stop proposing that cell. Do not relax the bin edges.

### What to write on each accepted pair

Same columns as `data/tanimoto_cosine_sampling/pairs.tsv`, plus the matched-peak fields:

`pair_id`, `spectrum_1_id`, `spectrum_2_id`, `spectrum_1_row`, `spectrum_2_row`, `inchikey14_1`, `inchikey14_2`, `smiles_1`, `smiles_2`, `precursor_mz_1`, `precursor_mz_2`, `n_peaks_1`, `n_peaks_2`, `fold_1`, `fold_2`, `modified_cosine`, `cosine_bin`, `cosine_bin_label`, `n_matched`, `matched_bin`, `matched_bin_label`, `tanimoto`, `tanimoto_bin`, `tanimoto_bin_label`.

`spectrum_*_row` is the 0-based row in `data.tsv`. Spectrum 1 is the reference.

`matched_bin` is 0 for `1-2`, 1 for `3-5`, 2 for `6-10`, 3 for `11-20`, and 4 for `21+`. `matched_bin_label` is that label.

`sampling_summary.json` must include the 5×10 count matrix, the list of unfilled cells, evaluations spent in each stage, number of molecule pairs, number of spectrum pairs, the per-cell cap, the quota, the seed, the stopped reason, the matched-peak bin table, and the cosine and fingerprint definitions above.

## Metrics

Script: `experiments/matched_peaks_cosine_sampling/compute_metrics.py`.

Follow `experiments/tanimoto_cosine_sampling/compute_metrics.py`, with these adjustments:

- Read `data/matched_peaks_cosine_sampling/pairs.tsv`.
- Trust the stored Tanimoto for the table, but recompute it for 200 randomly chosen pairs and fail if the maximum absolute difference is above `1e-8`.
- Recompute modified cosine and `n_matched` for every accepted pair while peaks are in memory, and fail if the maximum absolute cosine difference against the stored cosine is above `1e-5`, or if any recomputed `n_matched` differs from the stored count. Do the same peak-count check as the Tanimoto–cosine run.
- Compute RSS as specified above. Cache MCS in `experiments/matched_peaks_cosine_sampling/cache/mcs_by_smiles_pair.sqlite` keyed by the unordered SMILES pair, and resume if the script is rerun. The existing caches under `experiments/spectra_first_sampling/cache/mcs_by_smiles_pair.sqlite` and `experiments/tanimoto_cosine_sampling/cache/mcs_by_smiles_pair.sqlite` may be read to seed that table. Do not write those files. Use 32 workers and a 10-second timeout.
- Write `cache/pair_metrics.tsv` with every input pair, including rows that have an RSS error, and `cache/pair_metrics.pkl` containing only rows with finite Tanimoto, finite modified cosine, and finite RSS. The pickle needs `cosine`, `tanimoto`, `rss`, `n_matched`, and `inchi_pairs` as a `(n, 2)` array of dtype `U14`. Object-dtype InChIKey arrays break `np.unique(..., axis=0)`.
- Write `cache/metrics_summary.json` with input count, kept count, dropped count, canceled MCS count, and error counts.

## Figures and the distribution notebook

Script: `experiments/matched_peaks_cosine_sampling/make_figures.py`.

Copy the plotting rules in `experiments/spectra_first_sampling/make_figures.py` and `figure_notebooks/notebooks/figEstablishRSS.ipynb`. Arial is `/h/yzhouc01/.local/share/fonts/Arial.ttf`. Panels are 3.5 by 2.0 inches, 7 pt axis labels, 6 pt ticks, 300 dpi, PDF font type 42, viridis hexbin with `gridsize=100`, no colorbar on the panels. The line is the mean stratified ordinary-least-squares fit from 20,000 resamples, seed 0. Each resample draws one spectrum pair from every directed molecule pair `(inchikey14_1, inchikey14_2)`. Hex color is the mean of the weights `1 / n`, where `n` is the number of spectrum pairs sharing that directed molecule pair. Print Pearson r and Spearman rho. Do not draw them on the axes.

Save these PDFs in `experiments/matched_peaks_cosine_sampling/figures/`:

| File | What it shows |
| --- | --- |
| `joint_cell_counts.pdf` | 5×10 count heatmap of accepted pairs. Rows are the matched-peak bins in the order above. Columns are cosine bins 0–9. This is the sampling check. |
| `joint_matched_peaks_modified_cosine.pdf` | `n_matched` (x) versus modified cosine (y). |
| `joint_matched_peaks_rss.pdf` | `n_matched` (x) versus RSS (y). |
| `joint_tanimoto_modified_cosine.pdf` | Tanimoto (x) versus modified cosine (y). |
| `joint_tanimoto_rss.pdf` | Tanimoto (x) versus RSS (y). |
| `joint_rss_modified_cosine.pdf` | RSS (x) versus modified cosine (y). |
| `joint_stratification_colorbar.pdf` | Shared log color scale titled `mean stratification weight`. |

On the matched-peak hexbins, clip the x-axis at the 99th percentile of `n_matched` so the body stays readable, and print how many kept pairs lie above the clip. Tanimoto and RSS keep the full `[0, 1]` range.

Choose colorbar ticks from the observed weight range. If the range covers less than one decade, label the endpoints and the geometric midpoint as plain decimals. If it spans more than one decade, use powers of ten that fall inside the range.

Notebook: `experiments/matched_peaks_cosine_sampling/pair_distributions.ipynb`.

Follow `experiments/tanimoto_cosine_sampling/pair_distributions.ipynb`. Show a summary table and a histogram for each of:

- number of matched peaks from the greedy alignment (the match count, not the cosine)
- smaller peak count of the two spectra
- smaller heavy-atom count of the two molecules (`GetNumHeavyAtoms`)
- Tanimoto similarity
- modified cosine

Also show the median of each quantity inside every joint cell, or at least inside every cosine bin and every matched-peak bin. Cache the per-pair columns under `experiments/matched_peaks_cosine_sampling/cache/` so the notebook can be reopened without rereading the 387 MB spectra table. The cache must include `n_matched` from the sampling definition, and that cached count must match `pairs.tsv`. Execute the notebook so the outputs are saved.

Count histograms may clip at the 99th percentile so the body stays readable. Print how many pairs lie above the clip. Tanimoto and modified cosine use the full `[0, 1]` range with 20 bins. Mark the median.

## Stratum correlations

After `cache/pair_metrics.tsv` and `cache/pair_distribution_columns.tsv` exist, execute `experiments/matched_peaks_cosine_sampling/fragmentation_size_strata/PLAN.md`. That run reads only the new caches. It does not resample.

## Check

Script: `experiments/matched_peaks_cosine_sampling/check_outputs.py`.

Fail unless:

- `pairs.tsv` exists, and every kept row has `n_matched` and modified cosine inside the bin labels written on that row
- no kept row has `n_matched = 0`
- `sampling_summary.json` has a 5×10 count matrix. Cells below 10,000 are listed and were not refilled from other cells
- no unordered molecule pair contributes more than 4 spectrum pairs to one cell
- no unordered spectrum pair is kept twice
- recomputed cosine, `n_matched`, and peak counts match the pair table. Recomputed Tanimoto on the 200-pair check matches the stored values
- `pair_metrics.pkl` contains only finite RSS rows, and `inchi_pairs.dtype` is `U14`
- the seven PDFs exist and are non-empty. The distribution notebook has executed outputs
- no files under `data/spectra_first_sampling`, `experiments/spectra_first_sampling`, `data/tanimoto_cosine_sampling`, or `experiments/tanimoto_cosine_sampling` were modified

## Done when

- `pairs.tsv` exists, and every kept row has matched-peak count and modified cosine inside the bin labels written on that row.
- `sampling_summary.json` has a 5×10 count matrix. Cells below 10,000 are listed and were not refilled from other cells.
- Recomputed cosine, matched-peak counts, and peak counts match the pair table. Recomputed Tanimoto on the 200-pair check matches the stored values.
- `pair_metrics.pkl` contains only finite RSS rows, and `inchi_pairs.dtype` is `U14`.
- The seven PDFs exist and are non-empty. The distribution notebook has executed outputs.
- The stratum plan has been executed, or this plan stops after the joint caches if that follow-up is run separately.
- No files under the earlier sampling directories named above were modified.
