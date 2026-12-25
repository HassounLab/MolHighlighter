# Plan: correlations within fragmentation and size strata

Execute this plan inside `experiments/matched_peaks_cosine_sampling/fragmentation_size_strata/`. Do not change the modified-cosine definition, the matched-peak definition, the fingerprint, the RSS definition, or the stratified correlation. Do not rewrite `pairs.tsv`, the joint figures, or anything under `data/spectra_first_sampling`, `experiments/spectra_first_sampling`, `data/tanimoto_cosine_sampling`, `experiments/tanimoto_cosine_sampling`, or `data/matched_peaks_cosine_sampling`.

Read the caches stored for the 500,000-pair matched-peak × cosine sample. Do not reread the 387 MB spectra table and do not rerun MCS. Do not start this plan until those caches exist.

## Why this run exists

The matched-peak × cosine sample balances spectrum pairs on `n_matched` and modified cosine. Its joint correlations still mix every molecular size, and they mix peak-list length inside each matched-peak bin. This run asks whether those correlations change when spectrum pairs are grouped by the sampling matched-peak bins, when they are grouped by the shorter peak list, and when molecule pairs are grouped by the smaller molecule.

The earlier stratum run on the Tanimoto–cosine sample used the same correlation definition. Keep that definition so the two samples can be compared. The matched-peak edges here follow the sampling bins of this experiment, so the `0` bin is absent and `21+` is one bin.

## Rows

Join on `pair_id`:

- `experiments/matched_peaks_cosine_sampling/cache/pair_distribution_columns.tsv` for `n_matched`, `n_peaks_smaller`, and `n_heavy_smaller`
- `experiments/matched_peaks_cosine_sampling/cache/pair_metrics.tsv` for `modified_cosine`, `tanimoto`, `rss`, `error`, `inchikey14_1`, and `inchikey14_2`

`n_matched` is the greedy one-to-one match count, not the cosine. It must equal the `n_matched` stored on `data/matched_peaks_cosine_sampling/pairs.tsv`. `n_peaks_smaller` is the smaller stored peak count. `n_heavy_smaller` is the smaller heavy-atom count (`GetNumHeavyAtoms`) of the two spectrum SMILES.

Use one row set for every correlation. Keep a pair only when `error` is empty and Tanimoto, modified cosine, and RSS are all finite. That is the same keep rule as `cache/pair_metrics.pkl`. A pair that fails this rule is left out of every stratum.

Directed molecule pairs are `(inchikey14_1, inchikey14_2)` as stored. Do not sort the two keys. Build `inchi_pairs` with dtype `U14`.

On the finite rows, `n_heavy_smaller` does not vary inside a directed molecule pair. Check that. If any directed pair has more than one value, stop and report it. Do not invent a tie break.

`n_matched` and `n_peaks_smaller` do vary inside directed molecule pairs. A molecule pair may contribute spectrum pairs to more than one bin of those two families.

## Strata

Bins are left-closed and right-open. The last bin of each family has no upper bound. Do not merge a short bin into a neighbor, and do not replace these edges with quantiles.

### Matched peaks, on spectrum pairs

These are the sampling bins. A kept pair with `n_matched = 0` is a sampling error: stop and report it.

| Label | `n_matched` |
| --- | --- |
| `1-2` | 1–2 |
| `3-5` | 3–5 |
| `6-10` | 6–10 |
| `11-20` | 11–20 |
| `21+` | 21 and above |

### Smaller peak count, on spectrum pairs

| Label | `n_peaks_smaller` |
| --- | --- |
| `1-5` | 1–5 |
| `6-10` | 6–10 |
| `11-20` | 11–20 |
| `21-40` | 21–40 |
| `41-80` | 41–80 |
| `>=81` | 81 and above |

### Smaller heavy-atom count, on molecule pairs

| Label | `n_heavy_smaller` |
| --- | --- |
| `1-10` | 1–10 |
| `11-20` | 11–20 |
| `21-30` | 21–30 |
| `31-40` | 31–40 |
| `41-50` | 41–50 |
| `>=51` | 51 and above |

Because every spectrum pair of a directed molecule pair shares one `n_heavy_smaller`, this family assigns the whole molecule pair to one bin. The spectrum pairs in that bin are exactly the spectrum pairs of those molecule pairs.

## Correlation inside a stratum

Use the stratified Pearson r and Spearman rho from `experiments/spectra_first_sampling/make_figures.py` (`stratified_pearson_and_line`), the same call the joint figures use.

- 20,000 resamples, seed 0, inside every stratum. Restart the seed at 0 for each stratum.
- Each resample draws one spectrum pair from every directed molecule pair that has at least one kept spectrum pair in that stratum.
- Report the mean Pearson r and the mean Spearman rho. Do not draw them on the axes.
- Compute all three comparisons on the same resampled indexes.

Comparisons, in this order:

| Name | Pair |
| --- | --- |
| `cosine_tanimoto` | modified cosine and Tanimoto |
| `rss_tanimoto` | RSS and Tanimoto |
| `cosine_rss` | modified cosine and RSS |

Pearson r and Spearman rho are symmetric, so axis order does not change the reported coefficient.

If a stratum has fewer than 3 directed molecule pairs, or a resampled variable has zero variance, leave the coefficients blank and record the reason. Do not drop the stratum from the table.

The full-sample bootstrap of the Tanimoto–cosine sample took about 100 minutes. These strata are smaller. Write the table after each stratum so a stopped run still has the finished rows.

## What to write

Script: `experiments/matched_peaks_cosine_sampling/fragmentation_size_strata/compute_stratum_correlations.py`.

Table: `strata_correlations.tsv` in that same directory. One row per stratum and comparison:

`family`, `stratum`, `lo`, `hi`, `n_spectrum_pairs`, `n_molecule_pairs`, `comparison`, `pearson_r`, `spearman_rho`, `n_boot`, `seed`, `skip_reason`.

`hi` is empty for the open top bin. `n_boot` is 20000 and `seed` is 0 on every computed row.

`strata_summary.json` with the input counts, the keep rule, the three bin tables, the path to the correlation table, and the correlation definition above.

Figure: `figures/stratum_correlations.pdf`. One panel per family. The x-axis is the stratum in the order above. Each panel has three lines, one per comparison. Arial is `/h/yzhouc01/.local/share/fonts/Arial.ttf`. Axis labels 7 pt, ticks 6 pt, 300 dpi, PDF font type 42. Put the comparison names in a legend. Do not print the coefficients on the axes. Skip a blank coefficient rather than plotting zero.

## Done when

- `strata_correlations.tsv` has every stratum in every family, and all three comparisons on each stratum.
- Computed coefficients come from 20,000 stratified resamples with seed 0.
- Heavy-atom strata contain whole directed molecule pairs, and the constant-size check passed.
- Matched-peak and smaller-peak-count strata were assigned per spectrum pair.
- Every kept pair has `n_matched >= 1`, and the matched-peak strata are the five sampling bins.
- The PDF exists and is non-empty.
- No file outside `experiments/matched_peaks_cosine_sampling/fragmentation_size_strata/` was modified.
