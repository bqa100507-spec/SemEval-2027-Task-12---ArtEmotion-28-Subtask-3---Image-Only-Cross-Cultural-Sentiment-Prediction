# ST2 task: what the official files say

Source: organizer repository at `f9a13c86e760fb3cd4de64e2a46a287de6c35c76` (17 December 2026). Read from its README, `phase_inputs/dev/st2_test.csv`, `baselines/st2`, `benchmark/` and the scorer. Numbers about the input file were counted from the file.

## Input

`st2_test.csv` has one row per (painting, source language, target language):

```
painting,source_language,target_language,source_p_positive
ad-reinhardt_yellow-painting-1949,Hindi,Igbo,0.666667
```

- **There is no annotator count.** The file gives only the share, to six decimals. ST2-001 infers the count as the smallest n ≥ 5 for which some k/n equals the share. On Development, 374 of the 404 revealed cells have five annotators.
- Every (painting, language) cell in the file has at least five binary annotators.
- The languages of a painting are split into revealed ones (sources) and hidden ones (targets). A target is never a source on the same painting. All revealed × hidden combinations are listed.
- Any revealed language of the painting may be used for any of its targets, not only the source on the row. The image may be used too.

Development: 2,320 triples, 83 paintings, 3 to 16 eligible languages per painting (mean 10.2).

**Reveal pattern.** Every painting reveals exactly floor(L/2) of its L languages: 1 to 8, never more than it hides. The README says the split is random. On Development it is not uniform over languages (Monte Carlo chi-square, p = 0.0002): IsiZulu is revealed 29 times where 20.4 are expected, Igbo 23 where 33.7 are. The cause is unknown. The primary simulation uses fitted language propensities, and a uniform split is reported as a sensitivity check.

**Evaluation phase differences (README).** English, Arabic and Chinese can be revealed but are never targets. ST2 uses half of the 242 held-back paintings, all of them listed in the ST3 test file. 20 target languages are expected, 18 of them ranked.

> The 242 comes from the README. Our earlier January notes assumed 342 paintings. The notebooks do not depend on this number.

## Output

`predictions.csv` in a ZIP, with `painting,source_language,target_language,p_positive`, one row per input triple. `p_positive` is in [0, 1].

## Metric

For a target with n annotators, k positive, and a prediction q clipped to [0.01, 0.99]:

`log loss = -(k log2 q + (n - k) log2(1 - q)) / n` (bits per annotator, lower is better)

It is averaged in three steps: within each (source, target) language pair, then over the sources of each target, then over the targets. A target is ranked if it has at least 5 source partners and at least 3 paintings. The average is therefore **not** weighted by annotators across cells; ST2-001 reports an annotator-weighted version next to it.

JSD (same averaging) and the Pearson correlation of the cross-lingual shift are reported and not ranked.

## Timing

Test release 17 January 2027; submissions close 31 January 2027, 23:59 UTC, on Codabench competition 18467. Only the final submission counts. Train + val may be used for the Evaluation phase. No annotation of an evaluation painting may be used, from any source.

## Reproduced baselines (Development)

`src/st2/official/scoring.py` is the organizer file (MIT, SHA-256 `34b07b9a…`), unmodified. All four values equal the published ones to six decimals.

| System | Log loss | JSD | Pearson | How |
| --- | ---: | ---: | ---: | --- |
| Official blend (w = 0.55) | 0.795384 | 0.079094 | 0.555565 | `blend.py` rerun |
| Per-pair calibration | 0.789689 | 0.076045 | 0.578469 | published predictions rescored |
| Multi-source | 0.729737 | 0.059254 | 0.707233 | published predictions rescored; our port is S0m |
| Multi-source + CLIP image | 0.714555 | 0.053233 | 0.730689 | published predictions rescored |
