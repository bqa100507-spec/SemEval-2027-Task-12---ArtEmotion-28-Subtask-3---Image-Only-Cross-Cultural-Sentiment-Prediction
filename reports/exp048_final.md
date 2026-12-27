# EXP-048 final closure: language-instructed V2, C6 seed ensemble, reduced-rank interaction

**Closed: NO_CHANGE (2026-12-27).** None of the seven rows passes the pre-registered rule against EXP-046 ABC. The final ST3 system stays EXP-046 ABC, and `exp046_january.b64` (`c21ccbb5…`) is the package for 10 January. No EXP-048 January package was built.

- The best row is H2, the C6 seed ensemble: filtered Contrast **+0.000068 [−0.000412, +0.000548]**, 4/5 folds. The rule needs a lower bound above zero.
- The other six rows lose Contrast, between −0.000220 and −0.000589.
- The experiment looked for changes worth +0.01 on P2. The upper bound of every interval is below +0.0007.

[Runbook](../docs/exp048_kaggle.md) · [Config](../configs/exp048.json) · [Base: EXP-046](exp046_final.md) · [Receipts](exp048/)

## Result on P2

13,600 pairs, 1,335 paintings, five grouped folds. Filtered means without English, Arabic and Chinese. Differences are against ABC recomputed in this run; intervals come from 20,000 painting bootstraps.

| Row | Filtered Contrast / LL | Δ filtered [95% CI] | Folds | Δ full | Δ LL filtered / full | Trimmed Δ (5%) | Checks |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| ABC | 0.486271 / 0.695933 | | | | | | |
| H1 | 0.485966 / 0.696206 | −0.000305 [−0.000645, +0.000031] | 1/5 | −0.000261 | +0.00027 / +0.00023 | −0.000166 | fail |
| **H2** | **0.486339 / 0.695847** | **+0.000068 [−0.000412, +0.000548]** | **4/5** | +0.000104 | −0.00009 / −0.00001 | −0.000137 | fail |
| H3 | 0.485920 / 0.696260 | −0.000352 [−0.000790, +0.000080] | 1/5 | −0.000308 | +0.00033 / +0.00029 | −0.000125 | fail |
| H1+H2 | 0.486051 / 0.696119 | −0.000220 [−0.000808, +0.000376] | 1/5 | −0.000145 | +0.00019 / +0.00022 | −0.000517 | fail |
| H1+H3 | 0.485683 / 0.696433 | −0.000589 [−0.001183, +0.000003] | 0/5 | −0.000516 | +0.00050 / +0.00044 | −0.000262 | fail |
| H2+H3 | 0.486002 / 0.696173 | −0.000269 [−0.000919, +0.000383] | 2/5 | −0.000196 | +0.00024 / +0.00027 | −0.000496 | fail |
| H1+H2+H3 | 0.485776 / 0.696345 | −0.000495 [−0.001264, +0.000273] | 1/5 | −0.000396 | +0.00041 / +0.00042 | −0.000646 | fail |
| *H1 shuffled languages (control)* | 0.485838 / 0.696220 | −0.000434 [−0.000768, −0.000103] | 0/5 | −0.000392 | +0.00029 / +0.00025 | −0.000329 | report only |
| *H2 at C6 weight 0.30* | 0.485977 / 0.694859 | −0.000294 [−0.001392, +0.000802] | 2/5 | −0.000473 | −0.00107 / −0.00098 | −0.000091 | report only |

H2 fails only the bootstrap bound. Every other row also fails filtered gain, fold wins and full Contrast.

**Nested cross-fit.** On each set of four folds no row passes, so ABC is kept five times. The mean held-out gain is 0 by construction.

## Why each arm did not help

Filtered Contrast / Log Loss of single parts on P2:

| Part | Contrast | LL |
| --- | ---: | ---: |
| V2 linear head | 0.478206 | 0.707834 |
| V2 8-emotion head | 0.478992 | 0.707092 |
| V2 kernel head | 0.459412 | 0.719082 |
| H1 head (language instruction) | 0.478635 | 0.707725 |
| H1 head with shuffled languages | 0.477664 | 0.707861 |
| H3 head (rank 16) | 0.476242 | 0.708753 |
| C6 seed 203037 (original) | 0.457360 | 0.712726 |
| C6 seed 204811 | 0.455055 | 0.713782 |
| C6 seed 204812 | 0.454491 | 0.718204 |
| C6 mean of three seeds | 0.459549 | 0.707430 |

- **H1.** The instruction changes the embeddings: the mean norm of u is 0.16 to 0.29 per language. The head gains 0.0004 over the V2 linear head and 0.0010 over the shuffled control. That is a small language signal at most, and it disappears in the mean with the other heads. EXP-038 E4 found the same with the 2B encoder (−0.000027).
- **H2.** Averaging lifts C6 alone by 0.0022 over the original seed, and its Log Loss by 0.0053. At weight 0.20 almost nothing reaches the final system. The three seeds span 0.0029 in Contrast; the original seed is the best on P2.
- **H3.** The inner cross-validation chose rank 16, the largest allowed, in all five folds and on the train split. Contrast rose with every step in rank, and the rank-16 head is still below the unrestricted one. The language interaction does not look low-rank at these sizes.

**Languages** (21 with at least 150 pairs, deviation correlation against ABC): H1 improves 8, H2 13, H3 8. The largest falls are Thai for H3 (−0.007, 199 pairs), Indonesian for H2 (−0.003, 246 pairs) and Thai for H1 (−0.003). [Full table](exp048/language_deltas.csv).

## Development (bug check only)

Train-only versions, 849 pairs, 82 scored paintings. Computed after the decision; not used for selection.

| Row | Full Contrast / LL | Evaluation-like Contrast / LL | Δ full [95% CI] |
| --- | ---: | ---: | ---: |
| ABC | 0.493472 / 0.719421 | 0.480112 / 0.740308 | |
| H1 | 0.493749 / 0.719594 | 0.480011 / 0.740554 | +0.000277 [−0.001056, +0.001646] |
| H2 | 0.494866 / 0.719422 | 0.481622 / 0.740362 | +0.001394 [−0.000815, +0.003755] |
| H3 | 0.493829 / 0.719629 | 0.479698 / 0.740601 | +0.000357 [−0.001270, +0.002065] |
| H1+H2 | 0.495162 / 0.719584 | 0.481528 / 0.740595 | +0.001690 [−0.000719, +0.004284] |
| H1+H3 | 0.493930 / 0.719748 | 0.479657 / 0.740762 | +0.000458 [−0.001805, +0.002811] |
| H2+H3 | 0.495210 / 0.719623 | 0.481180 / 0.740645 | +0.001739 [−0.001012, +0.004670] |
| H1+H2+H3 | 0.495327 / 0.719734 | 0.481150 / 0.740798 | +0.001856 [−0.001202, +0.005154] |

No row is far from ABC, so there is no sign of a wiring error. The small gains are inside the noise and do not reopen the decision. C6 alone on Development: 0.445957 (original), 0.466709 and 0.454665 for the new seeds.

## GPU runs

Three private Kaggle runs on T4 ×2, one version each, no resume. All ended `COMPLETE`.

| Arm | Run time | ZIP SHA-256 |
| --- | ---: | --- |
| H1 | 4.0 h | `c0e9476c0a8aaa5f45ac18655e851cdc3a1a6061bc6518d1a129a506b5c17d0b` |
| H2 seed 204811 | 8.4 h | `391352571d0f53e9a4bf137970ad03bb3a1197e99801f041dff0da3729769a81` |
| H2 seed 204812 | 8.3 h | `c5e1aae47b2155b6b06e9980c100635227aa8fe7845345c2446723058442cf7e` |

H1 reproduced the sealed V2 features bit for bit on 64 images. Both C6 smoke tests found no held-out painting in the training list, captions, sampler or statistics.

V2 is embedded with one instruction for every language: `Represent the emotion a viewer would feel looking at this artwork.`

## Checks

- **ABC replay: exact.** 13,600 P2 rows (final and K1′) and 849 Development rows, 0 differing.
- **Leak test: PASS.** Annotations outside each training fold were randomized and all heads refitted, H1, its control and H3 included. Every difference is 0.0 in 5/5 folds and the ranks are the same.
- **Audit: PASS, 0 mismatches, largest metric difference 0.0** (`scripts/audit_exp048.py`). It checks u on 40 paintings against the raw embeddings, rebuilds K1′ for every variant with plain loops, averages the seeds from the Kaggle ZIPs and recomputes rows, metrics, bootstrap, rule, nested cross-fit and Development. It takes the stored head predictions as given; it does not refit the heads.

Tests on 2026-12-27: 740 passed, 6 skipped, 0 failed (Windows, CPU).

Validated train-only Development ZIPs for the seven rows are in `runs/exp048/closure/submissions/`, SHA-256 in [audit.json](exp048/audit.json). None was uploaded.

## Differences from the task text

These were fixed in the config (`06f06b1`) before any score:

- There are 1,656 distinct images, not 1,741: the 85 Development inputs are the 85 val paintings.
- The ABC correction bank uses pairs with n ≥ 5. The n ≥ 1 bank is EXP-047 Q3, which was not adopted.
- The requested neutral-template control is the V2 linear head by construction, since its u is zero. The shuffled-language control was added for that reason.

## Next

EXP-048 is closed and has no successor. The remaining ST3 step is the 10 January run with the EXP-046 package ([note](../docs/exp046_january.md)). The 6–7 January rehearsal was for an EXP-048 package and is not needed.
