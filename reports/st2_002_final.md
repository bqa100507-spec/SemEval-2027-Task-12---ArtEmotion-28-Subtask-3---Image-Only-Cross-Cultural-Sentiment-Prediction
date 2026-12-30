# ST2-002 closure: the NE grid and a small learner on top of the kriging

**Closed 30 December 2026: ABD selected by the pre-registered rule.** CPU only. Every parameter fitted here is `NOT_FOR_SUBMISSION`, because the research NE model may have seen labels of evaluation paintings. Only the row and its options carry over to January.

- Moving ST2-001's S4 from the ABC grid to the NE grid (S4N) lowers CV log loss by 0.001128 bits. The interval still touches zero.
- ABD lowers it by another **0.001204 bits [+0.000122, +0.002911], 5/5 folds**. The nested check gives +0.001450.
- On Development, ABD is **0.000757 worse** than S4N [−0.004725, +0.002409]. This is far from the 0.005 stop limit and inside the noise of 85 paintings, but it does not confirm the gain.
- No hosted ST2 score exists.

[Config](../configs/st2_002.json) · [January runbook](../docs/st2_january.md) · [ST2-001](st2_001_final.md) · Pre-registration `87344ee`, before any score

## S4 against S4N

S4 of ST2-001 replays exactly on ABC: CV 0.638404, Development 0.688627, identical ZIP. S4N is the same system with NE as the mean and the covariance refitted on NE residuals. Positive means S4N is better.

| Scenario | S4 | S4N | Gain [95% CI] |
| --- | ---: | ---: | ---: |
| `test_like` | 0.639591 | 0.638463 | +0.001128 [−0.000062, +0.001892] |
| `official` | 0.638404 | 0.637453 | +0.000951 [−0.000105, +0.001655] |
| `uniform` | 0.639605 | 0.638745 | +0.000860 [−0.000014, +0.001568] |
| Development | 0.688627 | 0.687102 | +0.001525 [−0.000479, +0.002856] |

The stop rule asked whether S4 beats S4N by more than 0.0005 bits. It does not.

## The 15 rows

Log loss in bits, lower is better. P2: 1,335 paintings, five folds, five reveal draws, the same draws for every row. The interval resamples paintings 20,000 times. In `test_like`, English, Arabic and Chinese can be revealed but are never targets.

| Row | CV `test_like` | Gain over S4N [95% CI] | Folds | Gain `official` | Gain `uniform` | Development | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S4N | 0.638463 | | | | | 0.687102 | reference |
| A | 0.638463 | +0.000000 [+0.000000, +0.000000] | 0/5 | +0.000000 | +0.000000 | 0.687102 | no |
| B | 0.638008 | +0.000455 [−0.000496, +0.001986] | 5/5 | +0.000420 | +0.001090 | 0.688212 | no |
| C | 0.638558 | −0.000095 [−0.000674, +0.000547] | 2/5 | −0.000190 | −0.000296 | 0.687995 | no |
| D | 0.637576 | +0.000887 [+0.000140, +0.001810] | 5/5 | +0.000856 | +0.000900 | 0.687054 | yes |
| AB | 0.637719 | +0.000744 [−0.000270, +0.002395] | 5/5 | +0.000659 | +0.001301 | 0.688212 | no |
| AC | 0.638558 | −0.000095 [−0.000674, +0.000547] | 2/5 | −0.000190 | −0.000296 | 0.687995 | no |
| AD | 0.637576 | +0.000887 [+0.000140, +0.001810] | 5/5 | +0.000856 | +0.000900 | 0.687054 | yes |
| BC | 0.638168 | +0.000295 [−0.000873, +0.002104] | 5/5 | +0.000187 | +0.000894 | 0.687869 | no |
| BD | 0.637577 | +0.000887 [−0.000131, +0.002471] | 5/5 | +0.000855 | +0.001575 | 0.687859 | no |
| CD | 0.638243 | +0.000220 [−0.000582, +0.001189] | 4/5 | +0.000102 | +0.000130 | 0.687676 | no |
| ABC | 0.637953 | +0.000510 [−0.000713, +0.002442] | 5/5 | +0.000346 | +0.001030 | 0.687869 | no |
| **ABD** | 0.637259 | +0.001204 [+0.000122, +0.002911] | 5/5 | +0.001111 | +0.001768 | 0.687859 | yes |
| ACD | 0.638243 | +0.000220 [−0.000582, +0.001189] | 4/5 | +0.000102 | +0.000130 | 0.687676 | no |
| BCD | 0.637958 | +0.000505 [−0.000753, +0.002287] | 5/5 | +0.000407 | +0.001107 | 0.687402 | no |
| ABCD | 0.637645 | +0.000818 [−0.000511, +0.002734] | 5/5 | +0.000682 | +0.001382 | 0.687402 | no |

A: covariance from every pair with at least one vote, weighted by precision. B: residuals scaled by (m(1−m))^γ. C: noise factors on revealed shares. D: logit mixture of the kriging, S3, the kriging on ABC, the official multi-source model and a small ridge learner.

D, AD and ABD pass. ABD has the lowest loss, and the next passing row is 0.000317 bits behind, so the tie rule (0.0003) does not apply.

## How firm is this choice

- **The choice of ABD over D is thin.** It clears the tie limit by 0.000017 bits. With a slightly larger limit the rule would take D.
- **A did almost nothing.** It was chosen in one fold of five (fold 4). On all of P2 the choice is "current", so the January model has no A in it and equals row BD fitted on all of P2. BD alone gains +0.000887 but its lower bound is −0.000131, so BD does not pass by itself.
- **C hurts when used alone** and does not help in combinations.
- **The gain comes from B and from the learner of D.** The mixture puts almost all its weight on the learner, which starts from the kriging logit and corrects it. S3 and the ABC kriging get zero weight in every fold.

## Options and weights of ABD

| Fold | A | γ | c En/Ar/Zh | c others | κ | Kriging, S3, ABC, S0m, learner | Strength | Ridge |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 1 | current | 0.5 | 1 | 1 | 300 | 0.000, 0.000, 0.000, 0.000, 1.000 | 0 | 3000 |
| 2 | current | 0.5 | 1 | 1 | 300 | 0.170, 0.000, 0.000, 0.007, 0.823 | 0 | 1000 |
| 3 | current | 0.5 | 1 | 1 | 1000 | 0.000, 0.000, 0.000, 0.007, 0.993 | 0 | 1000 |
| 4 | weighted | 0.5 | 1 | 1 | 30 | 0.000, 0.000, 0.000, 0.002, 0.998 | 0 | 1000 |
| 5 | current | 0.5 | 1 | 1 | 300 | 0.000, 0.000, 0.000, 0.000, 1.000 | 0 | 1000 |
| all of P2 | current | 0.5 | 1 | 1 | 300 | 0.022, 0.000, 0.000, 0.007, 0.971 | 0 | 1000 |

## Nested check

The whole rule runs on four folds and its choice is scored on the fifth. As in EXP-051, the held-out predictions are the out-of-fold ones already made; options inside each row are chosen without the scored fold.

| Held-out fold | Chosen on the other four | Held-out gain |
| --- | --- | ---: |
| 1 | AB | +0.000707 |
| 2 | ABD | +0.002122 |
| 3 | ABD | +0.000839 |
| 4 | D | +0.001290 |
| 5 | ABD | +0.002289 |

Mean +0.001450. The chosen row changes between ABD (3 times), AB and D.

## Where the gain is

Primary scenario. Mean loss over hidden cells, without the official macro weighting, so the numbers do not add up to the table above.

| Revealed languages | Hidden cells per draw | S4N | ABD | Gain |
| --- | ---: | ---: | ---: | ---: |
| 1 | 10.0 | 0.7438 | 0.7224 | +0.0214 |
| 2 | 92.8 | 0.6908 | 0.6910 | −0.0002 |
| 3 | 384.8 | 0.7789 | 0.7798 | −0.0010 |
| 4 | 1223.8 | 0.6849 | 0.6827 | +0.0022 |
| 5 | 1766.8 | 0.6866 | 0.6860 | +0.0006 |
| 6 | 1538.0 | 0.6520 | 0.6507 | +0.0013 |
| 7 | 743.2 | 0.6136 | 0.6118 | +0.0018 |
| 8 | 254.0 | 0.5694 | 0.5599 | +0.0095 |
| 9 | 30.6 | 0.4817 | 0.4771 | +0.0047 |

| English, Arabic or Chinese revealed | Hidden cells per draw | S4N | ABD | Gain |
| --- | ---: | ---: | ---: | ---: |
| yes | 3288.6 | 0.6632 | 0.6616 | +0.0017 |
| no | 2755.4 | 0.6749 | 0.6734 | +0.0014 |

| Target language | Hidden cells per draw | S4N | ABD | Gain |
| --- | ---: | ---: | ---: | ---: |
| Burmese | 117.8 | 0.7126 | 0.7081 | +0.0045 |
| Darija | 6.0 | 0.8671 | 0.8751 | −0.0080 |
| Emakhuwa | 2.6 | 0.8621 | 0.8716 | −0.0095 |
| Hausa | 442.6 | 0.5748 | 0.5714 | +0.0034 |
| Hindi | 462.4 | 0.6250 | 0.6220 | +0.0030 |
| Igbo | 721.8 | 0.6340 | 0.6330 | +0.0010 |
| Indonesian | 71.8 | 0.5707 | 0.5668 | +0.0039 |
| IsiZulu | 208.4 | 0.7423 | 0.7417 | +0.0006 |
| Kinyarwanda | 4.0 | 0.6058 | 0.6029 | +0.0030 |
| Korean | 602.4 | 0.7376 | 0.7375 | +0.0001 |
| Kyrgyz | 202.2 | 0.6238 | 0.6204 | +0.0033 |
| Malay | 304.4 | 0.6071 | 0.6054 | +0.0017 |
| Setswana | 106.8 | 0.6412 | 0.6406 | +0.0006 |
| Swahili | 435.0 | 0.7590 | 0.7573 | +0.0017 |
| Tagalog | 229.2 | 0.7348 | 0.7331 | +0.0017 |
| Tamil | 320.8 | 0.5636 | 0.5640 | −0.0004 |
| Thai | 75.4 | 0.5606 | 0.5604 | +0.0002 |
| Turkish | 254.8 | 0.6487 | 0.6472 | +0.0015 |
| Urdu | 6.4 | 0.4800 | 0.4792 | +0.0009 |
| Uzbek | 375.2 | 0.6918 | 0.6914 | +0.0004 |
| Vietnamese | 596.0 | 0.6265 | 0.6230 | +0.0035 |
| Yoruba | 498.0 | 0.8102 | 0.8103 | −0.0000 |

Darija, Emakhuwa, Kinyarwanda and Urdu rest on fewer than seven cells per draw.

## One limit of arm A

A needs NE predictions for the pairs with fewer than five votes. The two K1 parts of NE were predicted out of fold for them, with the same fold models. The C6 part (weight 0.2) was not: its fold adapters no longer exist, and making them again needs a GPU, which this task excludes. There C6 is K1 plus the additive language and painting mean of C6 − K1. No vote enters. Tested by leaving out one pair at a time where C6 exists, this moves the final value by 0.0102 RMS, against 0.0199 with K1 alone. It was fixed in the config before any score. Since A is "current" in the January model, no imputed value reaches it.

## Checks

**Independent audit: PASS.** `scripts/st2_002_audit.py` recomputes data, covariance, kriging, mixture, metric, bootstrap, rule and nested check with its own code. It takes the reveal sampler and the language list from ST2-001, and the fitted ridge and mixture coefficients from the saved models.

| Check | Result |
| --- | --- |
| Out-of-fold predictions of S4N and ABD, five folds, two of the five draws | largest difference 1.7e-15 |
| Covariances from raw votes | largest difference 1.1e-15; smallest eigenvalue 1e-6 |
| CV scores, 16 systems, three scenarios | largest difference 2.7e-7 (saved values are rounded) |
| Development ZIPs of S4N and ABD, 2,320 triples | within rounding |
| Selected row; five nested choices and their mean | identical |
| Lower bound of ABD with another seed, 1,000 draws | +0.000056 (main run +0.000122), still above 0 |

**Tests.** Every arm at its current option reproduces S4N. Scrambling hidden votes changes no prediction (0.0), and scrambling the votes of the scored fold changes no fitted parameter. Full suite: 933 passed, 6 skipped.

**January rehearsal: PASS**, on output of the EXP-051 Kaggle rehearsal 2, which holds everything the refit needs. The EXP-051 notebook needs no change.

- NE rebuilt with the filtered external model: ABC replays exactly on 13,600 P2 and 849 Development pairs, leak test 0.0, 69 minutes with two workers.
- ABD fitted on 1,420 train + val paintings; Development residuals come from the train-only models. The notebook built from that model passes the rehearsal.
- Without `--rehearsal`, both refit steps refuse this output. The guard also refuses a research label, a changed or missing filter receipt and the known research model.
- Renamed, shuffled Development test: 20/20 checks, including no grid, incomplete grid, NE absent, unknown language, a target that is also a source, and changed columns. If NE is absent the notebook names the ABC file.

The rehearsal does not show how NE scores after the real filter, because the evaluation list is not public.

## Steps for the owner

1. **10 January:** run the EXP-051 notebook and download its whole output into a new folder.
2. **11–16 January:** clean refit on this computer, by Claude Code or by hand. The result must have the label `EVALUATION_DAY`.
3. **From 17 January:** attach `st2_test.csv` and the top-level grid to `ST2_January_002.ipynb`, Run All, upload the file that `SUBMIT:` names.
4. **31 January, 23:59 UTC:** submissions close.

Commands and error messages are in the [runbook](../docs/st2_january.md).
