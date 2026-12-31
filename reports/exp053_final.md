# EXP-053 final report: FRT as the January primary, by owner decision

**Closed: REHEARSAL_PASS (2026-12-31).** The owner runs `notebooks/ST3_January_EXP053_Kaggle.ipynb` on 10 January. It writes three submissions: EXP-052 **FRT** (primary), EXP-051 **NE** and EXP-046 **ABC** (fallbacks). ST2 keeps using the NE grid.

**This is an owner override made after the scores were seen, not an experimental result.** [EXP-052](exp052_final.md) stays NO_CHANGE. FRT failed its frozen rule: filtered gain over NE +0.002753 with interval [−0.000434, +0.005881] and 3/5 folds, where the rule needs a lower bound above 0 and 4/5. The owner's reason: the expected gain is positive, and NE and ABC stay available.

[Config and limits](../configs/exp053.json) · [Runbook for 10 January](../docs/exp053_january.md) · [Receipts](exp053/)

## What the notebook does

1. ABC, with the unchanged EXP-046 package.
2. The evaluation filter of EXP-051: painting name, image name, or CLIP-L cosine of at least 0.85.
3. NE, with the unchanged EXP-051 package.
4. FRT, with the EXP-052 recipe fitted on train and validation. The three networks, both PCAs and the caption ridge are fitted from zero on the external paintings that the filter kept.

Each ZIP is written and validated before the next step. The package ships code, config, training votes, one mean caption embedding per external painting and language, and the seven-look features of train and validation. It ships no object fitted across external paintings, and the program stops if it finds one.

## Rehearsal

Private Kaggle run on T4 ×2, 31 December, first try. Test list: 1,488 pairs of 85 Development paintings and 200 external paintings that no earlier rehearsal used. The limits were fixed before the run. No repair of the package or notebook was needed.

| Check | Limit | Result | Pass |
| --- | ---: | ---: | :---: |
| External copies found and removed | 200 of 200 | 200 | yes |
| FRT against the Linux reference, 849 Development pairs, largest difference | 0.01 | 0.006389 | yes |
| NE against the Linux reference | 0.01 | 0.003127 | yes |
| ABC against the Linux reference | 0.01 | 0.002877 | yes |
| FRT computed again on Linux from the exported features | 0.0001 | 0.000003 | yes |
| Development Contrast of FRT, bug check only | 0.510076 ± 0.01 | 0.507111 | yes |
| Full grid, 7,125 rows with `p_FRT`, `p_NE`, `p_ABC` | complete | complete | yes |
| Forced failure of FRT (local) | NE and ABC valid | valid | yes |
| Notebook time | 6 h | 4.12 h | yes |

Notes on these numbers:

- **The January system is fitted on train and validation, so its own Development score is in-sample.** The Contrast check therefore runs the packaged program on Linux with the train-only population, and with the Development features and external models of the Kaggle run. This was written in the config before the run.
- **The references use the external models that the Kaggle run fitted,** as in EXP-051. Reported without a limit: with the three networks and the caption ridge fitted again on Linux, same seeds, predictions move by at most 0.000003.
- **FRT is more sensitive to the platform than NE:** 0.0064 against 0.0031.
- **The filter found 199 of the 285 test paintings at the earlier limit of 0.90 and 256 at 0.85.** Only 200 copies were planted, so at 0.85 it also removes look-alikes: 3,279 external paintings in total. The lowest cosine of a planted copy was 0.8713.
- **Forced failure** was tried twice with the real notebook cells on Linux: FRT stopped by the time limit, and the GPU job crashing. A rehearsal never names a file to submit, so the `SUBMIT:` line for NE and for ABC is covered by unit tests.

Time: 2.02 hours for FRT, of which 1.57 hours is the inner choice of the φ and ψ scales on two CPU workers.

## Other checks

- **Replay: exact.** The packaged program on Linux, with the stored EXP-052 external features and the train-only population, gives the EXP-052 Development predictions of NE and FRT, 0 of 849 rows different.
- **Separate audit: PASS** for the [package](exp053/audit_package.json) and the [Kaggle output](exp053/audit_run.json). It rebuilds the seven-look features from the raw looks and a sample of 400 caption means from the single captions, compares the runtime with Git, and shows that φ and ψ are centred on exactly the paintings that the filter kept. It refits the English caption ridge.
- **ST2: PASS.** Adding `p_FRT` changes no byte of the three ST2 ZIPs. The guard of `refit_st2_evaluation.py` accepts the output of this notebook as a rehearsal, and `p_primary` equals `p_NE`.
- **EXP-046 and EXP-051 packages:** unchanged, checked by hash. Their datasets were only attached.
- **Tests:** 972 passed, 6 skipped, 0 failed on 2026-12-31 (Windows, CPU, three parts in parallel).

Four mistakes were found in the checking scripts and corrected: an extra manifest file unpacked by the Linux check, a grid comparison that did not expect the 26 decoy pairs in two languages outside the 25-language grid, painting names mapped twice, and external paintings left in the Development score. The last three were found after the Kaggle run. No limit, prediction, package or notebook changed.

## To disclose in the paper

- FRT was chosen by the owner after its scores were seen, against the frozen rule of EXP-052.
- FRT is the best of seven rows, on a P2 that many experiments had reused. Its gain is optimistic. The nested check of EXP-052 gave a mean gain of −0.000058.
- Its hosted score is not known. Development was not used for the EXP-052 decision, but the owner had seen it (0.510076 against 0.498719 for NE).
- C6 enters raw at weight 0.2, as in NE.
- **The proposed confirmation on 236 sealed paintings (EXP-052C) was not run and not scored.** Those paintings were not unseen. Cross-validation predictions of EXP-002 to EXP-008, EXP-010, EXP-012, EXP-013 and EXP-015 cover all 236, and those experiments helped choose the language interactions (EXP-002), the CLIP and SigLIP2 blend (EXP-007) and CLIP-L (EXP-010). The train-only inner choices of EXP-052 also contain them; its P2 fold choices do not.

## Cost

Free Kaggle GPU time only. No Modal use.

## Next

Follow the [runbook](../docs/exp053_january.md) on 10 January. The owner uploads by hand. No successor is designed.

Branch `codex/exp053-frt-january`, [draft PR 65](https://github.com/bqa100507-spec/SemEval-2027-Task-12---ArtEmotion-28-Subtask-3---Image-Only-Cross-Cultural-Sentiment-Prediction/pull/65), not merged.
