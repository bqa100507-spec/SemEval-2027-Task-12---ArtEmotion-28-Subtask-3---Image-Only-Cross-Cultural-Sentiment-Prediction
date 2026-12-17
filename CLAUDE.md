# Claude Code notes for SemEval-2027 Task 12 ST3

@AGENTS.md

`AGENTS.md` holds the data, leakage and inference conventions. Its "Closed research boundary — TASK-024" section is historical: it still says `PRODUCTION = E50+L`. The current incumbent is recorded in `docs/project_state.md` on the newest branch, and that file wins when the two disagree.

## Where the latest work is (updated 2026-12-18)

- **EXP-044** (C6 at 8B, CS-CVA-3 dropped from the wrapper; packaged 2026-12-18, owner `SMOKE_ONLY` next) is the worktree `runs/exp044/review/` on `codex/exp044-c6-8b`, branched from the EXP-043 tip `66f25c3` (draft PR, not merged). It is the newest branch; read its `docs/project_state.md`, `docs/exp044_kaggle.md` and `configs/exp044.json`.
- **EXP-043** (B2 wrapper on P2, closed NO_CHANGE 2026-12-10) is the worktree `runs/exp043/review/` on `codex/exp043-wrapper-p2`, branched from the EXP-042 tip `212c24d` (draft PR #53, not merged). Read its `docs/project_state.md` and `reports/exp043_final.md`.
- **EXP-042** (V2-centred blend, closed ACCEPTED, K1) is the worktree `runs/exp042/review/` on `codex/exp042-v2-blend`, branched from the EXP-041 closure `3db2c42`. Read its `docs/project_state.md` and `reports/exp042_final.md`.
- The root checkout is on `codex/exp035-qwen3-cultural-residual` (2026-11-22) and is **stale**.
- EXP-037 is the worktree `runs/exp037/review/` on `codex/exp037-progressive-joint-adaptation` at `bcc8d846508428ac5d3e2231af49462ada00faa5`, open PR #44 (not merged).
- **EXP-041** (multi-family VLM-embedding ensemble, closed NO_GO) is the worktree `runs/exp041/review/` on `codex/exp041-vlm-embedding-ensemble`, branched from `codex/exp040-e3-lora` at `cde2715` (draft PR #51, not merged). Read its `docs/project_state.md` and `reports/exp041_final.md`.
- **EXP-040** (E3-LoRA, closed NO_GO) is the worktree `runs/exp040/review/` on `codex/exp040-e3-lora`, branched from `codex/h1-gate0` at `8961b86` (draft PR #50, not merged).
- **H1 Gate 0** (CPU analysis) is the worktree `runs/h1_gate0/review/` on `codex/h1-gate0`, branched from the EXP-039 tip `39adfa8`.
- **EXP-038** is the worktree `runs/exp038/review/` on `codex/exp038-cultural-deviation-ensemble`, branched from that EXP-037 commit (draft PR #47, not merged; EXP-038 closed). Open Claude Code there for EXP-038 work and read `docs/project_state.md`, `docs/experiment_registry.md`, `docs/experiment_workflow_standard.md`, `docs/exp038_kaggle.md` and `configs/exp038.json`.

## Current competition position

- **Organizer ruling (issue #2, 2026-12-07):** pretrained VLMs, frozen or fine-tuned, are allowed when ST3 inference uses only the image and the target language; original ArtELingo/ArtEmis annotations are allowed except for paintings in `phase_inputs/test/` (filter against `st3_test.csv`, 10 Jan); train + val may be used in the Evaluation phase; unlabeled images, including evaluation images, may be used. `UNCONFIRMED_QWEN_ST3` is resolved to `CONFIRMED_ELIGIBLE (organizer ruling 2026-12-07)`; archived ZIPs keep their old label. The January pipeline must accept any pair list, decoys included, deterministically (`tests/test_january_pairs.py`). Details: `docs/competition.md`.
- **EXP-043 (B2 wrapper on P2): closed NO_CHANGE 2026-12-10; best ZIP unchanged (`e7a48d8f…`).** W0 ≈ K1 alone in Contrast (+0.0002, n.s.); C6 earns weight (+0.20 C6 over K +0.0019, CI > 0), CS-CVA-3 does not. W5 passed every check but the argmax-only rule never evaluated it (recorded flaw; future rules evaluate the best passing row, and gates compare against the bare core). K1r failed. Report `reports/exp043_final.md`, audit `runs/exp043/closure/audit.json`. No successor designed.
- **Active incumbent: EXP-042 `B2_K1_cscva3`** (= EXP-043 W0 = EXP-044 R0; best ZIP `e7a48d8f9fa0189dbd1714771fe9f7114985bb5cfcb5c39cb125161b02736d6e`), owner-reported hosted Development **0.4799 (#1081155)**, local 0.479926. K1 = round6(0.5 FR + 0.5 V2) + neighborhood correction, inside the same B2 recipe. Qwen (V2, C6) eligible (ruling 2026-12-07); no MetaCLIP 2 in its core.
- **EXP-044 (C6 at 8B; rows R0–R4 without CS-CVA-3): packaged 2026-12-18, not run.** Last selection experiment before the train+val refit (EXP-045, not implemented). Best passing row vs R0, Log Loss guard +0.003 bits; NO_CHANGE keeps `e7a48d8f…`. Handoff `docs/exp044_kaggle.md`.
- **Previous incumbent: EXP-038 `B2_C2_cscva3`** = round6(0.80 × round6(0.75 × C2 + 0.25 × CS-CVA-3) + 0.20 × C6), adopted by the owner on 2026-11-27. Owner-reported hosted Dev **0.4737** (#1071328, best ZIP SHA-256 `62093a31da2cd1d864bad7b7818adf082524c09180e75ca0953d5177250ee4e6`), matching local 0.473743. It depends on Qwen (E3, C6), eligible since the ruling; E2 MetaCLIP 2 is CC-BY-NC-4.0.
- **Historical VLM-free fallback (no longer required by the rules): the EXP-036 ensemble** (75% Corrected Ridge + 25% epoch-5 CS-CVA), hosted 0.4703 (#1065924), then Corrected Ridge, then E50+L.
- EXP-037 original C6 blend: hosted 0.4728 (#1068597), closed.
- **EXP-039 (VLM-embedding scaling): closed NO_GO 2026-11-28; the incumbent is unchanged.** D2/D3/D4 failed against on-platform C2; E5/8B untested (patch 2 not executed by owner decision). Report `reports/exp039_final.md`, audit `runs/exp039/closure/audit.json`. No successor designed.
- **EXP-040 (E3-LoRA): closed NO_GO 2026-12-01; the incumbent is unchanged.** F1 +0.0005 and F2 +0.0011 failed against on-platform C2, and inner Contrast fell after LoRA in 4/5 folds. Report `reports/exp040_final.md` (it separates the owner's interpretation from the audited evidence), audit `runs/exp040/closure/audit.json`. The D4/F2 VLM-weight signal (about +0.001) is a watch item only; do not act on it. No successor designed.
- **EXP-041 (multi-family VLM-embedding ensemble): closed NO_GO 2026-12-02; the incumbent is unchanged.** G1–G3 each won only 2/5 filtered folds against on-platform C2. **V2 Qwen3-VL-Embedding-8B is the best single arm measured** (filtered 0.4697, +0.0092 [+0.0033, +0.0151] vs E3). Its sealed features are reusable: `features/V2/features.npz` in results `69b6083b…` (npz `5dddf2df…`, seal `670b1f0a…`). The post-hoc 0.5 FR + 0.5 V2 mix is exploratory, not a result. Report `reports/exp041_final.md`, audit `runs/exp041/closure/audit.json`.
- **EXP-042 (V2-centred blend): closed ACCEPTED, K1 (2026-12-03).** P2 filtered vs on-platform C2: +0.0051 [+0.0019, +0.0083], 5/5 folds; live V2 check bitwise; Development B2_K1 vs incumbent +0.0062 [+0.0003, +0.0121]. Watch item: the neighborhood correction lowers Development again (record only). Report `reports/exp042_final.md`, audit `runs/exp042/closure/audit.json`, draft PR #52 (not merged). No successor designed.
- **H1 Gate 0: STOP_H1 (2026-11-28).** Gold en/ar/zh deviations do not inform the 22 scored languages: oracle over C2 −0.0143 [−0.0211, −0.0076], split-reference r −0.009 [−0.020, +0.004]. Do not build H1 (ArtELingo en/ar/zh deviation pretraining). ArtELingo annotations are now allowed except for evaluation paintings (ruling 2026-12-07); the STOP_H1 evidence is unchanged. Report `reports/h1_gate0.md`.
- **EXP-038: closed GO (C2).** Report `reports/exp038_final.md`, audit `runs/exp038/closure/audit.json`. The old shared-basis design is SUPERSEDED. Its successor EXP-039 is closed NO_GO (above).
- Before any new Kaggle handoff, follow the pre-upload checklist in `docs/experiment_workflow_standard.md` (Linux preflight from the exact upload ZIP).

## Limits for Claude

- Do not start Kaggle/Colab GPU runs. Development gold is scorer-only. Never use hidden Evaluation labels or external annotations of evaluation artworks.
- Export validated ZIPs for every completed fit, but never upload to Codabench.
- Do not merge PR #44, the EXP-038 draft PR, draft PR #50, draft PR #51 or draft PR #52 (EXP-042), the EXP-043 draft PR or the EXP-044 draft PR, and push only on an explicit owner request.
- The owner plans to reuse the Track 3 model plus an adapter for Track 2 later; not started.
