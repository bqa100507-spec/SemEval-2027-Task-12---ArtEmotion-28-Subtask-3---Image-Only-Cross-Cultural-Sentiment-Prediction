# ArtEmotion-28 ST3 competition and provenance

The project pins organizer commit `cf7cc444cf56617f3b8417497c6930ad172c5c99`. The public ArtELingo-28 annotations live in `annotations/artelingo28_train_val.csv`. `split=train` supplies training votes and `split=val` supplies development gold. Images are under `images/<image_name>`. Use `painting` or `image_name` as the unique artwork key. The numeric `image_id` can identify multiple distinct artworks. [Pinned organizer README](https://github.com/artemotion-28/artemotion-28/blob/cf7cc444cf56617f3b8417497c6930ad172c5c99/README.md)

- Positive emotions are `amusement`, `awe`, `contentment`, and `excitement`. Negative emotions are `anger`, `disgust`, `fear`, and `sadness`. Exclude `other` and `something else` before requiring five votes for a painting-language pair. Each released annotation row represents one vote.
- Development input `phase_inputs/dev/st3_test.csv` provides `painting,language,image`. Model inputs are the image pixels and the target language. The submission is a ZIP containing `predictions.csv` at its root with `painting,language,p_positive`. This project validates exact coverage of the development input file.
- Keep the official evaluation phase separate. The organizers exclude English, Arabic and Chinese from evaluation-phase ST3 because the original ArtELingo release exposes their annotations for those paintings. Codabench permits pretrained image and language models and the use of captions from training annotations during training. It prohibits evaluation-painting annotations from every outside source and requires citation of each external resource. This baseline uses the official train split and the organizers' CLIP checkpoint. [Codabench Data page](https://www.codabench.org/competitions/18468/)
- Development submissions are visible to the team. The ST3 evaluation submission locks on 16 January 2027 at 23:59 UTC, before the other subtasks' inputs can reveal responses. Only the final evaluation submission counts for the ranking. Teams use one account and membership is fixed once evaluation begins. A system description paper is required for official ranking. [Codabench Evaluation and Terms pages](https://www.codabench.org/competitions/18468/)

## Organizer ruling on LLMs and additional data (issue #2, 2026-12-07)

The organizers answered the project's issue #2 on 2026-12-07 and closed it. The rules are in the README FAQ: [Can I use LLMs or additional data?](https://github.com/artemotion-28/artemotion-28#can-i-use-llms-or-additional-data)

1. **Original ArtELingo / ArtEmis annotations are allowed.** The Evaluation system must use no annotation, from any source, of a painting in `phase_inputs/test/`. Annotations of all other paintings are fine, including the competition train and val paintings.
2. **In the Evaluation phase, teams may train on train + val.**
3. **No list of evaluation IDs is published in advance.** `phase_inputs/test/st3_test.csv` (released 10 January) lists every evaluation painting. Filter external annotations against it before training.
4. **Unlabeled images may be used,** including the evaluation images (for example, for self-training).
5. **Pretrained VLMs, frozen or fine-tuned, are allowed** when ST3 inference uses only the image and the target language. There is no limit on the number or size of models. Organizers may request code.

What this changes for the project:
- `UNCONFIRMED_QWEN_ST3` is resolved: it becomes **`CONFIRMED_ELIGIBLE (organizer ruling 2026-12-07)`**. New ZIPs carry the new label. Archived ZIPs, manifests and receipts keep the label they were written with.
- A VLM-free fallback is no longer required. The EXP-036 ensemble and Corrected Ridge remain documented as historical fallbacks.
- **January pipeline requirement:**
  - It must accept an arbitrary pair list, including decoy pairs, in any order.
  - It must give the real pairs the same predictions whatever else is in the list.
  - The same input must give the same output.
  - `tests/test_january_pairs.py` checks this on CPU. It feeds a shuffled list with synthetic decoy pairs (new paintings, and real paintings in a language they lack) through `deploy_exp042.py infer` and `deploy_exp043.py compose`.

## Scoring

- **Cultural Contrast** averages per-painting Pearson correlations between predicted and observed positive shares across supplied languages. A painting needs at least three scored languages and nonconstant gold shares. For eligible paintings, constant predictions score zero. Paintings contribute equally.
- **Log Loss** clips `q` to `[0.01, 0.99]` and computes `-(k*log2(q) + (n-k)*log2(1-q))/n` per pair. Average pair losses within each language and macro-average languages with at least 20 evaluation pairs. Report this in bits per annotator. The language cutoff applies to Log Loss in the published ST3 description. The starter notebook's all-pairs mean is reported separately for comparison.

Local scoring is reconstructed from the published Codabench Evaluation page, pinned README and starter kit. The Codabench competition files endpoint returned HTTP 403 without authentication, so the exact hosted scorer remains unverified. Undefined aggregate metrics are represented by JSON `null`. [Codabench](https://www.codabench.org/competitions/18468/) · [Evaluation specification](https://github.com/artemotion-28/artemotion-28/blob/cf7cc444cf56617f3b8417497c6930ad172c5c99/README.md#evaluation) · [Starter notebook](https://github.com/artemotion-28/artemotion-28/blob/cf7cc444cf56617f3b8417497c6930ad172c5c99/starter_kit/starter_kit.ipynb)

## Baseline and licensing

The baseline uses frozen CLIP ViT-B/32, RGB images, the checkpoint's CLIP preprocessing, batch size 32 and L2-normalized 512-dimensional image projections. Features concatenate the projection, a training-language one-hot vector and their outer product. The classifier is L2-regularized scikit-learn Logistic Regression with `C=0.3`, `lbfgs`, `max_iter=3000`, and default tolerance and intercept. Each pair contributes a positive example weighted by the positive vote count and a negative example weighted by the remaining votes. Predictions are rounded to six decimals. The sparse representation preserves the feature values and weighted objective while reducing memory use. The language prior uses the starter kit's unweighted mean training-pair share by language, with fallback `0.7`. [Pinned baseline source](https://github.com/artemotion-28/artemotion-28/blob/cf7cc444cf56617f3b8417497c6930ad172c5c99/baselines/st3/clip_language_lr.py) · [Pinned CLIP checkpoint](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268)

Baseline adaptations retain the organizers' [MIT license notice](../licenses/ArtEmotion-28-MIT.txt). The annotations are CC BY 4.0. WikiArt images are third-party works with rights retained by the original rights holders. Cite the organizers and the ArtELingo-28 dataset in the paper. [Organizer licensing statement](https://github.com/artemotion-28/artemotion-28/blob/cf7cc444cf56617f3b8417497c6930ad172c5c99/README.md#license) · [ArtELingo-28 paper](https://aclanthology.org/2024.emnlp-main.1165/)
