# Evaluation

## NusaAksara (real pages, locked test set)

[NusaAksara](https://huggingface.co/datasets/NusaAksara/NusaAksara) (ACL 2025) has 816 Javanese
and 823 Sundanese line images from real documents with Unicode transcriptions. **Its license is
non-commercial: we use it only to measure, never to train, tune thresholds on, build language
models from, or redistribute.** 7 lines transcribed in Latin are left out.

```bash
python eval/fetch_nusaaksara.py                 # once, into data/nusaaksara/ (git-ignored)
python eval/lens_eval.py --script jawa --tag v25
python eval/lens_eval.py --script jawa --tag new --compare outputs/lens_eval/v25_jawa
```

`lens_eval.py` runs the full pipeline (what Lens returns) and reports:

- **chars**: 1 − edits / reference characters, ignoring whitespace and format characters, Jawa
  marks in the order of `orthography.canonical_sort_jawa`. Comparable with all earlier versions.
- **exact**: share of lines read without any error under the same normalisation.
- **literal**: the text as a person would copy it (spaces and ZWNJ count).
- **writable**: share of outputs that the writing rules accept.
- `--compare`: change in chars with a 95% bootstrap interval resampled **by source document**
  (lines of one page are not independent).

`eval/nusaaksara_eval.py` scores the old segmentation of the Flutter test app (modes `app` and
`direct`); kept for the history in the changelog.

## Synthetic stress test

```bash
python eval/synthetic_stress.py --script jawa --varied --mode auto --prep focus,frame,dots,light --tag v25
```

Sentences from the corpus *test* split rendered with every font (training fonts and the 20% held
out), as short words, single lines and paragraphs, in four conditions: clean, phone photo, dark
edge, photo of a screen. `--script-auto` lets the pipeline choose the script as Lens does.

## Other benches

- `eval/seg_bench.py`: line finding on dense paragraphs of 1–12 lines.
- `eval/space_bench.py`: Sundanese word spaces at the points where long lines are cut.
- `tools/lint_labels.py`: training text against the writing rules.

## Accepting a new model or pipeline change

A change that alters what the OCR reads is accepted when, on both scripts, NusaAksara chars do
not drop (the 95% interval of the change stays above −0.1 points), exact does not drop, the stress
test on unseen fonts does not drop, and short lines/single letters are not lost. Report the numbers
in the pull request.
