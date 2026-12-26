<!-- Title = the squash commit: `<type>(<scope>): <what changes>`, e.g. `fix(pipeline): keep short lines on dotted paper`.
     See CONTRIBUTING.md. One concern per pull request. -->

## What and why

<!-- What does this change, and what problem does it solve? Link the issue: "Closes #123". -->

## How it was checked

<!-- Commands you ran and their results. For anything that can change what the OCR reads
     (pipeline, decoding, preprocessing, models, training data), paste the before/after numbers: -->

- [ ] `pytest` and `ruff check .` pass
- [ ] Changes OCR output: `python eval/lens_eval.py --script <jawa|sunda> --tag <name> --compare <old run>` for both
      scripts, numbers below (chars, exact, 95% interval)
- [ ] Changes training data or the generator: `python tools/lint_labels.py` passes and a sample dataset was linted
      with `--dataset`

| | before | after |
|---|---:|---:|
| NusaAksara Jawa chars / exact | | |
| NusaAksara Sunda chars / exact | | |

## Checklist

- [ ] Commits follow Conventional Commits and are signed off (`git commit -s`, DCO)
- [ ] No NusaAksara images or transcriptions, private photos, or fonts/data without a redistribution license
      are added
- [ ] Docs, `CHANGELOG.md` (Unreleased) and the model card are updated if behaviour or numbers changed
