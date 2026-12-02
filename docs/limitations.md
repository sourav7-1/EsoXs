# What is implemented, what is tested, what needs real data

## Implemented and tested (synthetic data, tiny random models)

| Area | What the tests show |
|---|---|
| Preprocessing | Deskew recovers known rotations within ±1° on synthetic pages; Otsu threshold; resizing; a blank page is handled |
| Line detection | Finds the right number of lines, top to bottom, on straight and rotated synthetic pages |
| Postprocessing | NFC (Bangla vowel signs) and whitespace only; a misspelling is kept |
| Recognition | TrOCR and CRNN load, train a few steps, save, reload and predict (with n-best for TrOCR); CRNN CTC time steps match the network, and lines too long for their image are counted, not zeroed; TrOCR training is refused when the tokenizer changes or cuts a line |
| Training | Data rules (illegible lines excluded, writer leak detected), config validation, 2,000-line minimum, versioning, run files |
| Dataset building | Folders → dataset; terms required; illegible and orphan files; per-writer splits |
| Evaluation | CER report per language |
| Registry | Statuses, evidence for candidates, aliases; rejected and retired models never load (alias, version id or path); SDK and API report the live registry status, and the API answers 503 once its model is rejected |
| SDK | Given regions, detected lines, batch, empty input; `ModelNotFoundError` when no model exists |
| REST API | HealthIO's contract, detection mode, raw-file upload, bad input → 422, region limit |
| CLI | JSON Lines in UTF-8 even on a cp1252 (Windows) stdout, plain text, any failing image does not stop the batch, missing or rejected model → exit 2 |

The tests prove the code paths work. **They say nothing about how well Esoxs reads handwriting.**

## Not known until real data exists

- **Accuracy in any language.** No model has been trained. Bangla, English and mixed text are supported by the design (Unicode charset, per-language metrics), not by results.
- **Confidence calibration.** Confidences are raw model probabilities. Use them to flag text for review, never to accept it. Calibration (temperature scaling on validation data) comes after the first real model.
- **Line detection on real pages.** The projection-profile detector is a classical baseline. It merges lines that touch or overlap, does not split columns, and has not been tried on real handwriting. A learned detector belongs behind `detect_lines()` once real pages show the need.
- **Deskew range.** It searches ±10°; larger rotations (sideways photos) rely on EXIF orientation.

## Not built yet

- Prefix beam search and n-best for CRNN.
- Word-level boxes.
- PDF input.
- Lexicon-constrained decoding. If added, it should stay optional and be reported as a suggestion beside the raw reading.
- Authentication on the REST API (run it on an internal network).
- Adapters for other domains (education, documents). The SDK and the dataset format are domain-neutral, so add an adapter when a real use case exists.
- Docker image.
