# HealthIO integration

HealthIO uses Esoxs as an independent recognition engine **over HTTP**. Neither side imports the other's code:
- Esoxs knows nothing about prescriptions, medicines or HealthIO's database.
- HealthIO never installs torch.

| Esoxs | HealthIO |
|---|---|
| Preprocessing, line detection | Medicine dictionary (DGDA), name matching |
| Handwriting recognition, n-best | Strength and dosage validation, BD notation |
| Confidence (uncalibrated) | Prescription rules, confidence caps |
| Training, evaluation, registry | Consent, anonymisation, the M1 evaluation set |
| | Human verification in the review screen |

## How a scan uses it

1. Claude vision reads the prescription. It stays the primary reader.
2. For each medicine line it found, HealthIO sends the page and that line's box to Esoxs: `POST /v1/recognize` with `regions`.
3. Esoxs returns one reading per box, with n-best candidates.
4. HealthIO matches that reading against its dictionary. If it disagrees with the vision reading, HealthIO caps confidence at 0.59 and adds the flag `second_reading_disagrees`. The review screen shows "HealthIO model (experimental) read: …".
5. Nothing is replaced automatically. A person confirms every medicine.

The client is `apps/api/app/ai/htr.py`. If Esoxs is not configured, is down, or is slow, the scan simply goes ahead without a second reading.

## Running it

```bash
# Esoxs (internal network only; no authentication)
cd Esoxs
ESOXS_MODEL=healthio-rx ESOXS_MODELS_DIR=/secure/esoxs/models \
  uv run uvicorn esoxs.api.main:app --host 0.0.0.0 --port 8090
```
```bash
# HealthIO: api and worker
HIO_AI_HTR_URL=http://esoxs:8090
HIO_AI_HTR_TIMEOUT_SECONDS=10
```

## Training on HealthIO data

1. HealthIO exports training lines. The exporter uses only samples whose consent includes `training`, and leaves out every doctor in the M1 evaluation set:
   ```bash
   cd "Health Io/apps/api"
   uv run python -m scripts.export_htr_lines SOURCE /secure/esoxs/lines --holdout M1_DATASET --salt <secret>
   ```
   It writes Esoxs's dataset format. The doctor's pseudonym becomes `writer`, and the medicine fields come along as extra keys.
2. Train with Esoxs (see [training.md](training.md)), with `data` set to `/secure/esoxs/lines`.
3. Judge the model with HealthIO's M1 harness on the independent evaluation set:
   ```bash
   uv run python -m scripts.eval_bd_baseline run DATASET OUT --recogniser htr
   uv run python -m scripts.eval_bd_baseline compare DATASET OUT OUT/predictions.jsonl OUT/predictions-htr.jsonl
   ```
4. Only then register it: `esoxs registry status <version> candidate --evidence comparison.md`, then `alias healthio-rx <version>`.

Prescription data, exports and checkpoints trained on them stay on HealthIO's encrypted storage. They never go into the Esoxs repository.

## The contract

```
POST /v1/recognize  {"image": base64, "regions": [{"x","y","w","h"}], "nbest": 3}
→ {"model": "<version>", "status": "<registry status>",
   "lines": [{"text", "confidence", "box", "nbest": [{"text", "score"}]}]}   one per region, in order
```

Boxes are fractions of the image HealthIO sends. Esoxs adds 1% padding, which is the same as the training crops. If you change this contract, update `apps/api/app/ai/htr.py` and the test `test_rest_api` in Esoxs together.
