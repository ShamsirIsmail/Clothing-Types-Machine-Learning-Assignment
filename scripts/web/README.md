# Web demo: export and parity test

These scripts build `docs/model/` (the TensorFlow.js model used by the website in `docs/`)
and check it against the notebook results. The website itself needs none of this.

## 1. Export (Python, separate venv)

```bash
python -m venv .venv-web
.venv-web/bin/pip install -r scripts/web/requirements.txt
.venv-web/bin/pip install --no-deps tensorflowjs==4.22.0

# checks the SHA-256 of the trained model, rebuilds it without the
# augmentation layers (all 262 weights copied unchanged), saves a SavedModel
.venv-web/bin/python scripts/web/export_inference_model.py \
    models/supervised/selection/final_supervised_model.keras /tmp/savedmodel

.venv-web/bin/python scripts/web/convert_to_tfjs.py \
    --input_format=tf_saved_model --output_format=tfjs_graph_model \
    --signature_name=serving_default --saved_model_tags=serve \
    /tmp/savedmodel docs/model
```

Removed from the model: the `training_augmentation` block (RandomFlip, RandomRotation,
RandomBrightness, RandomContrast) and the Dropout layer, which do nothing at inference.
Kept: `pixel_clipping` (ReLU 0-255), `mobilenet_normalization` (x/127.5 - 1),
the MobileNetV2 backbone, global average pooling and the 5-class softmax head.

## 2. Parity test (Node)

Needs the processed and cleaned datasets from Google Drive, extracted outside the repo.

```bash
.venv-web/bin/python scripts/web/decode_originals.py <cleaned_dataset_dir> /tmp/decoded
cd scripts/web && npm install
node parity.js <processed_dataset_dir> /tmp/decoded <cleaned_dataset_dir>
```

Writes `results/tables/web/parity_results.json`.

| Test | What runs | Correct | Same class as notebook | Max prob. diff |
|---|---|---|---|---|
| A | processed 224×224 PNGs → TF.js model | 86/90 | 90/90 | 0.0000038 |
| B1 | Pillow-decoded originals → `docs/js/preprocess.js` → model | 86/90 | 90/90 | 0.0000038 |
| B2 | jpeg-js-decoded originals → `preprocess.js` → model | 86/90 | 90/90 | 0.034 |

B1: the JavaScript letterbox output is pixel-identical to the notebook's processed PNGs
for all 90 images. It is a port of Pillow 11.3's Lanczos resampler, so no canvas
resize or extra library was needed. B2 shows that a different JPEG decoder (as a
browser may use) changes pixels slightly (mean 0.39 levels) but no prediction.
