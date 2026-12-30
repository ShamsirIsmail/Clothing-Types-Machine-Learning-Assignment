/*
 * Parity test for the browser model (docs/model) against the notebook results
 * in results/tables/supervised/test_predictions.csv.
 *
 *   A  model only:      processed 224x224 test PNGs -> TF.js model
 *   B1 full pipeline:   Pillow-decoded originals -> docs/js/preprocess.js letterbox -> model
 *   B2 other decoder:   originals decoded with jpeg-js (not libjpeg) -> letterbox -> model
 *
 * Usage (from scripts/web, after `npm install`):
 *   node parity.js <processed_dataset_dir> <decoded_originals_dir> <cleaned_dataset_dir>
 */
const fs = require("fs");
const path = require("path");
const tf = require("@tensorflow/tfjs-node");
const { PNG } = require("pngjs");
const jpeg = require("jpeg-js");

const REPO = path.resolve(__dirname, "..", "..");
const P = require(path.join(REPO, "docs", "js", "preprocess.js"));
const CLASSES = ["t-shirt", "pants", "dress", "shorts", "outwear"];

function readCsv(file) {
  const [head, ...lines] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], v])));
}

function pngRgb(file) {
  const png = PNG.sync.read(fs.readFileSync(file));
  return P.rgbaToRgb(png.data);
}

async function predict(model, rgb224) {
  return tf.tidy(() => {
    const x = tf.tensor(rgb224, [1, 224, 224, 3], "int32").toFloat();
    return model.predict(x);
  }).data();
}

function compare(name, rows, probsList) {
  let correct = 0, sameClass = 0, maxDiff = 0, sumDiff = 0, n = 0;
  rows.forEach((r, i) => {
    const p = probsList[i];
    const pred = p.indexOf(Math.max(...p));
    if (pred === Number(r.actual_label)) correct++;
    if (pred === Number(r.predicted_label)) sameClass++;
    CLASSES.forEach((c, k) => {
      const d = Math.abs(p[k] - Number(r["probability_" + c]));
      maxDiff = Math.max(maxDiff, d);
      sumDiff += d;
      n++;
    });
  });
  const res = { test: name, correct, total: rows.length, same_prediction_as_notebook: sameClass,
    max_abs_prob_diff: maxDiff, mean_abs_prob_diff: sumDiff / n };
  console.log(JSON.stringify(res));
  return res;
}

async function main() {
  const [processedDir, decodedDir, cleanedDir] = process.argv.slice(2);
  const rows = readCsv(path.join(REPO, "results", "tables", "supervised", "test_predictions.csv"));
  const model = await tf.loadGraphModel("file://" + path.join(REPO, "docs", "model", "model.json"));
  const index = Object.fromEntries(
    JSON.parse(fs.readFileSync(path.join(decodedDir, "index.json"))).map((e) => [e.filename, e]));

  const A = [], B1 = [], B2 = [];
  let pixMax = 0, pixSum = 0, pixN = 0, exactImages = 0, b2PixMax = 0, b2PixSum = 0;
  for (const r of rows) {
    const processed = pngRgb(path.join(processedDir, r.processed_relative_path));
    A.push(Array.from(await predict(model, processed)));

    const e = index[r.filename];
    const raw = new Uint8Array(fs.readFileSync(path.join(decodedDir, e.raw)));
    const lb = P.letterbox(raw, e.width, e.height);
    let exact = true;
    for (let i = 0; i < lb.length; i++) {
      const d = Math.abs(lb[i] - processed[i]);
      if (d) exact = false;
      pixMax = Math.max(pixMax, d);
      pixSum += d;
    }
    pixN += lb.length;
    if (exact) exactImages++;
    B1.push(Array.from(await predict(model, lb)));

    const jp = jpeg.decode(fs.readFileSync(path.join(cleanedDir, r.actual_class, r.filename)),
      { useTArray: true, formatAsRGBA: false });
    const lb2 = P.letterbox(jp.data, jp.width, jp.height);
    for (let i = 0; i < lb2.length; i++) {
      const d = Math.abs(lb2[i] - processed[i]);
      b2PixMax = Math.max(b2PixMax, d);
      b2PixSum += d;
    }
    B2.push(Array.from(await predict(model, lb2)));
  }

  const results = {
    tfjs_version: tf.version.tfjs,
    A_model_only: compare("A model only (processed PNGs)", rows, A),
    B1_full_pipeline: compare("B1 JS letterbox on Pillow-decoded originals", rows, B1),
    B1_pixels: { images_pixel_identical: exactImages, total: rows.length,
      max_abs_pixel_diff: pixMax, mean_abs_pixel_diff: pixSum / pixN },
    B2_other_decoder: compare("B2 JS letterbox on jpeg-js-decoded originals", rows, B2),
    B2_pixels: { max_abs_pixel_diff: b2PixMax, mean_abs_pixel_diff: b2PixSum / pixN },
  };
  console.log(JSON.stringify(results.B1_pixels));
  console.log(JSON.stringify(results.B2_pixels));
  const out = path.join(REPO, "results", "tables", "web", "parity_results.json");
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, JSON.stringify(results, null, 2) + "\n");
  console.log("wrote " + path.relative(REPO, out));
}

main().catch((e) => { console.error(e); process.exit(1); });
