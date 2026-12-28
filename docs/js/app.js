/* Clothing Type Classifier: browser app. Model export and parity notes: scripts/web/README.md. */
(function () {
  "use strict";

  // Output index order from reports/preprocessing/class_mapping.json.
  const CLASSES = [
    { id: "t-shirt", name: "T-shirt", malay: "Baju-T", emoji: "👕" },
    { id: "pants", name: "Pants", malay: "Seluar panjang", emoji: "👖" },
    { id: "dress", name: "Dress", malay: "Gaun", emoji: "👗" },
    { id: "shorts", name: "Shorts", malay: "Seluar pendek", emoji: "🩳" },
    { id: "outwear", name: "Outerwear", malay: "Jaket / kot", emoji: "🧥" },
  ];
  const SAMPLES = [
    "t-shirt-1", "t-shirt-2", "pants-1", "pants-2", "dress-1",
    "dress-2", "shorts-1", "shorts-2", "outwear-1", "outwear-2",
  ].map((f) => ({ file: f + ".jpg", label: f.replace(/-\d$/, "") }))
    .concat([{ file: "tricky-t-shirt.jpg", label: "t-shirt", tricky: true }]);

  // Below these the page says it is unsure.
  const MIN_TOP = 0.6;
  const MIN_GAP = 0.2;
  // Very large photos are first scaled down to this longest side with the
  // browser's own resize; the exact Pillow-style Lanczos step then makes 224.
  const MAX_SIDE = 1600;

  const $ = (id) => document.getElementById(id);
  const P = window.ClothingPreprocess;
  let model = null;
  let busy = false;
  let pending = null; // latest image picked while the model was loading or busy
  let stream = null;
  let facing = "environment";

  // ---------- model ----------
  async function loadModel() {
    const text = $("model-status-text");
    try {
      if (!window.tf) throw new Error("TensorFlow.js did not load (are you offline?)");
      await tf.ready();
      model = await tf.loadGraphModel("model/model.json", {
        onProgress: (f) => { text.textContent = `Loading model… ${Math.round(f * 100)}%`; },
      });
      tf.tidy(() => model.predict(tf.zeros([1, 224, 224, 3])));
      $("model-status").classList.add("ready");
      text.textContent = `Model ready (${tf.getBackend()})`;
      setTimeout(() => $("model-status").classList.add("hide"), 2500);
      if (pending) { const p = pending; pending = null; classify(p); }
    } catch (err) {
      console.error(err);
      $("model-status").classList.add("error");
      text.textContent = "Could not load the model. " + err.message;
    }
  }

  // ---------- image → pixels ----------
  async function decode(blob) {
    if ("createImageBitmap" in window) {
      try {
        return await createImageBitmap(blob, { imageOrientation: "from-image" });
      } catch (e) { /* fall back to <img> below */ }
    }
    const url = URL.createObjectURL(blob);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      return img;
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function sourceSize(src) {
    return {
      w: src.videoWidth || src.naturalWidth || src.width,
      h: src.videoHeight || src.naturalHeight || src.height,
    };
  }

  function toRgb(src) {
    let { w, h } = sourceSize(src);
    const s = Math.min(1, MAX_SIDE / Math.max(w, h));
    w = Math.max(1, Math.round(w * s));
    h = Math.max(1, Math.round(h * s));
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#fff"; // transparent PNGs get a white background
    ctx.fillRect(0, 0, w, h);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, 0, 0, w, h);
    return { rgb: P.rgbaToRgb(ctx.getImageData(0, 0, w, h).data), w, h };
  }

  // ---------- classify ----------
  async function classify(src) {
    if (!model) { pending = src; showLoadingResult(); return; }
    if (busy) { pending = src; return; }
    busy = true;
    document.body.classList.add("busy");
    try {
      const t0 = performance.now();
      const { rgb, w, h } = toRgb(src);
      const input = P.letterbox(rgb, w, h);
      drawModelView(input);
      const t1 = performance.now();
      const out = tf.tidy(() =>
        model.predict(tf.tensor(input, [1, 224, 224, 3], "int32").toFloat()));
      const probs = await out.data();
      out.dispose();
      const t2 = performance.now();
      showResult(Array.from(probs), t1 - t0, t2 - t1);
    } catch (err) {
      console.error(err);
      alertInline("Sorry, that image could not be read. Try a JPG or PNG.");
    } finally {
      busy = false;
      document.body.classList.remove("busy");
      if (pending && model) { const p = pending; pending = null; classify(p); }
    }
  }

  function drawModelView(input) {
    const ctx = $("model-view").getContext("2d");
    const img = ctx.createImageData(224, 224);
    for (let i = 0, j = 0; i < input.length; i += 3, j += 4) {
      img.data[j] = input[i];
      img.data[j + 1] = input[i + 1];
      img.data[j + 2] = input[i + 2];
      img.data[j + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  // ---------- render ----------
  function pct(p) {
    const v = p * 100;
    return (v >= 99.95 ? ">99.9" : v < 0.1 ? "<0.1" : v.toFixed(1)) + "%";
  }

  function showLoadingResult() {
    $("result-empty").hidden = false;
    $("result-empty").querySelector("p").textContent = "Waiting for the model to finish loading…";
  }

  function showResult(probs, prepMs, inferMs) {
    const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
    const [topP, topI] = order[0];
    const gap = topP - order[1][0];
    const top = CLASSES[topI];

    $("result-empty").hidden = true;
    $("result").hidden = false;
    $("top-emoji").textContent = top.emoji;
    $("top-name").textContent = top.name;
    $("top-malay").textContent = "(" + top.malay + ")";
    $("top-pct").textContent = pct(topP);

    const unsure = topP < MIN_TOP || gap < MIN_GAP;
    $("warning").hidden = !unsure;
    $("result").classList.toggle("unsure", unsure);
    if (unsure) {
      const second = CLASSES[order[1][1]];
      $("warning-text").textContent =
        `It is torn between ${top.name.toLowerCase()} and ${second.name.toLowerCase()}. ` +
        "Is this one of the 5 supported types? Try one item on a plain background.";
    }

    const bars = $("bars");
    bars.innerHTML = "";
    order.forEach(([p, i], rank) => {
      const c = CLASSES[i];
      const li = document.createElement("li");
      li.className = rank === 0 ? "bar top" : "bar";
      li.innerHTML =
        `<span class="bar-label"><span aria-hidden="true">${c.emoji}</span> ${c.name}</span>` +
        `<span class="bar-track"><span class="bar-fill"></span></span>` +
        `<span class="bar-pct">${pct(p)}</span>`;
      bars.appendChild(li);
      requestAnimationFrame(() => {
        li.querySelector(".bar-fill").style.width = Math.max(p * 100, 0.5) + "%";
      });
    });

    $("timing").textContent =
      `Prepared in ${Math.round(prepMs)} ms, predicted in ${Math.round(inferMs)} ms on ${tf.getBackend()}.`;
    if (window.matchMedia("(max-width: 860px)").matches) {
      $("result").scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function alertInline(msg) {
    $("result-empty").hidden = false;
    $("result").hidden = true;
    $("result-empty").querySelector("p").textContent = msg;
  }

  function showPhoto(url) {
    const img = $("photo-preview");
    img.src = url;
    img.hidden = false;
    $("drop-hint").hidden = true;
  }

  // ---------- inputs ----------
  async function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      alertInline("That file is not an image.");
      return;
    }
    showPhoto(URL.createObjectURL(file));
    try {
      classify(await decode(file));
    } catch (e) {
      alertInline("Sorry, that image could not be read. Try a JPG or PNG.");
    }
  }

  $("file-input").addEventListener("change", (e) => { handleFile(e.target.files[0]); e.target.value = ""; });
  $("capture-input").addEventListener("change", (e) => { handleFile(e.target.files[0]); e.target.value = ""; });

  const dz = $("dropzone");
  dz.addEventListener("click", () => $("file-input").click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file-input").click(); }
  });
  ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, () => dz.classList.remove("over")));
  dz.addEventListener("drop", (e) => { e.preventDefault(); handleFile(e.dataTransfer.files[0]); });
  window.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData || {}).items || []].find((i) => i.type.startsWith("image/"));
    if (item) handleFile(item.getAsFile());
  });

  // Samples
  const samplesEl = $("samples");
  SAMPLES.forEach((s) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sample" + (s.tricky ? " tricky" : "");
    const c = CLASSES.find((k) => k.id === s.label);
    b.title = s.tricky ? `A tricky ${c.name.toLowerCase()} the model gets wrong` : `Sample: ${c.name}`;
    b.innerHTML = `<img src="samples/${s.file}" alt="${b.title}" loading="lazy">` +
      (s.tricky ? '<span class="tag">tricky</span>' : "");
    b.addEventListener("click", async () => {
      const img = b.querySelector("img");
      if (!img.complete) await img.decode();
      showPhoto(img.src);
      classify(img);
    });
    samplesEl.appendChild(b);
  });

  // Camera
  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      $("capture-input").click(); // phones: opens the native camera
      return;
    }
    try {
      stopCamera();
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 1280 } },
        audio: false,
      });
      const v = $("camera-video");
      v.srcObject = stream;
      await v.play();
      $("camera").hidden = false;
      dz.hidden = true;
    } catch (err) {
      console.warn(err);
      $("capture-input").click();
    }
  }

  function stopCamera() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    $("camera").hidden = true;
    dz.hidden = false;
  }

  $("camera-open").addEventListener("click", startCamera);
  $("camera-close").addEventListener("click", stopCamera);
  $("camera-flip").addEventListener("click", () => {
    facing = facing === "environment" ? "user" : "environment";
    startCamera();
  });
  $("camera-capture").addEventListener("click", () => {
    const v = $("camera-video");
    const { w, h } = sourceSize(v);
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d").drawImage(v, 0, 0, w, h);
    stopCamera();
    showPhoto(c.toDataURL("image/jpeg", 0.92));
    classify(c);
  });

  loadModel();
})();
