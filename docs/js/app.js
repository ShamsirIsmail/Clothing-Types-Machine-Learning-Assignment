/* Clothing classifier: browser app. Model export and parity notes: scripts/web/README.md. */
(function () {
  "use strict";

  // Output index order of the trained model: t-shirt 0, pants 1, dress 2, shorts 3, outwear 4.
  const CLASSES = [
    { id: "t-shirt", name: "T-shirt", malay: "baju-T" },
    { id: "pants", name: "Pants", malay: "seluar panjang" },
    { id: "dress", name: "Dress", malay: "gaun" },
    { id: "shorts", name: "Shorts", malay: "seluar pendek" },
    { id: "outwear", name: "Outerwear", malay: "jaket / kot" },
  ];
  // Test-set confusion matrix from notebook 02 (rows true, columns predicted)
  const CONFUSION = [
    [17, 0, 1, 0, 0],
    [0, 18, 0, 0, 0],
    [0, 0, 17, 0, 1],
    [0, 0, 0, 17, 1],
    [1, 0, 0, 0, 17],
  ];
  const SAMPLES = [
    "t-shirt-1", "t-shirt-2", "pants-1", "pants-2", "dress-1",
    "dress-2", "shorts-1", "shorts-2", "outwear-1", "outwear-2",
  ].map((f) => ({ file: f + ".jpg", label: f.replace(/-\d$/, "") }))
    .concat([{ file: "tricky-t-shirt.jpg", label: "t-shirt", tricky: true }]);

  const MIN_TOP = 0.6;   // below this top-1 probability the page says it is unsure
  const MIN_GAP = 0.2;   // ... or when the top two are this close
  const MAX_SIDE = 1600; // huge photos are first scaled to this with the browser's resize
  const LIVE_MS = 350;   // live camera: time between predictions
  const PATCH = 56, STRIDE = 28, BATCH = 16; // occlusion map: 7 × 7 grey patches

  const $ = (id) => document.getElementById(id);
  const P = window.ClothingPreprocess;
  const stage = $("stage");
  let model = null;
  let busy = false;
  let pending = null;
  let stream = null;
  let facing = "environment";
  let live = false;
  let liveTimer = 0;
  let last = null;         // { probs, topI } of the last prediction
  let currentInput = null; // its 224x224x3 model input

  // ---------- model ----------
  function setStatus(text, cls) {
    $("model-status-text").textContent = text;
    if (cls) $("model-status").className = "status " + cls;
  }

  async function loadModel() {
    try {
      if (!window.tf) throw new Error("TensorFlow.js did not load");
      await tf.ready();
      model = await tf.loadGraphModel("model/model.json", {
        onProgress: (f) => setStatus(`Model ${Math.round(f * 100)}%`),
      });
      tf.tidy(() => model.predict(tf.zeros([1, 224, 224, 3])));
      setStatus(`Ready · ${tf.getBackend()}`, "ready");
      if (pending) { const p = pending; pending = null; classify(p); }
    } catch (err) {
      console.error(err);
      setStatus("Model failed", "error");
      showMessage("The model could not load.", err.message + ". Check your connection and reload.");
    }
  }

  // ---------- image → pixels ----------
  async function decode(blob) {
    if ("createImageBitmap" in window) {
      try {
        return await createImageBitmap(blob, { imageOrientation: "from-image" });
      } catch (e) { /* fall back to <img> */ }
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

  function sizeOf(src) {
    return {
      w: src.videoWidth || src.naturalWidth || src.width,
      h: src.videoHeight || src.naturalHeight || src.height,
    };
  }

  function toRgb(src) {
    let { w, h } = sizeOf(src);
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

  async function predictBatch(inputs) {
    const out = tf.tidy(() => {
      const x = tf.stack(inputs.map((a) => tf.tensor(a, [224, 224, 3], "int32"))).toFloat();
      return model.predict(x);
    });
    const data = await out.data();
    out.dispose();
    const res = [];
    for (let i = 0; i < inputs.length; i++) res.push(Array.from(data.slice(i * 5, i * 5 + 5)));
    return res;
  }

  // ---------- classify ----------
  async function classify(src, opts = {}) {
    if (!model) { pending = src; showMessage("Almost there.", "The model is still loading; your photo will run as soon as it is ready."); return; }
    if (busy) { if (!opts.live) pending = src; return; }
    busy = true;
    if (!opts.live) stage.classList.add("scanning");
    try {
      const t0 = performance.now();
      const { w, h, rgb } = toRgb(src);
      const input = P.letterbox(rgb, w, h);
      const t1 = performance.now();
      const [probs] = await predictBatch([input]);
      const t2 = performance.now();
      drawModelView(input);
      clearHeat();
      showResult(probs, t1 - t0, t2 - t1, opts.live);
      $("input-meta").textContent = `${sizeOf(src).w} × ${sizeOf(src).h}`;
      $("input-meta").hidden = false;
    } catch (err) {
      console.error(err);
      showMessage("That image could not be read.", "Try a JPG or PNG photo.");
    } finally {
      busy = false;
      stage.classList.remove("scanning");
      if (pending && model) { const p = pending; pending = null; classify(p); }
    }
  }

  function drawModelView(input) {
    currentInput = input;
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

  // ---------- readout ----------
  function pct(p) {
    const v = p * 100;
    return (v >= 99.95 ? ">99.9" : v < 0.1 ? "<0.1" : v.toFixed(1)) + "%";
  }

  function showMessage(title, body) {
    $("readout").hidden = true;
    $("readout-empty").hidden = false;
    const box = $("readout-empty");
    box.querySelectorAll("p").forEach((el) => el.remove());
    const t = document.createElement("p"); t.innerHTML = "<strong></strong>"; t.firstChild.textContent = title;
    const b = document.createElement("p"); b.className = "muted"; b.textContent = body;
    box.append(t, b);
  }

  function unsureText(p, gap) {
    if (p < MIN_TOP || gap < MIN_GAP) return "Low confidence";
    return p >= 0.95 ? "Very confident" : "Fairly confident";
  }

  function showResult(probs, prepMs, inferMs, isLive) {
    const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
    const [topP, topI] = order[0];
    const gap = topP - order[1][0];
    const top = CLASSES[topI];
    last = { probs, topI };

    $("readout-empty").hidden = true;
    const r = $("readout");
    r.hidden = false;
    $("top-code").textContent = unsureText(topP, gap);
    $("top-name").textContent = top.name;
    $("top-malay").textContent = "In Malay: " + top.malay;
    $("top-pct").textContent = pct(topP);
    $("ring-fg").style.strokeDashoffset = String(314.16 * (1 - topP));

    const unsure = topP < MIN_TOP || gap < MIN_GAP;
    $("warning").hidden = !unsure;
    r.classList.toggle("unsure", unsure);
    if (unsure) {
      const second = CLASSES[order[1][1]];
      $("warning-text").textContent =
        `Torn between ${top.name.toLowerCase()} and ${second.name.toLowerCase()}. ` +
        "Is it one of the five types? Try one item on a simple background.";
    }

    // Bars keep class order so they can animate in place between predictions.
    const bars = $("bars");
    if (!bars.children.length) {
      CLASSES.forEach((c, i) => {
        const li = document.createElement("li");
        li.className = "bar";
        li.innerHTML = `<span class="name">${c.name}</span>` +
          `<span class="track"><span class="fill"></span></span><span class="pct"></span>`;
        bars.appendChild(li);
      });
    }
    [...bars.children].forEach((li, i) => {
      li.classList.toggle("top", i === topI);
      li.querySelector(".pct").textContent = pct(probs[i]);
      requestAnimationFrame(() => { li.querySelector(".fill").style.width = Math.max(probs[i] * 100, 0.6) + "%"; });
    });

    $("timing").textContent = `${Math.round(prepMs + inferMs)} ms · ${tf.getBackend()}`;
    $("heat-btn").disabled = !!isLive;
    if (!isLive && window.matchMedia("(max-width: 920px)").matches) {
      r.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  // ---------- occlusion map: which regions, when greyed out, lower the score most ----------
  function clearHeat() {
    $("heat").classList.remove("on");
    $("heat-note").hidden = true;
    $("heat-btn").textContent = "Where is it looking?";
  }

  async function runHeatmap() {
    if (!last || busy) return;
    const heat = $("heat");
    if (heat.classList.contains("on")) { clearHeat(); return; }
    const base = Uint8Array.from(currentInput);
    const topI = last.topI;
    const baseP = last.probs[topI];
    const pos = [];
    for (let y = 0; y + PATCH <= 224; y += STRIDE) for (let x = 0; x + PATCH <= 224; x += STRIDE) pos.push([x, y]);
    busy = true;
    $("heat-btn").disabled = true;
    stage.classList.add("scanning");
    const sum = new Float32Array(224 * 224);
    const cnt = new Float32Array(224 * 224);
    try {
      for (let b = 0; b < pos.length; b += BATCH) {
        $("heat-btn").textContent = `Probing ${Math.round((b / pos.length) * 100)}%`;
        const chunk = pos.slice(b, b + BATCH);
        const inputs = chunk.map(([x0, y0]) => {
          const a = Uint8Array.from(base);
          for (let y = y0; y < y0 + PATCH; y++) a.fill(128, (y * 224 + x0) * 3, (y * 224 + x0 + PATCH) * 3);
          return a;
        });
        const res = await predictBatch(inputs);
        res.forEach((p, k) => {
          const drop = Math.max(0, baseP - p[topI]);
          const [x0, y0] = chunk[k];
          for (let y = y0; y < y0 + PATCH; y++) for (let x = x0; x < x0 + PATCH; x++) {
            sum[y * 224 + x] += drop;
            cnt[y * 224 + x] += 1;
          }
        });
      }
      let max = 0;
      for (let i = 0; i < sum.length; i++) { if (cnt[i]) sum[i] /= cnt[i]; if (sum[i] > max) max = sum[i]; }
      const ctx = heat.getContext("2d");
      const img = ctx.createImageData(224, 224);
      for (let i = 0; i < sum.length; i++) {
        const v = max > 0 ? sum[i] / max : 0;
        img.data[i * 4] = 249; img.data[i * 4 + 1] = 115; img.data[i * 4 + 2] = 22;
        img.data[i * 4 + 3] = Math.round(Math.pow(v, 1.2) * 190);
      }
      // soften the 7 x 7 patch grid (ctx.filter is skipped where unsupported)
      const off = document.createElement("canvas");
      off.width = off.height = 224;
      off.getContext("2d").putImageData(img, 0, 0);
      ctx.clearRect(0, 0, 224, 224);
      ctx.filter = "blur(10px)";
      ctx.drawImage(off, 0, 0);
      ctx.filter = "none";
      heat.classList.add("on");
      const note = $("heat-note");
      note.hidden = false;
      note.textContent = max < 0.02
        ? `No single patch changes the answer much: the whole item matters.`
        : `Orange = hiding that area lowers "${CLASSES[topI].name}" the most (up to ${Math.round(max * 100)} points).`;
      $("heat-btn").textContent = "Hide map";
    } finally {
      busy = false;
      $("heat-btn").disabled = false;
      stage.classList.remove("scanning");
    }
  }
  $("heat-btn").addEventListener("click", runHeatmap);

  // ---------- inputs ----------
  function showPhoto(url) {
    const img = $("photo-preview");
    img.src = url;
    img.hidden = false;
    $("stage-hint").hidden = true;
  }

  function setActiveSample(btn) {
    document.querySelectorAll(".sample.active").forEach((b) => b.classList.remove("active"));
    if (btn) btn.classList.add("active");
  }

  async function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) { showMessage("That's not an image.", "Pick a JPG, PNG or a photo from your camera."); return; }
    stopCamera();
    setActiveSample(null);
    showPhoto(URL.createObjectURL(file));
    try { classify(await decode(file)); } catch (e) { showMessage("That image could not be read.", "Try a JPG or PNG photo."); }
  }

  $("file-input").addEventListener("change", (e) => { handleFile(e.target.files[0]); e.target.value = ""; });
  $("capture-input").addEventListener("change", (e) => { handleFile(e.target.files[0]); e.target.value = ""; });
  stage.addEventListener("click", () => { if (!stream) $("file-input").click(); });
  stage.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && !stream) { e.preventDefault(); $("file-input").click(); }
  });
  ["dragenter", "dragover"].forEach((t) => stage.addEventListener(t, (e) => { e.preventDefault(); stage.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => stage.addEventListener(t, () => stage.classList.remove("over")));
  stage.addEventListener("drop", (e) => { e.preventDefault(); handleFile(e.dataTransfer.files[0]); });
  window.addEventListener("paste", (e) => {
    const item = [...((e.clipboardData || {}).items || [])].find((i) => i.type.startsWith("image/"));
    if (item) handleFile(item.getAsFile());
  });

  SAMPLES.forEach((s, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sample";
    const c = CLASSES.find((k) => k.id === s.label);
    b.title = s.tricky ? `A ${c.name.toLowerCase()} the model gets wrong` : `Sample ${i + 1}: ${c.name}`;
    b.innerHTML = `<img src="samples/${s.file}" alt="${b.title}" loading="lazy">` + (s.tricky ? '<span class="tag">Tricky</span>' : "");
    b.addEventListener("click", async () => {
      stopCamera();
      const img = b.querySelector("img");
      if (!img.complete) await img.decode();
      setActiveSample(b);
      showPhoto(img.src);
      classify(img);
    });
    $("samples").appendChild(b);
  });

  // ---------- camera ----------
  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { $("capture-input").click(); return; }
    try {
      if (stream) stream.getTracks().forEach((t) => t.stop());
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 960 } }, audio: false,
      });
      const v = $("camera-video");
      v.srcObject = stream;
      v.hidden = false;
      await v.play();
      $("photo-preview").hidden = true;
      $("stage-hint").hidden = true;
      $("main-controls").hidden = true;
      $("camera-controls").hidden = false;
      setActiveSample(null);
    } catch (err) {
      console.warn(err);
      stream = null;
      $("capture-input").click(); // phones: open the native camera instead
    }
  }

  function stopCamera() {
    setLive(false);
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    $("camera-video").hidden = true;
    $("main-controls").hidden = false;
    $("camera-controls").hidden = true;
    if ($("photo-preview").hidden) $("stage-hint").hidden = false;
  }

  function setLive(on) {
    live = on;
    const btn = $("live-toggle");
    btn.setAttribute("aria-pressed", String(on));
    btn.querySelector(".state").textContent = on ? "on" : "off";
    stage.classList.toggle("live", on);
    clearTimeout(liveTimer);
    if (on) liveTick();
  }

  async function liveTick() {
    if (!live || !stream) return;
    const v = $("camera-video");
    if (v.readyState >= 2) await classify(v, { live: true });
    liveTimer = setTimeout(liveTick, LIVE_MS);
  }

  $("camera-open").addEventListener("click", startCamera);
  $("camera-close").addEventListener("click", stopCamera);
  $("live-toggle").addEventListener("click", () => setLive(!live));
  $("camera-flip").addEventListener("click", () => { facing = facing === "environment" ? "user" : "environment"; startCamera(); });
  $("camera-capture").addEventListener("click", () => {
    const v = $("camera-video");
    const { w, h } = sizeOf(v);
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d").drawImage(v, 0, 0, w, h);
    stopCamera();
    showPhoto(c.toDataURL("image/jpeg", 0.92));
    classify(c);
  });

  // ---------- confusion matrix ----------
  (function buildMatrix() {
    const cm = $("cm");
    const note = $("cm-note");
    const head = (txt, cls) => { const d = document.createElement("div"); d.className = "h " + (cls || ""); d.textContent = txt; return d; };
    cm.appendChild(head(""));
    CLASSES.forEach((c) => cm.appendChild(head(c.name)));
    CONFUSION.forEach((row, i) => {
      cm.appendChild(head(CLASSES[i].name, "row"));
      row.forEach((n, j) => {
        const d = document.createElement("div");
        d.className = "c" + (i === j ? " diag" : n ? " err" : "");
        d.textContent = n;
        d.tabIndex = 0;
        const text = i === j
          ? `${n} of 18 ${CLASSES[i].name.toLowerCase()} photos classified correctly.`
          : n ? `${n} ${CLASSES[i].name.toLowerCase()} mistaken for ${CLASSES[j].name.toLowerCase()}.`
            : `No ${CLASSES[i].name.toLowerCase()} was mistaken for ${CLASSES[j].name.toLowerCase()}.`;
        const show = () => { note.textContent = text; };
        d.addEventListener("mouseenter", show);
        d.addEventListener("focus", show);
        d.addEventListener("click", show);
        cm.appendChild(d);
      });
    });
  })();

  // ---------- confidence explorer (90 test predictions) ----------
  (function buildExplorer() {
    const data = (window.TEST_CONFIDENCE || []).slice().sort((a, b) => b[0] - a[0]);
    const dots = $("thr-dots");
    const range = $("thr-range");
    if (!data.length || !range) return;
    const els = data.map(([, ok]) => {
      const i = document.createElement("i");
      if (!ok) i.dataset.bad = "1";
      dots.appendChild(i);
      return i;
    });
    function update() {
      const t = Number(range.value) / 100;
      range.style.setProperty("--p", ((range.value - range.min) / (range.max - range.min)) * 100 + "%");
      let kept = 0, right = 0;
      data.forEach(([p, ok], k) => {
        const on = p >= t;
        if (on) { kept++; if (ok) right++; }
        els[k].className = on ? (ok ? "" : "bad") : "off";
      });
      $("thr-val").textContent = range.value + "%";
      $("thr-cov").textContent = `${kept}/${data.length}`;
      $("thr-acc").textContent = kept ? ((right / kept) * 100).toFixed(1) + "%" : "–";
      $("thr-wrong").textContent = String(kept - right);
    }
    range.addEventListener("input", update);
    update();
  })();

  // ---------- reveal on scroll ----------
  if ("IntersectionObserver" in window) {
    const els = document.querySelectorAll(".feat, .step, .results > .card, .faq details, .section > h2, .cta-inner");
    const io = new IntersectionObserver((entries) => entries.forEach((e) => {
      if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
    }), { threshold: 0.15 });
    els.forEach((el, i) => { el.classList.add("reveal"); el.style.transitionDelay = (i % 4) * 80 + "ms"; io.observe(el); });
  }

  loadModel();
})();
