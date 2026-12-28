/*
 * Letterbox preprocessing shared by the web page and the Node parity test.
 *
 * Reproduces the training pipeline exactly:
 *   PIL.ImageOps.pad(img, (224, 224), method=LANCZOS, color=(128, 128, 128))
 * from notebooks/02_data_preprocessing.ipynb (Pillow 11.3.0).
 *
 * The resize is a port of Pillow's Resample.c (Lanczos-3, separable,
 * 22-bit fixed-point coefficients, horizontal pass then vertical pass,
 * clipping to uint8 after each pass), so it does not depend on how a
 * browser's canvas happens to scale images.
 *
 * Input:  RGB bytes (Uint8Array / Uint8ClampedArray, length w*h*3).
 * Output: Uint8Array of 224*224*3 RGB bytes, the raw 0-255 model input.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.ClothingPreprocess = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const SIZE = 224;
  const PAD = 128;
  const PRECISION_BITS = 32 - 8 - 2;
  const ONE = 1 << PRECISION_BITS; // 2^22
  const HALF = 1 << (PRECISION_BITS - 1);

  // Python's round(): halves go to the even neighbour.
  function pyRound(x) {
    const f = Math.floor(x);
    const diff = x - f;
    if (diff > 0.5) return f + 1;
    if (diff < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  function sinc(x) {
    if (x === 0) return 1;
    x *= Math.PI;
    return Math.sin(x) / x;
  }

  function lanczos(x) {
    if (-3 <= x && x < 3) return sinc(x) * sinc(x / 3);
    return 0;
  }

  // Pillow precompute_coeffs + normalize_coeffs_8bpc.
  function coeffs(inSize, outSize) {
    const scale = inSize / outSize;
    const filterscale = Math.max(scale, 1);
    const support = 3 * filterscale;
    const ksize = Math.ceil(support) * 2 + 1;
    const bounds = new Int32Array(outSize * 2);
    const kk = new Float64Array(outSize * ksize);
    const ss = 1 / filterscale;
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale;
      let xmin = Math.trunc(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      let xmax = Math.trunc(center + support + 0.5);
      if (xmax > inSize) xmax = inSize;
      xmax -= xmin;
      let ww = 0;
      const k = new Float64Array(ksize);
      for (let x = 0; x < xmax; x++) {
        const w = lanczos((x + xmin - center + 0.5) * ss);
        k[x] = w;
        ww += w;
      }
      for (let x = 0; x < xmax; x++) {
        if (ww !== 0) k[x] /= ww;
        const v = k[x] * ONE;
        kk[xx * ksize + x] = v < 0 ? Math.trunc(-0.5 + v) : Math.trunc(0.5 + v);
      }
      bounds[xx * 2] = xmin;
      bounds[xx * 2 + 1] = xmax;
    }
    return { ksize, bounds, kk };
  }

  function clip8(ss) {
    const v = Math.floor(ss / ONE);
    return v < 0 ? 0 : v > 255 ? 255 : v;
  }

  function resizeHorizontal(src, w, h, outW) {
    const { ksize, bounds, kk } = coeffs(w, outW);
    const out = new Uint8Array(outW * h * 3);
    for (let y = 0; y < h; y++) {
      const row = y * w * 3;
      for (let xx = 0; xx < outW; xx++) {
        const xmin = bounds[xx * 2];
        const xmax = bounds[xx * 2 + 1];
        const k = xx * ksize;
        let r = HALF, g = HALF, b = HALF;
        for (let x = 0; x < xmax; x++) {
          const p = row + (x + xmin) * 3;
          const c = kk[k + x];
          r += src[p] * c;
          g += src[p + 1] * c;
          b += src[p + 2] * c;
        }
        const o = (y * outW + xx) * 3;
        out[o] = clip8(r);
        out[o + 1] = clip8(g);
        out[o + 2] = clip8(b);
      }
    }
    return out;
  }

  function resizeVertical(src, w, h, outH) {
    const { ksize, bounds, kk } = coeffs(h, outH);
    const out = new Uint8Array(w * outH * 3);
    for (let yy = 0; yy < outH; yy++) {
      const ymin = bounds[yy * 2];
      const ymax = bounds[yy * 2 + 1];
      const k = yy * ksize;
      for (let x = 0; x < w; x++) {
        let r = HALF, g = HALF, b = HALF;
        for (let y = 0; y < ymax; y++) {
          const p = ((y + ymin) * w + x) * 3;
          const c = kk[k + y];
          r += src[p] * c;
          g += src[p + 1] * c;
          b += src[p + 2] * c;
        }
        const o = (yy * w + x) * 3;
        out[o] = clip8(r);
        out[o + 1] = clip8(g);
        out[o + 2] = clip8(b);
      }
    }
    return out;
  }

  // Pillow Image.resize with LANCZOS (no reducing_gap).
  function resizeLanczos(src, w, h, outW, outH) {
    let data = src, cw = w;
    if (outW !== w) {
      data = resizeHorizontal(data, w, h, outW);
      cw = outW;
    }
    if (outH !== h) data = resizeVertical(data, cw, h, outH);
    return data === src ? Uint8Array.from(src) : data;
  }

  // PIL.ImageOps.pad(image, (224, 224), LANCZOS, color=128, centering=(0.5, 0.5))
  function letterbox(rgb, w, h) {
    const imRatio = w / h;
    if (imRatio === 1) return resizeLanczos(rgb, w, h, SIZE, SIZE);
    const out = new Uint8Array(SIZE * SIZE * 3).fill(PAD);
    let nw = SIZE, nh = SIZE, x0 = 0, y0 = 0;
    if (imRatio > 1) {
      nh = pyRound((h / w) * SIZE);
      y0 = pyRound((SIZE - nh) * 0.5);
    } else {
      nw = pyRound((w / h) * SIZE);
      x0 = pyRound((SIZE - nw) * 0.5);
    }
    const img = nw === w && nh === h ? rgb : resizeLanczos(rgb, w, h, nw, nh);
    for (let y = 0; y < nh; y++) {
      const s = y * nw * 3;
      out.set(img.subarray(s, s + nw * 3), ((y + y0) * SIZE + x0) * 3);
    }
    return out;
  }

  // RGBA (e.g. canvas ImageData.data) -> RGB, dropping alpha.
  function rgbaToRgb(rgba) {
    const n = rgba.length / 4;
    const out = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) {
      out[i * 3] = rgba[i * 4];
      out[i * 3 + 1] = rgba[i * 4 + 1];
      out[i * 3 + 2] = rgba[i * 4 + 2];
    }
    return out;
  }

  return { SIZE, letterbox, resizeLanczos, rgbaToRgb, pyRound };
});
