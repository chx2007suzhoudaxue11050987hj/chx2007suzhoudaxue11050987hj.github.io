/* ============================================================
   AI 美颜实验室 · 作业 03（第三期 V3）
   原生 Canvas：高斯 / 双边滤波 / 肤色掩膜 / 关键点可视化 /
                分区形变（瘦脸·大眼）/ 高频回贴 / 前后对比导出 /
                风格滤镜 / 妆容合成 / 电子头发 / 穿搭叠层 / 可拖拽贴纸
   ============================================================ */
(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const TAU = Math.PI * 2;

  /* ============================================================
     基础图像算法
     ============================================================ */

  function gaussKernel(r) {
    const sigma = Math.max(0.6, r / 1.6);
    const k = [];
    let sum = 0;
    for (let i = -r; i <= r; i++) {
      const v = Math.exp(-(i * i) / (2 * sigma * sigma));
      k.push(v);
      sum += v;
    }
    return k.map(v => v / sum);
  }

  function gaussianBlur(src, w, h, r) {
    const k = gaussKernel(r);
    const n = k.length;
    const tmp = new Float32Array(w * h * 3);
    const out = new Uint8ClampedArray(w * h * 4);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let R = 0, G = 0, B = 0;
        for (let t = 0; t < n; t++) {
          const xx = clamp(x + t - r, 0, w - 1);
          const i = (y * w + xx) * 4;
          R += src[i] * k[t];
          G += src[i + 1] * k[t];
          B += src[i + 2] * k[t];
        }
        const o = (y * w + x) * 3;
        tmp[o] = R; tmp[o + 1] = G; tmp[o + 2] = B;
      }
    }

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let R = 0, G = 0, B = 0;
        for (let t = 0; t < n; t++) {
          const yy = clamp(y + t - r, 0, h - 1);
          const i = (yy * w + x) * 3;
          R += tmp[i] * k[t];
          G += tmp[i + 1] * k[t];
          B += tmp[i + 2] * k[t];
        }
        const o = (y * w + x) * 4;
        out[o] = R; out[o + 1] = G; out[o + 2] = B; out[o + 3] = 255;
      }
    }
    return out;
  }

  function bilateral(src, w, h, r, sigmaR) {
    const k = gaussKernel(r);
    const n = k.length;
    const tmp = new Float32Array(w * h * 3);
    const out = new Uint8ClampedArray(w * h * 4);

    const lut = new Float32Array(256);
    const inv = 1 / (2 * sigmaR * sigmaR);
    for (let d = 0; d < 256; d++) lut[d] = Math.exp(-d * d * inv);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const ci = (y * w + x) * 4;
        const lum = 0.299 * src[ci] + 0.587 * src[ci + 1] + 0.114 * src[ci + 2];
        let R = 0, G = 0, B = 0, ws = 0;

        for (let t = 0; t < n; t++) {
          const xx = clamp(x + t - r, 0, w - 1);
          const i = (y * w + xx) * 4;
          const l = 0.299 * src[i] + 0.587 * src[i + 1] + 0.114 * src[i + 2];
          let d = Math.round(l - lum);
          if (d < 0) d = -d;
          const wt = k[t] * lut[d > 255 ? 255 : d];
          R += src[i] * wt;
          G += src[i + 1] * wt;
          B += src[i + 2] * wt;
          ws += wt;
        }
        const o = (y * w + x) * 3;
        tmp[o] = R / ws; tmp[o + 1] = G / ws; tmp[o + 2] = B / ws;
      }
    }

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const ci = (y * w + x) * 3;
        const lum = 0.299 * tmp[ci] + 0.587 * tmp[ci + 1] + 0.114 * tmp[ci + 2];
        let R = 0, G = 0, B = 0, ws = 0;

        for (let t = 0; t < n; t++) {
          const yy = clamp(y + t - r, 0, h - 1);
          const i = (yy * w + x) * 3;
          const l = 0.299 * tmp[i] + 0.587 * tmp[i + 1] + 0.114 * tmp[i + 2];
          let d = Math.round(l - lum);
          if (d < 0) d = -d;
          const wt = k[t] * lut[d > 255 ? 255 : d];
          R += tmp[i] * wt;
          G += tmp[i + 1] * wt;
          B += tmp[i + 2] * wt;
          ws += wt;
        }
        const o = (y * w + x) * 4;
        out[o] = R / ws; out[o + 1] = G / ws; out[o + 2] = B / ws; out[o + 3] = 255;
      }
    }
    return out;
  }

  function meanGradient(data, w, h) {
    let sum = 0, count = 0;
    for (let y = 0; y < h; y += 2) {
      for (let x = 0; x < w - 1; x += 2) {
        const i = (y * w + x) * 4;
        const j = i + 4;
        sum += Math.abs(data[i] - data[j]);
        count++;
      }
    }
    return count ? sum / count : 0;
  }

  /* 双线性采样 */
  function sampleBilinear(src, w, h, sx, sy) {
    const x0 = Math.floor(sx), y0 = Math.floor(sy);
    const fx = sx - x0, fy = sy - y0;
    const xa = clamp(x0, 0, w - 1), xb = clamp(x0 + 1, 0, w - 1);
    const ya = clamp(y0, 0, h - 1), yb = clamp(y0 + 1, 0, h - 1);
    const i00 = (ya * w + xa) * 4, i10 = (ya * w + xb) * 4;
    const i01 = (yb * w + xa) * 4, i11 = (yb * w + xb) * 4;
    const out = [0, 0, 0];
    for (let c = 0; c < 3; c++) {
      const top = src[i00 + c] * (1 - fx) + src[i10 + c] * fx;
      const bot = src[i01 + c] * (1 - fx) + src[i11 + c] * fx;
      out[c] = top * (1 - fy) + bot * fy;
    }
    return out;
  }

  /* ============================================================
     实验：合成皮肤测试图 + 两种滤波对比
     ============================================================ */

  const CMP = { radius: 3, sigmaR: 26 };
  let patch = null;

  function makeSkinPatch(size) {
    const c = document.createElement("canvas");
    c.width = c.height = size;
    const x = c.getContext("2d");

    const g = x.createRadialGradient(size * 0.42, size * 0.36, size * 0.05, size * 0.5, size * 0.5, size * 0.72);
    g.addColorStop(0, "#f3cdb4");
    g.addColorStop(1, "#d7a68b");
    x.fillStyle = g;
    x.fillRect(0, 0, size, size);

    for (let i = 0; i < 24; i++) {
      const px = Math.random() * size;
      const py = Math.random() * size;
      const rr = size * (0.04 + Math.random() * 0.08);
      const rg = x.createRadialGradient(px, py, 0, px, py, rr);
      rg.addColorStop(0, Math.random() < 0.5 ? "rgba(198,118,108,0.20)" : "rgba(255,228,208,0.22)");
      rg.addColorStop(1, "rgba(0,0,0,0)");
      x.fillStyle = rg;
      x.beginPath();
      x.arc(px, py, rr, 0, TAU);
      x.fill();
    }

    x.strokeStyle = "rgba(42,25,21,0.82)";
    x.lineWidth = 3.4;
    x.beginPath();
    x.moveTo(size * 0.01, size * 0.88);
    x.bezierCurveTo(size * 0.32, size * 0.64, size * 0.62, size * 0.54, size * 1.0, size * 0.24);
    x.stroke();

    x.strokeStyle = "rgba(42,25,21,0.55)";
    x.lineWidth = 1.2;
    for (let i = 1; i <= 4; i++) {
      x.beginPath();
      x.moveTo(size * 0.01, size * 0.88 - i * 7);
      x.bezierCurveTo(size * 0.32, size * 0.63 - i * 7, size * 0.62, size * 0.53 - i * 7, size * 1.0, size * 0.23 - i * 7);
      x.stroke();
    }

    for (let i = 0; i < 5; i++) {
      const px = size * (0.18 + Math.random() * 0.64);
      const py = size * (0.2 + Math.random() * 0.55);
      const rr = 7 + Math.random() * 7;
      const rg = x.createRadialGradient(px, py, 0, px, py, rr);
      rg.addColorStop(0, "rgba(176,86,78,0.55)");
      rg.addColorStop(1, "rgba(0,0,0,0)");
      x.fillStyle = rg;
      x.beginPath();
      x.arc(px, py, rr, 0, TAU);
      x.fill();
    }

    const img = x.getImageData(0, 0, size, size);
    const d = img.data;
    for (let i = 0; i < d.length; i += 4) {
      const n = (Math.random() - 0.5) * 18;
      d[i] = clamp(d[i] + n, 0, 255);
      d[i + 1] = clamp(d[i + 1] + n, 0, 255);
      d[i + 2] = clamp(d[i + 2] + n, 0, 255);
    }
    x.putImageData(img, 0, 0);

    return c;
  }

  let cmpTimer = null;
  function scheduleCompare() {
    clearTimeout(cmpTimer);
    cmpTimer = setTimeout(renderCompare, 60);
  }

  function renderCompare() {
    if (!patch) return;
    const w = patch.width;
    const h = patch.height;
    const src = patch.getContext("2d").getImageData(0, 0, w, h).data;

    const orig = $("cmpOrig"), gaussC = $("cmpGauss"), bilC = $("cmpBil");
    [orig, gaussC, bilC].forEach(cv => { cv.width = w; cv.height = h; });

    orig.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(src), w, h), 0, 0);
    const gauss = gaussianBlur(src, w, h, CMP.radius);
    gaussC.getContext("2d").putImageData(new ImageData(gauss, w, h), 0, 0);
    const bil = bilateral(src, w, h, CMP.radius, CMP.sigmaR);
    bilC.getContext("2d").putImageData(new ImageData(bil, w, h), 0, 0);

    const vOrig = meanGradient(src, w, h);
    const vGauss = meanGradient(gauss, w, h);
    const vBil = meanGradient(bil, w, h);
    const max = Math.max(vOrig, vGauss, vBil, 0.001);

    $("barOrig").style.width = (vOrig / max) * 100 + "%";
    $("barGauss").style.width = (vGauss / max) * 100 + "%";
    $("barBil").style.width = (vBil / max) * 100 + "%";
    $("valOrig").textContent = vOrig.toFixed(2);
    $("valGauss").textContent = vGauss.toFixed(2);
    $("valBil").textContent = vBil.toFixed(2);
  }

  /* ============================================================
     肤色掩膜
     ============================================================ */

  function boxBlurMask(m, w, h, r) {
    const tmp = new Float32Array(w * h);
    const out = new Float32Array(w * h);
    const win = 2 * r + 1;

    for (let y = 0; y < h; y++) {
      let sum = 0;
      for (let x = -r; x <= r; x++) sum += m[y * w + clamp(x, 0, w - 1)];
      for (let x = 0; x < w; x++) {
        tmp[y * w + x] = sum / win;
        sum += m[y * w + clamp(x + r + 1, 0, w - 1)] - m[y * w + clamp(x - r, 0, w - 1)];
      }
    }
    for (let x = 0; x < w; x++) {
      let sum = 0;
      for (let y = -r; y <= r; y++) sum += tmp[clamp(y, 0, h - 1) * w + x];
      for (let y = 0; y < h; y++) {
        out[y * w + x] = sum / win;
        sum += tmp[clamp(y + r + 1, 0, h - 1) * w + x] - tmp[clamp(y - r, 0, h - 1) * w + x];
      }
    }
    return out;
  }

  function buildMask(data, w, h) {
    const m = new Float32Array(w * h);
    for (let i = 0, p = 0; i < w * h; i++, p += 4) {
      const r = data[p], g = data[p + 1], b = data[p + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      const skin = y > 40 && cb >= 77 && cb <= 127 && cr >= 133 && cr <= 173 && r > g;
      m[i] = skin ? 1 : 0;
    }
    return boxBlurMask(m, w, h, 7);
  }

  function maskBox(mask, w, h, threshold) {
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (mask[y * w + x] > threshold) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
      }
    }
    if (x1 < 0) return { x0: 0, y0: 0, x1: w - 1, y1: h - 1 };
    return { x0, y0, x1, y1 };
  }

  /* ============================================================
     径向形变（瘦脸反变换）
     ============================================================ */

  function slimWarp(src, w, h, mask, cx, cy, R, k) {
    const out = new Uint8ClampedArray(src.length);
    const inv = 1 / Math.max(R, 1);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const o = idx * 4;
        const m = mask[idx];

        if (m < 0.01) {
          out[o] = src[o]; out[o + 1] = src[o + 1]; out[o + 2] = src[o + 2]; out[o + 3] = 255;
          continue;
        }

        const dx = (x - cx) * inv;
        const dy = (y - cy) * inv;
        const d = Math.sqrt(dx * dx + dy * dy);

        let sx = x, sy = y;
        if (d < 1) {
          const f = k * (1 - d) * (1 - d);
          sx = cx + (x - cx) * (1 + f);
          sy = cy + (y - cy) * (1 + f * 0.3);
        }
        const val = sampleBilinear(src, w, h, sx, sy);
        for (let c = 0; c < 3; c++) out[o + c] = src[o + c] * (1 - m) + val[c] * m;
        out[o + 3] = 255;
      }
    }
    return out;
  }

  /* 局部放大（大眼）：只在以眼睛关键点为中心的圆内缩放，边缘羽化 */
  function eyeWarp(src, w, h, eyes, k) {
    const out = new Uint8ClampedArray(src);
    if (k <= 0 || !eyes || !eyes.length) return out;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let bestW = 0, sx = x, sy = y;
        for (let e = 0; e < eyes.length; e++) {
          const eye = eyes[e];
          const dx = x - eye.cx, dy = y - eye.cy;
          const dist = Math.sqrt(dx * dx + dy * dy);
          const R = eye.r;
          if (dist >= R) continue;
          const dn = dist / R;
          const wgt = 0.5 * (1 + Math.cos(Math.PI * dn)); // 中心 1 → 边缘 0
          if (wgt > bestW) {
            bestW = wgt;
            const s = 1 - k * (1 - dn) * (1 - dn); // s < 1 → 向外采样 → 放大
            sx = eye.cx + dx * s;
            sy = eye.cy + dy * s;
          }
        }
        if (bestW <= 0) continue;
        const val = sampleBilinear(src, w, h, sx, sy);
        const o = (y * w + x) * 4;
        for (let c = 0; c < 3; c++) out[o + c] = src[o + c] * (1 - bestW) + val[c] * bestW;
      }
    }
    return out;
  }

  /* ============================================================
     程序化测试人像 + 关键点坐标（68 点模型的简化示意）
     ============================================================ */

  function makePortrait(W, H) {
    const c = document.createElement("canvas");
    c.width = W; c.height = H;
    const x = c.getContext("2d");
    const cx = W * 0.5;

    const bg = x.createLinearGradient(0, 0, W, H);
    bg.addColorStop(0, "#151d29"); bg.addColorStop(1, "#090c12");
    x.fillStyle = bg; x.fillRect(0, 0, W, H);

    const glow = x.createRadialGradient(cx, H * 0.32, 20, cx, H * 0.4, W * 0.72);
    glow.addColorStop(0, "rgba(124,92,255,0.20)"); glow.addColorStop(1, "rgba(0,0,0,0)");
    x.fillStyle = glow; x.fillRect(0, 0, W, H);

    x.fillStyle = "#1b2230";
    x.beginPath(); x.ellipse(cx, H * 1.04, W * 0.47, H * 0.3, 0, 0, TAU); x.fill();

    x.fillStyle = "#e3b092";
    x.fillRect(cx - 38, H * 0.7, 76, H * 0.22);

    x.fillStyle = "#241a1c";
    x.beginPath(); x.ellipse(cx, H * 0.44, W * 0.33, H * 0.36, 0, 0, TAU); x.fill();

    x.fillStyle = "#e6b697";
    x.beginPath(); x.ellipse(cx - W * 0.225, H * 0.5, 16, 27, 0, 0, TAU); x.fill();
    x.beginPath(); x.ellipse(cx + W * 0.225, H * 0.5, 16, 27, 0, 0, TAU); x.fill();

    const skin = x.createRadialGradient(cx - 20, H * 0.42, 20, cx, H * 0.48, W * 0.32);
    skin.addColorStop(0, "#f6d1b8"); skin.addColorStop(0.7, "#ecc1a5"); skin.addColorStop(1, "#d9a98d");
    x.fillStyle = skin;
    x.beginPath(); x.ellipse(cx, H * 0.47, W * 0.225, H * 0.26, 0, 0, TAU); x.fill();

    [[-0.13, 0.55], [0.13, 0.55]].forEach(([ox, oy]) => {
      const bl = x.createRadialGradient(cx + W * ox, H * oy, 2, cx + W * ox, H * oy, W * 0.1);
      bl.addColorStop(0, "rgba(214,120,110,0.22)"); bl.addColorStop(1, "rgba(0,0,0,0)");
      x.fillStyle = bl;
      x.beginPath(); x.arc(cx + W * ox, H * oy, W * 0.1, 0, TAU); x.fill();
    });

    const eyes = [cx - W * 0.085, cx + W * 0.085];
    const eyeY = H * 0.455;
    eyes.forEach(ex => {
      x.fillStyle = "#f8f5f2";
      x.beginPath(); x.ellipse(ex, eyeY, 25, 13, 0, 0, TAU); x.fill();
      x.fillStyle = "#6b4a3a";
      x.beginPath(); x.arc(ex, eyeY, 11, 0, TAU); x.fill();
      x.fillStyle = "#1b1310";
      x.beginPath(); x.arc(ex, eyeY, 5, 0, TAU); x.fill();
      x.fillStyle = "rgba(255,255,255,0.9)";
      x.beginPath(); x.arc(ex - 4, eyeY - 4, 2.4, 0, TAU); x.fill();
      x.strokeStyle = "#2b1a18"; x.lineWidth = 3.4;
      x.beginPath(); x.ellipse(ex, eyeY, 25, 13, 0, Math.PI, TAU); x.stroke();
    });

    x.strokeStyle = "rgba(58,36,30,0.85)"; x.lineWidth = 5;
    eyes.forEach(ex => {
      x.beginPath();
      x.moveTo(ex - 26, eyeY - 34);
      x.quadraticCurveTo(ex, eyeY - 48, ex + 26, eyeY - 32);
      x.stroke();
    });

    x.strokeStyle = "rgba(168,112,92,0.35)"; x.lineWidth = 3;
    x.beginPath();
    x.moveTo(cx, H * 0.47);
    x.quadraticCurveTo(cx + 7, H * 0.53, cx + 2, H * 0.56);
    x.stroke();
    x.fillStyle = "rgba(140,84,68,0.5)";
    x.beginPath(); x.ellipse(cx - 9, H * 0.565, 3, 2, 0, 0, TAU); x.fill();
    x.beginPath(); x.ellipse(cx + 9, H * 0.565, 3, 2, 0, 0, TAU); x.fill();

    x.fillStyle = "#c9747c";
    x.beginPath(); x.ellipse(cx, H * 0.6, 30, 11, 0, 0, TAU); x.fill();
    x.fillStyle = "#d98a90";
    x.beginPath(); x.ellipse(cx, H * 0.607, 22, 8, 0, 0, TAU); x.fill();
    x.strokeStyle = "rgba(120,54,60,0.6)"; x.lineWidth = 1.4;
    x.beginPath();
    x.moveTo(cx - 30, H * 0.597);
    x.quadraticCurveTo(cx, H * 0.6, cx + 30, H * 0.597);
    x.stroke();

    x.fillStyle = "#2a1d1f";
    x.beginPath();
    x.moveTo(cx - W * 0.24, H * 0.385);
    x.quadraticCurveTo(cx - W * 0.19, H * 0.2, cx, H * 0.235);
    x.quadraticCurveTo(cx + W * 0.19, H * 0.2, cx + W * 0.24, H * 0.385);
    x.quadraticCurveTo(cx + W * 0.12, H * 0.33, cx, H * 0.34);
    x.quadraticCurveTo(cx - W * 0.12, H * 0.33, cx - W * 0.24, H * 0.385);
    x.fill();

    const img = x.getImageData(0, 0, W, H);
    const d = img.data;
    for (let i = 0; i < d.length; i += 4) {
      const n = (Math.random() - 0.5) * 9;
      d[i] = clamp(d[i] + n, 0, 255);
      d[i + 1] = clamp(d[i + 1] + n, 0, 255);
      d[i + 2] = clamp(d[i + 2] + n, 0, 255);
    }
    x.putImageData(img, 0, 0);
    return c;
  }

  /* 关键点坐标（按宽高比例，可随画布缩放） */
  function portraitLandmarks(W, H) {
    const cx = W * 0.5;
    const eyeY = H * 0.455;
    const fcx = W * 0.5, fcy = H * 0.47, frx = W * 0.225, fry = H * 0.26;

    const quad = (p0, p1, p2, t) => {
      const u = 1 - t;
      return { x: u * u * p0.x + 2 * u * t * p1.x + t * t * p2.x,
               y: u * u * p0.y + 2 * u * t * p1.y + t * t * p2.y };
    };

    /* 下颌 / 脸轮廓：沿脸椭圆下半圈采样 */
    const jaw = [];
    const NJ = 17;
    for (let i = 0; i < NJ; i++) {
      const a = Math.PI + (Math.PI * i) / (NJ - 1); // 180° → 360°
      jaw.push({ x: fcx + frx * Math.cos(a), y: fcy + fry * Math.sin(a) });
    }

    /* 眉毛：先画左眉，再按中轴线镜像出右眉 */
    const brow = [];
    const lb = { outer: cx - W * 0.13, inner: cx - W * 0.03, peak: cx - W * 0.08 };
    const p0 = { x: lb.outer, y: eyeY - H * 0.062 };
    const p2 = { x: lb.inner, y: eyeY - H * 0.062 };
    const p1 = { x: lb.peak, y: eyeY - H * 0.084 };
    for (let i = 0; i < 5; i++) {
      const pt = quad(p0, p1, p2, i / 4);
      brow.push(pt);
      brow.push({ x: cx * 2 - pt.x, y: pt.y });
    }

    /* 眼睛轮廓 + 眼睛中心（供大眼使用） */
    const eye = [];
    const eyes = [];
    [cx - W * 0.085, cx + W * 0.085].forEach(ex => {
      eyes.push({ cx: ex, cy: eyeY, r: Math.max(W, H) * 0.085 });
      const rx = W * 0.048, ry = H * 0.021;
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * TAU;
        eye.push({ x: ex + rx * Math.cos(a), y: eyeY + ry * Math.sin(a) });
      }
    });

    /* 鼻子：鼻梁 + 鼻尖 + 鼻翼 */
    const nose = [
      { x: cx, y: H * 0.485 }, { x: cx, y: H * 0.51 }, { x: cx, y: H * 0.535 },
      { x: cx, y: H * 0.56 },
      { x: cx - W * 0.028, y: H * 0.55 }, { x: cx - W * 0.018, y: H * 0.562 },
      { x: cx + W * 0.018, y: H * 0.562 }, { x: cx + W * 0.028, y: H * 0.55 }
    ];

    /* 嘴巴轮廓 */
    const mouth = [];
    const mcx = cx, mcy = H * 0.60, mrx = W * 0.058, mry = H * 0.018;
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * TAU;
      mouth.push({ x: mcx + mrx * Math.cos(a), y: mcy + mry * Math.sin(a) });
    }

    return { jaw, brow, eye, nose, mouth, eyes };
  }

  /* ============================================================
     关键点可视化（实验一）
     ============================================================ */

  const LM_COLORS = { jaw: "#fbbf24", brow: "#34d399", eye: "#22d3ee", nose: "#f472b6", mouth: "#7c5cff" };
  const LM = { ctx: null, portrait: null, data: null, regions: new Set(["jaw", "brow", "eye", "nose", "mouth"]) };

  function drawLandmarks() {
    if (!LM.ctx) return;
    const cv = LM.ctx.canvas;
    LM.ctx.drawImage(LM.portrait, 0, 0);
    LM.ctx.lineWidth = 1.4;
    for (const key of ["jaw", "brow", "eye", "nose", "mouth"]) {
      if (!LM.regions.has(key)) continue;
      const pts = LM.data[key];
      const color = LM_COLORS[key];
      LM.ctx.strokeStyle = color;
      LM.ctx.globalAlpha = 0.85;
      LM.ctx.beginPath();
      pts.forEach((p, i) => (i ? LM.ctx.lineTo(p.x, p.y) : LM.ctx.moveTo(p.x, p.y)));
      if (key === "eye" || key === "mouth") LM.ctx.closePath();
      LM.ctx.stroke();
      LM.ctx.fillStyle = color;
      LM.ctx.globalAlpha = 1;
      pts.forEach(p => { LM.ctx.beginPath(); LM.ctx.arc(p.x, p.y, 2.6, 0, TAU); LM.ctx.fill(); });
    }
  }

  function initLandmarks() {
    const cv = $("lmCanvas");
    if (!cv) return;
    LM.ctx = cv.getContext("2d");
    LM.portrait = makePortrait(cv.width, cv.height);
    LM.data = portraitLandmarks(cv.width, cv.height);
    drawLandmarks();
    document.querySelectorAll(".lm-region").forEach(cb => {
      cb.addEventListener("change", () => {
        if (cb.checked) LM.regions.add(cb.value); else LM.regions.delete(cb.value);
        drawLandmarks();
      });
    });
  }

  /* ============================================================
     风格滤镜（像素级色彩映射 / 色彩分级）
     ============================================================ */

  function applyFilter(px, w, h, name, strength) {
    if (name === "none" || strength <= 0.5) return px;
    const k = strength / 100;
    const out = new Uint8ClampedArray(px);
    const ccx = w / 2, ccy = h / 2;
    const maxD = Math.sqrt(ccx * ccx + ccy * ccy);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        let r = px[i], g = px[i + 1], b = px[i + 2];
        let gray = 0.299 * r + 0.587 * g + 0.114 * b;

        if (name === "film") {
          r = clamp((r - 128) * 1.18 + 128, 0, 255);
          g = clamp((g - 128) * 1.18 + 128, 0, 255);
          b = clamp((b - 128) * 1.18 + 128, 0, 255);
          const u = gray / 255;
          r = clamp(r + (u - 0.5) * 36, 0, 255);
          g = clamp(g + (u - 0.5) * 8, 0, 255);
          b = clamp(b - (u - 0.5) * 30, 0, 255);
          r = clamp(r + (Math.random() - 0.5) * 14, 0, 255);
          g = clamp(g + (Math.random() - 0.5) * 14, 0, 255);
          b = clamp(b + (Math.random() - 0.5) * 14, 0, 255);
        } else if (name === "ccd") {
          r = clamp(r + 10, 0, 255); g = clamp(g + 3, 0, 255); b = clamp(b - 7, 0, 255);
          const gg = 0.299 * r + 0.587 * g + 0.114 * b;
          r = clamp(r * 0.85 + gg * 0.15, 0, 255);
          g = clamp(g * 0.85 + gg * 0.15, 0, 255);
          b = clamp(b * 0.85 + gg * 0.15, 0, 255);
          r = clamp((r - 128) * 1.06 + 128, 0, 255);
          g = clamp((g - 128) * 1.06 + 128, 0, 255);
          b = clamp((b - 128) * 1.06 + 128, 0, 255);
          r = clamp(r + (Math.random() - 0.5) * 16, 0, 255);
          g = clamp(g + (Math.random() - 0.5) * 16, 0, 255);
          b = clamp(b + (Math.random() - 0.5) * 16, 0, 255);
          const d = Math.sqrt((x - ccx) * (x - ccx) + (y - ccy) * (y - ccy)) / maxD;
          const v = clamp(1 - d * 0.55, 0.3, 1);
          r = r * v; g = g * v; b = b * v;
        } else if (name === "mono") {
          gray = clamp((gray - 128) * 1.1 + 128, 0, 255);
          r = g = b = gray;
        } else if (name === "japanese") {
          r = clamp((r - 128) * 0.92 + 128 + 14, 0, 255);
          g = clamp((g - 128) * 0.92 + 128 + 16, 0, 255);
          b = clamp((b - 128) * 0.92 + 128 + 22, 0, 255);
        } else if (name === "hk") {
          r = clamp((r - 128) * 1.22 + 128, 0, 255);
          g = clamp((g - 128) * 1.22 + 128, 0, 255);
          b = clamp((b - 128) * 1.22 + 128, 0, 255);
          const u = gray / 255;
          r = clamp(r + (1 - u) * 14, 0, 255);
          b = clamp(b - (1 - u) * 18, 0, 255);
          r = clamp(r + (Math.random() - 0.5) * 8, 0, 255);
          g = clamp(g + (Math.random() - 0.5) * 8, 0, 255);
          b = clamp(b + (Math.random() - 0.5) * 8, 0, 255);
        } else if (name === "cool") {
          r = clamp(r + 4, 0, 255);
          g = clamp(g + 10, 0, 255);
          b = clamp(b + 18, 0, 255);
          gray = 0.299 * r + 0.587 * g + 0.114 * b;
          r = clamp(r * 0.9 + gray * 0.1, 0, 255);
          g = clamp(g * 0.9 + gray * 0.1, 0, 255);
          b = clamp(b * 0.9 + gray * 0.1 + 6, 0, 255);
        }

        out[i] = px[i] * (1 - k) + r * k;
        out[i + 1] = px[i + 1] * (1 - k) + g * k;
        out[i + 2] = px[i + 2] * (1 - k) + b * k;
      }
    }

    /* CCD 色偏：红/蓝通道横向错位 */
    if (name === "ccd") {
      const shift = Math.max(1, Math.round(2 * k));
      const src = new Uint8ClampedArray(out);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const xl = clamp(x - shift, 0, w - 1);
          const xr = clamp(x + shift, 0, w - 1);
          const i = (y * w + x) * 4;
          out[i] = src[(y * w + xl) * 4];
          out[i + 2] = src[(y * w + xr) * 4 + 2];
        }
      }
    }
    return out;
  }

  /* ============================================================
     自拍实验室
     ============================================================ */

  const LAB = {
    base: null,
    origCanvas: null,
    lastResult: null,
    w: 0, h: 0,
    mask: null,
    cx: 0, cy: 0, R: 0,
    eyes: [],
    isTest: true,
    showMask: false,
    cmp: false,
    divider: 0,
    dragging: false,
    dragSticker: -1,
    divEls: null,
    params: {
      smooth: 40, whiten: 25, slim: 0, eye: 0, texture: 30,
      filter: "none", filterStrength: 80,
      makeup: "none", makeupIntensity: 70,
      hair: "none", hairColor: "#1a1410",
      outfit: "none"
    },
    stickers: [],
    selectedSticker: -1
  };

  let portrait = null;
  let labTimer = null;

  function loadBaseFromCanvas(canvas, isTest) {
    const w = canvas.width, h = canvas.height;
    const ctx = canvas.getContext("2d");
    const data = ctx.getImageData(0, 0, w, h);

    LAB.base = data;
    LAB.w = w; LAB.h = h;
    LAB.mask = buildMask(data.data, w, h);

    const box = maskBox(LAB.mask, w, h, 0.5);
    LAB.cx = (box.x0 + box.x1) / 2;
    LAB.cy = box.y0 + (box.y1 - box.y0) * 0.62;   // 下颌区域
    LAB.R = (box.y1 - box.y0) * 0.5;

    if (isTest) {
      LAB.eyes = portraitLandmarks(w, h).eyes;
      LAB.isTest = true;
    } else {
      const bw = box.x1 - box.x0, bh = box.y1 - box.y0;
      const ey = box.y0 + bh * 0.38;
      LAB.eyes = [
        { cx: box.x0 + bw * 0.34, cy: ey, r: Math.max(bw, bh) * 0.22 },
        { cx: box.x0 + bw * 0.66, cy: ey, r: Math.max(bw, bh) * 0.22 }
      ];
      LAB.isTest = false;
    }

    /* 原图离屏画布（用于对比 / 导出） */
    const orig = document.createElement("canvas");
    orig.width = w; orig.height = h;
    orig.getContext("2d").putImageData(data, 0, 0);
    LAB.origCanvas = orig;

    const cv = $("labCanvas");
    cv.width = w; cv.height = h;
    $("labInfo").textContent = w + " × " + h + (LAB.isTest ? "（测试人像 · 带关键点）" : "（自定义照片）");

    LAB.divider = Math.round(w / 2);
    LAB.stickers = [];
    LAB.selectedSticker = -1;
    LAB.lastResult = new ImageData(new Uint8ClampedArray(data.data), w, h);
    processLab();
  }

  /* 统一的人脸几何（测试人像用精确比例，自定义照片用眼睛 + 掩膜估算） */
  function faceGeom() {
    const w = LAB.w, h = LAB.h;
    if (LAB.isTest) {
      const cx = w * 0.5, eyeY = h * 0.455, fcy = h * 0.47;
      return {
        cx, eyeY, eyeDist: w * 0.17, eyes: LAB.eyes,
        browY: eyeY - h * 0.062,
        mouthY: h * 0.60, mouthW: w * 0.116, mouthH: h * 0.036,
        faceTop: fcy - h * 0.26, faceBottom: fcy + h * 0.26, faceW: w * 0.45,
        cheekL: { x: cx - w * 0.13, y: h * 0.55 },
        cheekR: { x: cx + w * 0.13, y: h * 0.55 },
        isTest: true
      };
    }
    const e = LAB.eyes;
    const cx = (e[0].cx + e[1].cx) / 2;
    const eyeY = (e[0].cy + e[1].cy) / 2;
    const eyeDist = Math.abs(e[1].cx - e[0].cx);
    return {
      cx, eyeY, eyeDist, eyes: e,
      browY: eyeY - eyeDist * 0.7,
      mouthY: eyeY + eyeDist * 2.0, mouthW: eyeDist * 1.4, mouthH: eyeDist * 0.4,
      faceTop: eyeY - eyeDist * 4.2, faceBottom: eyeY + eyeDist * 5.2, faceW: eyeDist * 2.2,
      cheekL: { x: cx - eyeDist * 0.8, y: eyeY + eyeDist * 1.2 },
      cheekR: { x: cx + eyeDist * 0.8, y: eyeY + eyeDist * 1.2 },
      isTest: false
    };
  }

  /* 五角星（用于面饰 / 贴纸点缀） */
  function drawStar(ctx, cx, cy, outer, inner, points) {
    ctx.beginPath();
    for (let i = 0; i < points * 2; i++) {
      const r = i % 2 === 0 ? outer : inner;
      const a = (i / (points * 2)) * TAU - Math.PI / 2;
      const px = cx + r * Math.cos(a), py = cy + r * Math.sin(a);
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
  }

  /* ---------- 妆容合成 ---------- */
  const MAKEUP = {
    none: null,
    nude: { // 伪素颜
      lip: { color: "#d98a90", alpha: 0.35, gloss: 0.25 },
      blush: { color: "#f5b5b0", alpha: 0.22 },
      shadow: { color: "#e8c8c0", alpha: 0.18 },
      liner: { color: "#2b1a18", alpha: 0.4 },
      brow: { color: "#3a2418", alpha: 0.25 }
    },
    light: { // 淡妆
      lip: { color: "#c9747c", alpha: 0.5, gloss: 0.3 },
      blush: { color: "#f2a6a0", alpha: 0.3 },
      shadow: { color: "#d9a8a0", alpha: 0.28 },
      liner: { color: "#2b1a18", alpha: 0.6 },
      brow: { color: "#3a2418", alpha: 0.35 }
    },
    y2k: { // 千禧辣妹
      lip: { color: "#e9358b", alpha: 0.7, gloss: 0.5 },
      blush: { color: "#ff6fae", alpha: 0.45 },
      shadow: { color: "#9b5cff", alpha: 0.5 },
      liner: { color: "#111111", alpha: 0.9, wing: true },
      brow: { color: "#2a1a14", alpha: 0.5 },
      gem: true
    },
    heavy: { // 浓妆
      lip: { color: "#7a1020", alpha: 0.8, gloss: 0.2 },
      blush: { color: "#b03a4a", alpha: 0.5 },
      shadow: { color: "#2a1a2a", alpha: 0.7 },
      liner: { color: "#000000", alpha: 1, wing: true },
      brow: { color: "#1a0f0a", alpha: 0.6 }
    }
  };

  function drawMakeup(ctx, g) {
    const m = MAKEUP[LAB.params.makeup];
    if (!m) return;
    const k = LAB.params.makeupIntensity / 100;
    if (k <= 0.01) return;
    ctx.save();

    /* 口红：multiply 让颜色吃进唇色 + 高光 */
    const lp = m.lip;
    ctx.globalAlpha = lp.alpha * k;
    ctx.globalCompositeOperation = "multiply";
    ctx.fillStyle = lp.color;
    ctx.beginPath(); ctx.ellipse(g.cx, g.mouthY, g.mouthW / 2, g.mouthH / 2, 0, 0, TAU); ctx.fill();
    ctx.globalCompositeOperation = "source-over";
    ctx.globalAlpha = lp.gloss * k;
    ctx.fillStyle = "rgba(255,255,255,0.65)";
    ctx.beginPath();
    ctx.ellipse(g.cx - g.mouthW * 0.15, g.mouthY - g.mouthH * 0.2, g.mouthW * 0.25, g.mouthH * 0.18, 0, 0, TAU);
    ctx.fill();

    /* 腮红：双侧径向渐变 */
    [g.cheekL, g.cheekR].forEach(c => {
      ctx.globalAlpha = m.blush.alpha * k;
      const rg = ctx.createRadialGradient(c.x, c.y, 2, c.x, c.y, g.eyeDist * 0.95);
      rg.addColorStop(0, m.blush.color); rg.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = rg;
      ctx.beginPath(); ctx.arc(c.x, c.y, g.eyeDist * 0.95, 0, TAU); ctx.fill();
    });

    /* 眼影 + 眼线：每只眼 */
    g.eyes.forEach(e => {
      ctx.globalAlpha = m.shadow.alpha * k;
      ctx.globalCompositeOperation = "multiply";
      const rg = ctx.createRadialGradient(e.cx, e.cy - g.eyeDist * 0.15, 2, e.cx, e.cy, g.eyeDist * 0.8);
      rg.addColorStop(0, m.shadow.color); rg.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = rg;
      ctx.beginPath();
      ctx.ellipse(e.cx, e.cy - g.eyeDist * 0.1, g.eyeDist * 0.62, g.eyeDist * 0.42, 0, 0, TAU);
      ctx.fill();
      ctx.globalCompositeOperation = "source-over";

      ctx.globalAlpha = m.liner.alpha * k;
      ctx.strokeStyle = m.liner.color; ctx.lineWidth = g.eyeDist * 0.06;
      ctx.beginPath();
      ctx.moveTo(e.cx - g.eyeDist * 0.55, e.cy - g.eyeDist * 0.05);
      ctx.quadraticCurveTo(e.cx, e.cy - g.eyeDist * 0.34, e.cx + g.eyeDist * 0.55, e.cy - g.eyeDist * 0.05);
      if (m.liner.wing) ctx.lineTo(e.cx + g.eyeDist * 0.82, e.cy - g.eyeDist * 0.24);
      ctx.stroke();
    });

    /* 眉毛染色 */
    ctx.globalAlpha = m.brow.alpha * k;
    ctx.globalCompositeOperation = "multiply";
    ctx.fillStyle = m.brow.color;
    [-1, 1].forEach(s => {
      ctx.beginPath();
      ctx.ellipse(g.cx + s * g.eyeDist * 0.5, g.browY, g.eyeDist * 0.5, g.eyeDist * 0.12, 0, 0, TAU);
      ctx.fill();
    });
    ctx.globalCompositeOperation = "source-over";

    /* 千禧辣妹：面贴水钻 */
    if (m.gem) {
      ctx.globalAlpha = 0.9 * k;
      [
        [g.cx - g.eyeDist * 0.7, g.browY + g.eyeDist * 0.25],
        [g.cx + g.eyeDist * 0.7, g.browY + g.eyeDist * 0.25],
        [g.cx, g.mouthY - g.eyeDist * 1.5]
      ].forEach(p => {
        ctx.fillStyle = "#ffe66b";
        drawStar(ctx, p[0], p[1], g.eyeDist * 0.2, g.eyeDist * 0.09, 5);
      });
    }
    ctx.restore();
  }

  /* ---------- 电子头发（矢量发型，零外部素材） ---------- */
  function hairCap(ctx, g, color, bangs) {
    const cx = g.cx, top = g.faceTop, fw = g.faceW, H = g.faceBottom - top;
    ctx.fillStyle = color;
    // 后发量：头顶到下颌以下
    ctx.beginPath();
    ctx.moveTo(cx - fw * 0.55, top - H * 0.05);
    ctx.bezierCurveTo(cx - fw * 0.98, top + H * 0.2, cx - fw * 0.92, g.faceBottom + H * 0.7, cx - fw * 0.5, g.faceBottom + H * 1.0);
    ctx.lineTo(cx + fw * 0.5, g.faceBottom + H * 1.0);
    ctx.bezierCurveTo(cx + fw * 0.92, g.faceBottom + H * 0.7, cx + fw * 0.98, top + H * 0.2, cx + fw * 0.55, top - H * 0.05);
    ctx.bezierCurveTo(cx, top - H * 0.42, cx, top - H * 0.42, cx - fw * 0.55, top - H * 0.05);
    ctx.fill();
    if (bangs) {
      ctx.beginPath();
      ctx.moveTo(cx - fw * 0.5, top - H * 0.06);
      ctx.bezierCurveTo(cx - fw * 0.28, top + H * 0.04, cx + fw * 0.28, top + H * 0.04, cx + fw * 0.5, top - H * 0.06);
      ctx.lineTo(cx + fw * 0.42, top + H * 0.14);
      ctx.bezierCurveTo(cx, top + H * 0.02, cx, top + H * 0.02, cx - fw * 0.42, top + H * 0.14);
      ctx.fill();
    }
  }

  function drawHair(ctx, g) {
    const style = LAB.params.hair;
    if (style === "none") return;
    const color = LAB.params.hairColor;
    const cx = g.cx, top = g.faceTop, fw = g.faceW;
    const H = g.faceBottom - top;
    ctx.save();
    if (style === "long" || style === "streak") {
      hairCap(ctx, g, color, true);
      // 两侧长直发
      [-1, 1].forEach(s => {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(cx + s * fw * 0.42, top + H * 0.1);
        ctx.bezierCurveTo(cx + s * fw * 0.7, top + H * 0.6, cx + s * fw * 0.62, g.faceBottom + H * 1.4, cx + s * fw * 0.4, g.faceBottom + H * 1.5);
        ctx.lineTo(cx + s * fw * 0.22, g.faceBottom + H * 1.5);
        ctx.bezierCurveTo(cx + s * fw * 0.4, top + H * 0.7, cx + s * fw * 0.35, top + H * 0.2, cx + s * fw * 0.3, top + H * 0.1);
        ctx.fill();
      });
      if (style === "streak") {
        const streaks = ["#ff4fa3", "#7c5cff", "#22d3ee"];
        streaks.forEach((col, i) => {
          [-1, 1].forEach(s => {
            ctx.fillStyle = col;
            ctx.globalAlpha = 0.7;
            ctx.beginPath();
            const ox = s * (fw * (0.3 + i * 0.07));
            ctx.moveTo(cx + ox - 3, top - H * 0.02);
            ctx.bezierCurveTo(cx + ox - s * 8, top + H * 0.5, cx + ox - s * 6, g.faceBottom + H * 1.2, cx + ox + 2, g.faceBottom + H * 1.4);
            ctx.lineTo(cx + ox + 7, g.faceBottom + H * 1.4);
            ctx.bezierCurveTo(cx + ox + s * 2, top + H * 0.5, cx + ox + s * 4, top - H * 0.02, cx + ox + 5, top - H * 0.02);
            ctx.fill();
          });
        });
        ctx.globalAlpha = 1;
      }
    } else if (style === "wave") {
      hairCap(ctx, g, color, true);
      [-1, 1].forEach(s => {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(cx + s * fw * 0.42, top + H * 0.1);
        for (let i = 0; i < 6; i++) {
          const yy = top + H * 0.1 + (i + 1) * (H * 0.42);
          const xx = cx + s * fw * (0.38 + 0.18 * (i % 2 === 0 ? 1 : -1));
          ctx.lineTo(xx, yy);
        }
        ctx.lineTo(cx + s * fw * 0.22, g.faceBottom + H * 1.5);
        ctx.bezierCurveTo(cx + s * fw * 0.4, top + H * 0.7, cx + s * fw * 0.35, top + H * 0.2, cx + s * fw * 0.3, top + H * 0.1);
        ctx.fill();
      });
    } else if (style === "bob") {
      hairCap(ctx, g, color, true);
      // 波波：长度到下巴，发尾内扣
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.ellipse(cx, g.faceBottom - H * 0.05, fw * 0.62, H * 0.5, 0, 0, TAU);
      ctx.fill();
    } else if (style === "twin") {
      hairCap(ctx, g, color, true);
      // 双马尾：两侧各一个发束 + 发圈
      [-1, 1].forEach(s => {
        const bx = cx + s * fw * 0.62, by = top + H * 0.45;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(bx, by);
        ctx.bezierCurveTo(bx + s * fw * 0.5, by + H * 0.4, bx + s * fw * 0.35, by + H * 1.3, bx, by + H * 1.5);
        ctx.bezierCurveTo(bx - s * fw * 0.35, by + H * 1.3, bx - s * fw * 0.5, by + H * 0.4, bx, by);
        ctx.fill();
        // 发圈
        ctx.fillStyle = "#f472b6";
        ctx.beginPath(); ctx.arc(bx, by + 2, g.eyeDist * 0.16, 0, TAU); ctx.fill();
      });
    }
    ctx.restore();
  }

  /* ---------- 穿搭叠层（颈肩区域） ---------- */
  function drawOutfit(ctx, g) {
    const t = LAB.params.outfit;
    if (t === "none") return;
    const cx = g.cx, neckY = g.faceBottom + (g.faceBottom - g.faceTop) * 0.12;
    const iw = g.eyeDist;
    ctx.save();
    if (t === "necklace") {
      ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = iw * 0.05;
      ctx.beginPath();
      ctx.moveTo(cx - iw * 1.3, neckY - iw * 0.2);
      ctx.quadraticCurveTo(cx, neckY + iw * 0.5, cx + iw * 1.3, neckY - iw * 0.2);
      ctx.stroke();
      // 吊坠
      ctx.fillStyle = "#7c5cff";
      ctx.beginPath(); ctx.arc(cx, neckY + iw * 0.42, iw * 0.14, 0, TAU); ctx.fill();
      ctx.fillStyle = "#fbbf24";
      drawStar(ctx, cx, neckY + iw * 0.42, iw * 0.1, iw * 0.045, 5);
    } else if (t === "scarf") {
      ctx.fillStyle = "#22d3ee";
      ctx.globalAlpha = 0.9;
      ctx.beginPath();
      ctx.moveTo(cx - iw * 1.4, neckY - iw * 0.3);
      ctx.lineTo(cx + iw * 1.4, neckY - iw * 0.3);
      ctx.lineTo(cx + iw * 0.5, neckY + iw * 1.4);
      ctx.lineTo(cx - iw * 0.5, neckY + iw * 1.4);
      ctx.closePath(); ctx.fill();
      ctx.globalAlpha = 0.4;
      ctx.fillStyle = "#ffffff";
      ctx.beginPath(); ctx.arc(cx, neckY + iw * 0.2, iw * 0.12, 0, TAU); ctx.fill();
      ctx.globalAlpha = 1;
    } else if (t === "blazer") {
      ctx.fillStyle = "#1f2540";
      // 左右翻领
      ctx.beginPath();
      ctx.moveTo(cx - iw * 1.6, neckY + iw * 0.2);
      ctx.lineTo(cx - iw * 0.2, neckY - iw * 0.35);
      ctx.lineTo(cx - iw * 0.55, neckY + iw * 1.6);
      ctx.closePath(); ctx.fill();
      ctx.beginPath();
      ctx.moveTo(cx + iw * 1.6, neckY + iw * 0.2);
      ctx.lineTo(cx + iw * 0.2, neckY - iw * 0.35);
      ctx.lineTo(cx + iw * 0.55, neckY + iw * 1.6);
      ctx.closePath(); ctx.fill();
      // 领口白边
      ctx.fillStyle = "#eef0f6";
      ctx.beginPath();
      ctx.moveTo(cx - iw * 0.2, neckY - iw * 0.35);
      ctx.lineTo(cx, neckY - iw * 0.1);
      ctx.lineTo(cx + iw * 0.2, neckY - iw * 0.35);
      ctx.closePath(); ctx.fill();
    } else if (t === "bow") {
      const bx = cx, by = neckY + iw * 0.15;
      ctx.fillStyle = "#f472b6";
      // 左环
      ctx.beginPath();
      ctx.ellipse(bx - iw * 0.35, by, iw * 0.32, iw * 0.2, 0, 0, TAU); ctx.fill();
      // 右环
      ctx.beginPath();
      ctx.ellipse(bx + iw * 0.35, by, iw * 0.32, iw * 0.2, 0, 0, TAU); ctx.fill();
      // 结
      ctx.fillStyle = "#c0392b";
      ctx.beginPath(); ctx.arc(bx, by, iw * 0.12, 0, TAU); ctx.fill();
    }
    ctx.restore();
  }

  /* ---------- 贴纸 ---------- */
  const STICKERS = [
    { emoji: "👓", scale: 1.15 }, { emoji: "😺", scale: 1.0 }, { emoji: "🌸", scale: 1.0 },
    { emoji: "⭐", scale: 0.9 }, { emoji: "💖", scale: 1.0 }, { emoji: "🎀", scale: 1.0 },
    { emoji: "✨", scale: 1.0 }, { emoji: "👑", scale: 1.15 }, { emoji: "🦋", scale: 1.0 },
    { emoji: "❤️", scale: 0.9 }
  ];

  function paintStickers(ctx) {
    const base = Math.max(LAB.w, LAB.h) * 0.11;
    LAB.stickers.forEach((s, idx) => {
      const size = base * s.scale;
      ctx.font = size + "px serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(s.emoji, s.x, s.y);
      if (idx === LAB.selectedSticker) {
        ctx.strokeStyle = "rgba(34,211,238,0.9)";
        ctx.setLineDash([6, 5]);
        ctx.lineWidth = 2;
        ctx.strokeRect(s.x - size * 0.6, s.y - size * 0.6, size * 1.2, size * 1.2);
        ctx.setLineDash([]);
      }
    });
  }

  function stickerRadius() { return Math.max(LAB.w, LAB.h) * 0.07; }

  function hitSticker(x, y) {
    const r = stickerRadius();
    for (let i = LAB.stickers.length - 1; i >= 0; i--) {
      const s = LAB.stickers[i];
      if (Math.hypot(x - s.x, y - s.y) < r) return i;
    }
    return -1;
  }

  /* 把「像素结果 + 妆容 + 头发 + 穿搭 + 贴纸」合到一张画布（导出用） */
  function composeImage() {
    const c = document.createElement("canvas");
    c.width = LAB.w; c.height = LAB.h;
    const x = c.getContext("2d");
    if (LAB.showMask) {
      const off = document.createElement("canvas");
      off.width = LAB.w; off.height = LAB.h;
      const octx = off.getContext("2d");
      octx.putImageData(LAB.base, 0, 0);
      const ov = octx.createImageData(LAB.w, LAB.h);
      for (let i = 0; i < LAB.w * LAB.h; i++) {
        const p = i * 4;
        ov.data[p] = 244; ov.data[p + 1] = 114; ov.data[p + 2] = 182;
        ov.data[p + 3] = LAB.mask[i] * 165;
      }
      octx.putImageData(ov, 0, 0);
      x.drawImage(off, 0, 0);
    } else {
      x.putImageData(LAB.lastResult, 0, 0);
      drawHair(x, faceGeom());
      drawMakeup(x, faceGeom());
      drawOutfit(x, faceGeom());
    }
    paintStickers(x);
    return c;
  }

  function renderLab() {
    if (!LAB.lastResult) return;
    const ctx = $("labCanvas").getContext("2d");
    ctx.putImageData(LAB.lastResult, 0, 0);

    const g = faceGeom();
    if (LAB.cmp && !LAB.showMask && LAB.origCanvas) {
      // 左半：原图
      ctx.save();
      ctx.beginPath(); ctx.rect(0, 0, LAB.divider, LAB.h); ctx.clip();
      ctx.drawImage(LAB.origCanvas, 0, 0);
      ctx.restore();
      // 右半：美颜后 + 叠层（妆容/头发/穿搭/贴纸）
      ctx.save();
      ctx.beginPath(); ctx.rect(LAB.divider, 0, LAB.w - LAB.divider, LAB.h); ctx.clip();
      drawHair(ctx, g); drawMakeup(ctx, g); drawOutfit(ctx, g); paintStickers(ctx);
      ctx.restore();
    } else if (!LAB.showMask) {
      drawHair(ctx, g); drawMakeup(ctx, g); drawOutfit(ctx, g); paintStickers(ctx);
    }
    setDividerVisible(LAB.cmp && !LAB.showMask);
    updateDividerPos();
  }

  function processLab() {
    if (!LAB.base) return;
    const t0 = performance.now();
    const w = LAB.w, h = LAB.h, mask = LAB.mask;
    const { smooth, whiten, slim, eye, texture, filter, filterStrength } = LAB.params;
    const ctx = $("labCanvas").getContext("2d");

    /* 掩膜视图 */
    if (LAB.showMask) {
      ctx.putImageData(LAB.base, 0, 0);
      const off = document.createElement("canvas");
      off.width = w; off.height = h;
      const octx = off.getContext("2d");
      const ov = octx.createImageData(w, h);
      for (let i = 0; i < w * h; i++) {
        const p = i * 4;
        ov.data[p] = 244; ov.data[p + 1] = 114; ov.data[p + 2] = 182;
        ov.data[p + 3] = mask[i] * 165;
      }
      octx.putImageData(ov, 0, 0);
      ctx.drawImage(off, 0, 0);
      setDividerVisible(false);
      $("labTime").textContent = "掩膜视图";
      return;
    }

    let px = new Uint8ClampedArray(LAB.base.data);

    /* 1. 瘦脸（径向反变换） */
    if (slim > 0.5) {
      px = slimWarp(px, w, h, mask, LAB.cx, LAB.cy, LAB.R, (slim / 100) * 0.45);
    }

    /* 2. 保边磨皮 */
    if (smooth > 0.5) {
      const r = 1 + Math.round((smooth / 100) * 3);
      const sigmaR = 12 + smooth * 0.28;
      const bil = bilateral(px, w, h, r, sigmaR);
      const t = (smooth / 100) * 0.9;
      for (let i = 0; i < px.length; i += 4) {
        px[i] = px[i] * (1 - t) + bil[i] * t;
        px[i + 1] = px[i + 1] * (1 - t) + bil[i + 1] * t;
        px[i + 2] = px[i + 2] * (1 - t) + bil[i + 2] * t;
      }
      /* 高频回贴：把原图微纹理按比例加回，避免塑料脸 */
      if (texture > 0.5) {
        const low = gaussianBlur(LAB.base.data, w, h, 2);
        const alpha = (texture / 100) * 0.5;
        for (let i = 0; i < px.length; i += 4) {
          px[i] = clamp(px[i] + alpha * (LAB.base.data[i] - low[i]), 0, 255);
          px[i + 1] = clamp(px[i + 1] + alpha * (LAB.base.data[i + 1] - low[i + 1]), 0, 255);
          px[i + 2] = clamp(px[i + 2] + alpha * (LAB.base.data[i + 2] - low[i + 2]), 0, 255);
        }
      }
    }

    /* 3. 掩膜内美白 */
    if (whiten > 0.5) {
      const a = whiten / 100;
      for (let i = 0, p = 0; i < w * h; i++, p += 4) {
        const m = mask[i] * a;
        if (m < 0.01) continue;
        px[p] = px[p] + (255 - px[p]) * 0.5 * m;
        px[p + 1] = px[p + 1] + (246 - px[p + 1]) * 0.45 * m;
        px[p + 2] = px[p + 2] + (242 - px[p + 2]) * 0.4 * m;
      }
    }

    /* 4. 大眼（关键点局部放大） */
    if (eye > 0.5) {
      px = eyeWarp(px, w, h, LAB.eyes, (eye / 100) * 0.35);
    }

    /* 5. 风格滤镜（像素级色彩映射） */
    if (filter !== "none" && filterStrength > 0.5) {
      px = applyFilter(px, w, h, filter, filterStrength);
    }

    LAB.lastResult = new ImageData(px, w, h);
    renderLab();
    $("labTime").textContent = Math.round(performance.now() - t0) + " ms";
  }

  function scheduleLab() {
    clearTimeout(labTimer);
    labTimer = setTimeout(processLab, 90);
  }

  /* 前后对比分割线 DOM */
  function buildDivider() {
    const box = document.querySelector("#lab .canvas-box");
    if (!box) return;
    const line = document.createElement("div"); line.className = "divider-line";
    const handle = document.createElement("div"); handle.className = "divider-handle"; handle.textContent = "⇔";
    const labL = document.createElement("div"); labL.className = "divider-label left"; labL.textContent = "原图";
    const labR = document.createElement("div"); labR.className = "divider-label right"; labR.textContent = "美颜后";
    box.append(line, handle, labL, labR);
    LAB.divEls = { line, handle, left: labL, right: labR };
    setDividerVisible(false);
  }
  function setDividerVisible(v) {
    if (!LAB.divEls) return;
    const d = v ? "block" : "none";
    ["line", "handle", "left", "right"].forEach(k => { LAB.divEls[k].style.display = d; });
  }
  function updateDividerPos() {
    if (!LAB.divEls || LAB.w <= 0) return;
    const pct = (LAB.divider / LAB.w) * 100 + "%";
    LAB.divEls.line.style.left = pct;
    LAB.divEls.handle.style.left = pct;
  }

  /* 画布指针坐标 → 像素坐标（与显示缩放解耦） */
  function clientToCanvas(e) {
    const cv = $("labCanvas");
    const rect = cv.getBoundingClientRect();
    return {
      x: clamp(((e.clientX - rect.left) / rect.width) * LAB.w, 0, LAB.w),
      y: clamp(((e.clientY - rect.top) / rect.height) * LAB.h, 0, LAB.h)
    };
  }

  function bindDivider() {
    const cv = $("labCanvas");
    if (!cv) return;
    const move = e => {
      const p = clientToCanvas(e);
      if (LAB.dragging) {
        LAB.divider = p.x;
        renderLab();
      } else if (LAB.dragSticker >= 0) {
        const s = LAB.stickers[LAB.dragSticker];
        if (s) { s.x = p.x; s.y = p.y; renderLab(); }
      }
    };
    cv.addEventListener("pointerdown", e => {
      if (LAB.cmp && !LAB.showMask) {
        LAB.dragging = true;
        try { cv.setPointerCapture(e.pointerId); } catch (_) {}
        move(e); return;
      }
      const p = clientToCanvas(e);
      const hit = hitSticker(p.x, p.y);
      LAB.selectedSticker = hit;
      if (hit >= 0) {
        LAB.dragSticker = hit;
        try { cv.setPointerCapture(e.pointerId); } catch (_) {}
      }
      renderLab();
    });
    cv.addEventListener("pointermove", e => { if (LAB.dragging || LAB.dragSticker >= 0) move(e); });
    const stop = () => { LAB.dragging = false; LAB.dragSticker = -1; };
    cv.addEventListener("pointerup", stop);
    cv.addEventListener("pointercancel", stop);
  }

  /* 导出对比图 */
  function exportCompare() {
    if (!LAB.lastResult || !LAB.origCanvas) return;
    const w = LAB.w, h = LAB.h;
    const pad = 24, gap = 16, labelH = 28;
    const cw = w * 2 + gap + pad * 2, ch = h + pad * 2 + labelH;
    const cv = document.createElement("canvas");
    cv.width = cw; cv.height = ch;
    const x = cv.getContext("2d");
    x.fillStyle = "#0b0d13"; x.fillRect(0, 0, cw, ch);
    x.fillStyle = "#9096a8"; x.font = "13px ui-monospace, monospace";
    x.fillText("原图", pad, pad + 12);
    x.fillText("美颜后", pad + w + gap, pad + 12);
    x.drawImage(LAB.origCanvas, pad, pad + labelH, w, h);
    x.drawImage(composeImage(), pad + w + gap, pad + labelH, w, h);

    const a = document.createElement("a");
    a.download = "beauty-compare.png";
    a.href = cv.toDataURL("image/png");
    document.body.appendChild(a); a.click(); a.remove();
  }

  /* ============================================================
     UI
     ============================================================ */

  function bindNav() {
    const navToggle = $("navToggle");
    const navLinks = $("navLinks");
    if (!navToggle || !navLinks) return;
    navToggle.addEventListener("click", () => {
      const open = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(open));
    });
    navLinks.querySelectorAll("a").forEach(a =>
      a.addEventListener("click", () => {
        navLinks.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      })
    );
  }

  /* 通用 chip 选择器：同一组内互斥，选中高亮 */
  function bindChips(rowId, attr, onChange) {
    const row = document.getElementById(rowId);
    if (!row) return;
    const btns = row.querySelectorAll(".chip");
    btns.forEach(b => {
      b.addEventListener("click", () => {
        btns.forEach(x => x.classList.remove("active"));
        b.classList.add("active");
        const val = b.getAttribute("data-" + attr);
        if (onChange) onChange(val, b);
      });
    });
  }

  function bindUI() {
    $("cmpRadius").addEventListener("input", e => {
      CMP.radius = Number(e.target.value);
      $("cmpRadiusOut").textContent = CMP.radius;
      scheduleCompare();
    });
    $("cmpSigma").addEventListener("input", e => {
      CMP.sigmaR = Number(e.target.value);
      $("cmpSigmaOut").textContent = CMP.sigmaR;
      scheduleCompare();
    });

    const bindRange = (id, key, recompute) => {
      $(id).addEventListener("input", e => {
        LAB.params[key] = Number(e.target.value);
        $(id + "Out").textContent = LAB.params[key];
        if (recompute) scheduleLab(); else renderLab();
      });
    };
    bindRange("smooth", "smooth", true);
    bindRange("whiten", "whiten", true);
    bindRange("slim", "slim", true);
    bindRange("eye", "eye", true);
    bindRange("texture", "texture", true);
    bindRange("filterStrength", "filterStrength", true);
    bindRange("makeupIntensity", "makeupIntensity", false);

    $("maskToggle").addEventListener("change", e => {
      LAB.showMask = e.target.checked;
      processLab();
    });
    $("cmpToggle").addEventListener("change", e => {
      LAB.cmp = e.target.checked;
      renderLab();
    });
    $("exportBtn").addEventListener("click", exportCompare);

    /* 风格滤镜 / 妆容 / 发型 / 穿搭 */
    bindChips("filterRow", "filter", v => { LAB.params.filter = v; scheduleLab(); });
    bindChips("makeupRow", "makeup", v => { LAB.params.makeup = v; renderLab(); });
    bindChips("hairRow", "hair", v => { LAB.params.hair = v; renderLab(); });
    bindChips("outfitRow", "outfit", v => { LAB.params.outfit = v; renderLab(); });

    /* 发色色板 */
    const swatches = document.getElementById("hairColorRow");
    if (swatches) {
      swatches.querySelectorAll(".swatch").forEach(sw => {
        sw.addEventListener("click", () => {
          swatches.querySelectorAll(".swatch").forEach(s => s.classList.remove("active"));
          sw.classList.add("active");
          LAB.params.hairColor = sw.getAttribute("data-color") || "#1a1410";
          renderLab();
        });
      });
    }

    /* 贴纸：点击 palette 里的按钮 → 在画布中心放一张 */
    const pal = document.getElementById("stickerPal");
    if (pal) {
      pal.querySelectorAll(".sticker-btn").forEach(b => {
        b.addEventListener("click", () => {
          const emoji = b.getAttribute("data-emoji");
          const scale = Number(b.getAttribute("data-scale")) || 1;
          LAB.stickers.push({ emoji, scale, x: LAB.w / 2, y: LAB.h / 2 });
          LAB.selectedSticker = LAB.stickers.length - 1;
          renderLab();
        });
      });
    }
    const clearSt = $("stickerClear");
    if (clearSt) clearSt.addEventListener("click", () => { LAB.stickers = []; LAB.selectedSticker = -1; renderLab(); });
    const removeSt = $("stickerRemove");
    if (removeSt) removeSt.addEventListener("click", () => {
      if (LAB.selectedSticker >= 0) {
        LAB.stickers.splice(LAB.selectedSticker, 1);
        LAB.selectedSticker = -1;
        renderLab();
      }
    });

    $("photoInput").addEventListener("change", e => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        const scale = Math.min(1, 560 / Math.max(img.width, img.height));
        const w = Math.max(1, Math.round(img.width * scale));
        const h = Math.max(1, Math.round(img.height * scale));
        const tmp = document.createElement("canvas");
        tmp.width = w; tmp.height = h;
        tmp.getContext("2d").drawImage(img, 0, 0, w, h);
        URL.revokeObjectURL(url);
        loadBaseFromCanvas(tmp, false);
      };
      img.onerror = () => URL.revokeObjectURL(url);
      img.src = url;
    });

    $("labReset").addEventListener("click", () => {
      if (!portrait) portrait = makePortrait(520, 620);
      loadBaseFromCanvas(portrait, true);
    });
  }

  function init() {
    patch = makeSkinPatch(360);
    renderCompare();

    portrait = makePortrait(520, 620);
    loadBaseFromCanvas(portrait, true);

    initLandmarks();
    buildDivider();
    bindUI();
    bindDivider();
    bindNav();
    $("year").textContent = new Date().getFullYear();

    const io = new IntersectionObserver(
      entries => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            entry.target.classList.add("in-view");
            io.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.1, rootMargin: "0px 0px -6% 0px" }
    );
    document.querySelectorAll(".reveal").forEach(el => io.observe(el));
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
