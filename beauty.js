/* ============================================================
   AI 美颜实验室 · 作业 03（第一期）
   原生 Canvas 实现：高斯模糊 / 双边滤波 / 肤色掩膜 / 美白 / 径向形变
   ============================================================ */
(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const TAU = Math.PI * 2;

  /* ============================================================
     基础图像算法
     ============================================================ */

  /* 一维高斯核（用于可分离滤波） */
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

  /* 可分离高斯模糊：先横后纵 */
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

  /* 双边滤波（可分离近似）：空间权重 × 值域权重 */
  function bilateral(src, w, h, r, sigmaR) {
    const k = gaussKernel(r);
    const n = k.length;
    const tmp = new Float32Array(w * h * 3);
    const out = new Uint8ClampedArray(w * h * 4);

    /* 值域权重查表，避免在百万级循环里反复调用 exp */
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

  /* 全图平均灰度梯度：衡量细节 / 边缘保留程度 */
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

  /* ============================================================
     实验一：合成皮肤测试图 + 两种滤波对比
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

    /* 低频色斑 */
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

    /* 模拟发丝：几条清晰的深色边缘，用来检验“保边” */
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

    /* 痘印 */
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

    /* 逐像素噪点：模拟毛孔与传感器噪声 */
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
    [orig, gaussC, bilC].forEach(cv => {
      cv.width = w;
      cv.height = h;
    });

    const oCtx = orig.getContext("2d");
    oCtx.putImageData(new ImageData(new Uint8ClampedArray(src), w, h), 0, 0);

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
          out[o] = src[o];
          out[o + 1] = src[o + 1];
          out[o + 2] = src[o + 2];
          out[o + 3] = 255;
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

        const x0 = Math.floor(sx), y0 = Math.floor(sy);
        const fx = sx - x0, fy = sy - y0;
        const xa = clamp(x0, 0, w - 1), xb = clamp(x0 + 1, 0, w - 1);
        const ya = clamp(y0, 0, h - 1), yb = clamp(y0 + 1, 0, h - 1);
        const i00 = (ya * w + xa) * 4, i10 = (ya * w + xb) * 4;
        const i01 = (yb * w + xa) * 4, i11 = (yb * w + xb) * 4;

        for (let c = 0; c < 3; c++) {
          const top = src[i00 + c] * (1 - fx) + src[i10 + c] * fx;
          const bot = src[i01 + c] * (1 - fx) + src[i11 + c] * fx;
          const val = top * (1 - fy) + bot * fy;
          out[o + c] = src[o + c] * (1 - m) + val * m;
        }
        out[o + 3] = 255;
      }
    }
    return out;
  }

  /* ============================================================
     程序化测试人像
     ============================================================ */

  function makePortrait(W, H) {
    const c = document.createElement("canvas");
    c.width = W;
    c.height = H;
    const x = c.getContext("2d");
    const cx = W * 0.5;

    const bg = x.createLinearGradient(0, 0, W, H);
    bg.addColorStop(0, "#151d29");
    bg.addColorStop(1, "#090c12");
    x.fillStyle = bg;
    x.fillRect(0, 0, W, H);

    const glow = x.createRadialGradient(cx, H * 0.32, 20, cx, H * 0.4, W * 0.72);
    glow.addColorStop(0, "rgba(124,92,255,0.20)");
    glow.addColorStop(1, "rgba(0,0,0,0)");
    x.fillStyle = glow;
    x.fillRect(0, 0, W, H);

    /* 肩膀 */
    x.fillStyle = "#1b2230";
    x.beginPath();
    x.ellipse(cx, H * 1.04, W * 0.47, H * 0.3, 0, 0, TAU);
    x.fill();

    /* 脖子 */
    x.fillStyle = "#e3b092";
    x.fillRect(cx - 38, H * 0.7, 76, H * 0.22);

    /* 后层头发 */
    x.fillStyle = "#241a1c";
    x.beginPath();
    x.ellipse(cx, H * 0.44, W * 0.33, H * 0.36, 0, 0, TAU);
    x.fill();

    /* 耳朵 */
    x.fillStyle = "#e6b697";
    x.beginPath(); x.ellipse(cx - W * 0.225, H * 0.5, 16, 27, 0, 0, TAU); x.fill();
    x.beginPath(); x.ellipse(cx + W * 0.225, H * 0.5, 16, 27, 0, 0, TAU); x.fill();

    /* 脸 */
    const skin = x.createRadialGradient(cx - 20, H * 0.42, 20, cx, H * 0.48, W * 0.32);
    skin.addColorStop(0, "#f6d1b8");
    skin.addColorStop(0.7, "#ecc1a5");
    skin.addColorStop(1, "#d9a98d");
    x.fillStyle = skin;
    x.beginPath();
    x.ellipse(cx, H * 0.47, W * 0.225, H * 0.26, 0, 0, TAU);
    x.fill();

    /* 脸颊腮红 */
    [[-0.13, 0.55], [0.13, 0.55]].forEach(([ox, oy]) => {
      const bl = x.createRadialGradient(cx + W * ox, H * oy, 2, cx + W * ox, H * oy, W * 0.1);
      bl.addColorStop(0, "rgba(214,120,110,0.22)");
      bl.addColorStop(1, "rgba(0,0,0,0)");
      x.fillStyle = bl;
      x.beginPath();
      x.arc(cx + W * ox, H * oy, W * 0.1, 0, TAU);
      x.fill();
    });

    /* 眼睛 */
    const eyes = [cx - W * 0.085, cx + W * 0.085];
    const eyeY = H * 0.455;
    eyes.forEach(ex => {
      x.fillStyle = "#f8f5f2";
      x.beginPath();
      x.ellipse(ex, eyeY, 25, 13, 0, 0, TAU);
      x.fill();

      x.fillStyle = "#6b4a3a";
      x.beginPath();
      x.arc(ex, eyeY, 11, 0, TAU);
      x.fill();

      x.fillStyle = "#1b1310";
      x.beginPath();
      x.arc(ex, eyeY, 5, 0, TAU);
      x.fill();

      x.fillStyle = "rgba(255,255,255,0.9)";
      x.beginPath();
      x.arc(ex - 4, eyeY - 4, 2.4, 0, TAU);
      x.fill();

      x.strokeStyle = "#2b1a18";
      x.lineWidth = 3.4;
      x.beginPath();
      x.ellipse(ex, eyeY, 25, 13, 0, Math.PI, TAU);
      x.stroke();
    });

    /* 眉毛 */
    x.strokeStyle = "rgba(58,36,30,0.85)";
    x.lineWidth = 5;
    eyes.forEach(ex => {
      x.beginPath();
      x.moveTo(ex - 26, eyeY - 34);
      x.quadraticCurveTo(ex, eyeY - 48, ex + 26, eyeY - 32);
      x.stroke();
    });

    /* 鼻子 */
    x.strokeStyle = "rgba(168,112,92,0.35)";
    x.lineWidth = 3;
    x.beginPath();
    x.moveTo(cx, H * 0.47);
    x.quadraticCurveTo(cx + 7, H * 0.53, cx + 2, H * 0.56);
    x.stroke();

    x.fillStyle = "rgba(140,84,68,0.5)";
    x.beginPath(); x.ellipse(cx - 9, H * 0.565, 3, 2, 0, 0, TAU); x.fill();
    x.beginPath(); x.ellipse(cx + 9, H * 0.565, 3, 2, 0, 0, TAU); x.fill();

    /* 嘴唇 */
    x.fillStyle = "#c9747c";
    x.beginPath();
    x.ellipse(cx, H * 0.6, 30, 11, 0, 0, TAU);
    x.fill();

    x.fillStyle = "#d98a90";
    x.beginPath();
    x.ellipse(cx, H * 0.607, 22, 8, 0, 0, TAU);
    x.fill();

    x.strokeStyle = "rgba(120,54,60,0.6)";
    x.lineWidth = 1.4;
    x.beginPath();
    x.moveTo(cx - 30, H * 0.597);
    x.quadraticCurveTo(cx, H * 0.6, cx + 30, H * 0.597);
    x.stroke();

    /* 头发刘海 */
    x.fillStyle = "#2a1d1f";
    x.beginPath();
    x.moveTo(cx - W * 0.24, H * 0.385);
    x.quadraticCurveTo(cx - W * 0.19, H * 0.2, cx, H * 0.235);
    x.quadraticCurveTo(cx + W * 0.19, H * 0.2, cx + W * 0.24, H * 0.385);
    x.quadraticCurveTo(cx + W * 0.12, H * 0.33, cx, H * 0.34);
    x.quadraticCurveTo(cx - W * 0.12, H * 0.33, cx - W * 0.24, H * 0.385);
    x.fill();

    /* 皮肤噪点 */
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

  /* ============================================================
     实验二：自拍实验室
     ============================================================ */

  const LAB = {
    base: null,
    w: 0,
    h: 0,
    mask: null,
    cx: 0,
    cy: 0,
    R: 0,
    showMask: false,
    params: { smooth: 40, whiten: 25, slim: 0 }
  };

  let portrait = null;
  let labTimer = null;

  function loadBaseFromCanvas(canvas) {
    const w = canvas.width;
    const h = canvas.height;
    const ctx = canvas.getContext("2d");
    const data = ctx.getImageData(0, 0, w, h);

    LAB.base = data;
    LAB.w = w;
    LAB.h = h;
    LAB.mask = buildMask(data.data, w, h);

    const box = maskBox(LAB.mask, w, h, 0.5);
    LAB.cx = (box.x0 + box.x1) / 2;
    LAB.cy = box.y0 + (box.y1 - box.y0) * 0.45;
    LAB.R = Math.max(box.x1 - box.x0, box.y1 - box.y0) * 0.62;

    const cv = $("labCanvas");
    cv.width = w;
    cv.height = h;
    $("labInfo").textContent = w + " × " + h;

    processLab();
  }

  function processLab() {
    if (!LAB.base) return;
    const t0 = performance.now();

    const w = LAB.w, h = LAB.h;
    const mask = LAB.mask;
    const { smooth, whiten, slim } = LAB.params;
    const ctx = $("labCanvas").getContext("2d");

    if (LAB.showMask) {
      ctx.putImageData(LAB.base, 0, 0);
      const off = document.createElement("canvas");
      off.width = w;
      off.height = h;
      const octx = off.getContext("2d");
      const ov = octx.createImageData(w, h);
      for (let i = 0; i < w * h; i++) {
        const p = i * 4;
        ov.data[p] = 244;
        ov.data[p + 1] = 114;
        ov.data[p + 2] = 182;
        ov.data[p + 3] = mask[i] * 165;
      }
      octx.putImageData(ov, 0, 0);
      ctx.drawImage(off, 0, 0);
      $("labTime").textContent = "掩膜视图";
      return;
    }

    let px = new Uint8ClampedArray(LAB.base.data);

    /* 1. 形变（瘦脸） */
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

    ctx.putImageData(new ImageData(px, w, h), 0, 0);
    $("labTime").textContent = Math.round(performance.now() - t0) + " ms";
  }

  function scheduleLab() {
    clearTimeout(labTimer);
    labTimer = setTimeout(processLab, 90);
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

  function bindUI() {
    /* 对比实验参数 */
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

    /* 自拍实验室参数 */
    $("smooth").addEventListener("input", e => {
      LAB.params.smooth = Number(e.target.value);
      $("smoothOut").textContent = LAB.params.smooth;
      scheduleLab();
    });

    $("whiten").addEventListener("input", e => {
      LAB.params.whiten = Number(e.target.value);
      $("whitenOut").textContent = LAB.params.whiten;
      scheduleLab();
    });

    $("slim").addEventListener("input", e => {
      LAB.params.slim = Number(e.target.value);
      $("slimOut").textContent = LAB.params.slim;
      scheduleLab();
    });

    $("maskToggle").addEventListener("change", e => {
      LAB.showMask = e.target.checked;
      processLab();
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
        tmp.width = w;
        tmp.height = h;
        tmp.getContext("2d").drawImage(img, 0, 0, w, h);
        URL.revokeObjectURL(url);
        loadBaseFromCanvas(tmp);
      };
      img.onerror = () => URL.revokeObjectURL(url);
      img.src = url;
    });

    $("labReset").addEventListener("click", () => {
      if (!portrait) portrait = makePortrait(520, 620);
      loadBaseFromCanvas(portrait);
    });
  }

  function init() {
    patch = makeSkinPatch(360);
    renderCompare();

    portrait = makePortrait(520, 620);
    loadBaseFromCanvas(portrait);

    bindUI();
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
