/* ============================================================
   AI 美颜实验室 · 作业 03（第四期 V4）
   原生 Canvas：高斯 / 双边滤波 / 肤色掩膜 / 关键点可视化 /
                分区形变（瘦脸·小脸·大眼）/ 高频回贴 / 调色质感 /
                亮眼 / 立体光影 / 风格滤镜 / 分区上妆 / 前后对比导出
   V4 新增：MediaPipe FaceMesh 468 点定位（串行队列，失败回退像素启发式）、
            贴纸双指捏合缩放旋转（桌面滚轮 / Shift+滚轮）、
            流畅 560px 与高清 960px 两档处理精度、最近 24 帧渲染耗时曲线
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

  /* 脸部权重：脸形椭圆羽化 ∩ 肤色掩膜（美白 / 磨皮只作用在这块区域） */
  function buildFaceMask(g, skin, w, h) {
    const fm = new Float32Array(w * h);
    const cx = g.oval.cx, cy = g.oval.cy;
    const rx = Math.max(g.oval.rx * 1.04, 8);
    const ry = Math.max(g.oval.ry * 1.02, 8);
    let sum = 0;
    for (let y = 0; y < h; y++) {
      const dy = (y - cy) / ry;
      for (let x = 0; x < w; x++) {
        const dx = (x - cx) / rx;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (d >= 1) continue;
        const v = clamp((1 - d) / 0.2, 0, 1) * skin[y * w + x];
        fm[y * w + x] = v;
        sum += v;
      }
    }
    /* 极端情况：肤色掩膜没圈到脸，退化为纯椭圆羽化 */
    if (sum < w * h * 0.008) {
      for (let y = 0; y < h; y++) {
        const dy = (y - cy) / ry;
        for (let x = 0; x < w; x++) {
          const dx = (x - cx) / rx;
          const d = Math.sqrt(dx * dx + dy * dy);
          if (d < 1) fm[y * w + x] = clamp((1 - d) / 0.2, 0, 1);
        }
      }
    }
    return boxBlurMask(fm, w, h, 2);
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

  function slimWarp(src, w, h, mask, cx, cy, R, k, ky) {
    const out = new Uint8ClampedArray(src.length);
    const inv = 1 / Math.max(R, 1);
    const yFactor = ky === undefined ? 0.3 : ky;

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
          sy = cy + (y - cy) * (1 + f * yFactor);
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
        } else if (name === "creamy") {
          /* 奶油：抬暗部、暖调、低对比 */
          r = clamp(r * 0.96 + 16, 0, 255);
          g = clamp(g * 0.95 + 14, 0, 255);
          b = clamp(b * 0.93 + 12, 0, 255);
          gray = 0.299 * r + 0.587 * g + 0.114 * b;
          r = clamp(r * 0.88 + gray * 0.12 + 4, 0, 255);
          g = clamp(g * 0.88 + gray * 0.12 + 3, 0, 255);
          b = clamp(b * 0.88 + gray * 0.12, 0, 255);
          r = clamp((r - 128) * 0.94 + 128, 0, 255);
          g = clamp((g - 128) * 0.94 + 128, 0, 255);
          b = clamp((b - 128) * 0.94 + 128, 0, 255);
        } else if (name === "morandi") {
          /* 莫兰迪：低饱和、灰调 */
          gray = 0.299 * r + 0.587 * g + 0.114 * b;
          r = clamp(gray + (r - gray) * 0.58 + 8, 0, 255);
          g = clamp(gray + (g - gray) * 0.58 + 6, 0, 255);
          b = clamp(gray + (b - gray) * 0.58 + 4, 0, 255);
          r = clamp((r - 128) * 0.92 + 128, 0, 255);
          g = clamp((g - 128) * 0.92 + 128, 0, 255);
          b = clamp((b - 128) * 0.92 + 128, 0, 255);
        } else if (name === "sunset") {
          /* 落日：高光偏橙、暗部偏紫 */
          const u = gray / 255;
          r = clamp(r + (u - 0.35) * 30, 0, 255);
          g = clamp(g + (u - 0.5) * 8, 0, 255);
          b = clamp(b - (u - 0.5) * 26 + (1 - u) * 10, 0, 255);
        } else if (name === "teal") {
          /* 青橙：暗部青、亮部橙 */
          if (gray < 108) {
            r = clamp(r - 8 + (108 - gray) * 0.06, 0, 255);
            g = clamp(g + 6, 0, 255);
            b = clamp(b + 14, 0, 255);
          } else {
            r = clamp(r + 14, 0, 255);
            g = clamp(g + 4, 0, 255);
            b = clamp(b - 12, 0, 255);
          }
        } else if (name === "fade") {
          /* 褪色：抬黑、降对比、轻微偏品红 */
          r = clamp(r * 0.8 + 40, 0, 255);
          g = clamp(g * 0.8 + 36, 0, 255);
          b = clamp(b * 0.8 + 38, 0, 255);
          r = clamp((r - 128) * 0.9 + 128 + 4, 0, 255);
          g = clamp((g - 128) * 0.9 + 128, 0, 255);
          b = clamp((b - 128) * 0.9 + 128 + 6, 0, 255);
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
    faceMask: null,
    cx: 0, cy: 0, R: 0,
    eyes: [],
    geom: null,
    isTest: true,
    showMask: false,
    showFace: false,
    cmp: false,
    divider: 0,
    dragging: false,
    dragSticker: -1,
    divEls: null,
    params: {
      smooth: 40, whiten: 25, texture: 30,
      slim: 0, smallFace: 0, eye: 0, eyeBright: 0,
      bright: 0, contrast: 0, temp: 0, sat: 0, sculpt: 0, sharpen: 0, grain: 0,
      filter: "none", filterStrength: 80,
      makeupIntensity: 70,
      lipColor: "none", shadowColor: "none", blushColor: "none"
    },
    stickers: [],
    selectedSticker: -1,
    token: 0,
    mesh: null,
    maxSide: 560,
    sourceImg: null
  };

  let portrait = null;
  let labTimer = null;

  function loadBaseFromCanvas(canvas, isTest) {
    const w = canvas.width, h = canvas.height;
    const ctx = canvas.getContext("2d");
    const data = ctx.getImageData(0, 0, w, h);

    /* 换照片 / 换清晰度：作废旧模型结果，并按比例带上已有贴纸 */
    const prevW = LAB.w || w;
    const keptStickers = LAB.stickers.map(s => ({
      emoji: s.emoji, scale: s.scale, rot: s.rot || 0,
      x: s.x * (w / prevW), y: s.y * (h / prevW)
    }));
    LAB.token++;
    LAB.mesh = null;

    LAB.base = data;
    LAB.w = w; LAB.h = h;
    LAB.mask = buildMask(data.data, w, h);
    LAB.faceMask = null;

    const box = maskBox(LAB.mask, w, h, 0.5);
    LAB.cx = (box.x0 + box.x1) / 2;
    LAB.cy = box.y0 + (box.y1 - box.y0) * 0.62;   // 下颌区域
    LAB.R = (box.y1 - box.y0) * 0.5;

    LAB.isTest = !!isTest;
    LAB.geom = computeGeom();
    LAB.eyes = LAB.geom.eyes;
    LAB.faceMask = buildFaceMask(LAB.geom, LAB.mask, w, h);

    /* 瘦脸以识别出的脸轮廓为准，避免脖子把中心拉低 */
    LAB.cx = LAB.geom.cx;
    LAB.cy = LAB.geom.oval.cy + LAB.geom.oval.ry * 0.32;
    LAB.R = Math.max(LAB.geom.oval.rx * 1.35, LAB.geom.oval.ry * 0.85);

    const g = LAB.geom;
    $("labFace").textContent = LAB.isTest
      ? "五官：预置关键点"
      : "五官：像素启发式（眼" + g.found.eye + " · 眉" + g.found.brow + " · 唇" + (g.found.mouth ? 1 : 0) + "）";

    /* 原图离屏画布（用于对比 / 导出） */
    const orig = document.createElement("canvas");
    orig.width = w; orig.height = h;
    orig.getContext("2d").putImageData(data, 0, 0);
    LAB.origCanvas = orig;

    const cv = $("labCanvas");
    cv.width = w; cv.height = h;
    $("labInfo").textContent = w + " × " + h + (LAB.isTest
      ? "（测试人像 · 带关键点）"
      : "（自定义照片 · 长边上限 " + LAB.maxSide + "px）");

    LAB.divider = Math.round(w / 2);
    LAB.stickers = keptStickers;
    LAB.selectedSticker = -1;
    LAB.lastResult = new ImageData(new Uint8ClampedArray(data.data), w, h);
    processLab();
  }

  /* 按当前清晰度档位重建处理底图，再异步升级 468 点 */
  function rebuildFromSource() {
    const img = LAB.sourceImg;
    if (!img) return;
    const scale = Math.min(1, LAB.maxSide / Math.max(img.width, img.height));
    const w = Math.max(1, Math.round(img.width * scale));
    const h = Math.max(1, Math.round(img.height * scale));
    const tmp = document.createElement("canvas");
    tmp.width = w; tmp.height = h;
    tmp.getContext("2d").drawImage(img, 0, 0, w, h);
    loadBaseFromCanvas(tmp, false);
    upgradeToMesh();
  }

  /* ============================================================
     五官识别：从像素里找眉 / 眼 / 鼻 / 唇 / 脸颊
     ============================================================ */

  function lumAt(data, p) {
    return 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  }

  /* 窗口内的暗区加权重心：眼睛、眉毛、鼻孔都是局部暗区 */
  function darkCentroid(data, w, h, x0, x1, y0, y1, thr) {
    x0 = clamp(Math.round(x0), 0, w - 1); x1 = clamp(Math.round(x1), 0, w - 1);
    y0 = clamp(Math.round(y0), 0, h - 1); y1 = clamp(Math.round(y1), 0, h - 1);
    let sx = 0, sy = 0, sw = 0;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const p = (y * w + x) * 4;
        const d = thr - lumAt(data, p);
        if (d > 0) { const wgt = d * d; sx += x * wgt; sy += y * wgt; sw += wgt; }
      }
    }
    if (sw < 1) return null;
    return { x: sx / sw, y: sy / sw, weight: sw };
  }

  /* 肤色轮廓：逐行统计宽度，估计额头 / 下颌 / 脸宽 */
  function faceProfile(mask, w, h) {
    const widths = new Int32Array(h);
    const lefts = new Int32Array(h).fill(w);
    const rights = new Int32Array(h).fill(-1);
    let maxW = 0, yMax = 0;
    for (let y = 0; y < h; y++) {
      let cnt = 0, l = -1, r = -1;
      for (let x = 0; x < w; x++) {
        if (mask[y * w + x] > 0.5) {
          cnt++;
          if (l < 0) l = x;
          r = x;
        }
      }
      widths[y] = r >= 0 ? r - l + 1 : 0; lefts[y] = l < 0 ? w : l; rights[y] = r;
      if (cnt > maxW) { maxW = cnt; yMax = y; }
    }
    if (maxW < w * 0.04) return null;

    let yTop = 0;
    for (let y = 0; y <= yMax; y++) { if (widths[y] > maxW * 0.45) { yTop = y; break; } }
    let yJaw = h - 1;
    for (let y = yMax + 1; y < h; y++) { if (widths[y] < maxW * 0.52) { yJaw = y; break; } }
    if (yJaw - yTop < h * 0.08) return null;

    let x0 = w, x1 = 0;
    for (let y = yTop; y <= yJaw; y++) {
      if (widths[y] > 0) { x0 = Math.min(x0, lefts[y]); x1 = Math.max(x1, rights[y]); }
    }
    if (x1 <= x0) return null;
    return { x0, x1, y0: yTop, y1: yJaw };
  }

  /* 唇色检测：下半脸红色分量最强的一团 */
  function findLips(data, w, h, x0, x1, y0, y1, fw, fh) {
    x0 = clamp(Math.round(x0), 0, w - 1); x1 = clamp(Math.round(x1), 0, w - 1);
    y0 = clamp(Math.round(y0), 0, h - 1); y1 = clamp(Math.round(y1), 0, h - 1);
    let maxS = 0;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const p = (y * w + x) * 4;
        const r = data[p], g = data[p + 1], b = data[p + 2];
        const s = (r - g) + (r - b) * 0.45 - Math.max(0, 90 - r) * 0.6;
        if (s > maxS) maxS = s;
      }
    }
    if (maxS < 22) return null;

    const thr = maxS * 0.55;
    const rowCnt = new Int32Array(h);
    const rowMin = new Int32Array(h).fill(w);
    const rowMax = new Int32Array(h).fill(-1);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const p = (y * w + x) * 4;
        const r = data[p], g = data[p + 1], b = data[p + 2];
        const s = (r - g) + (r - b) * 0.45 - Math.max(0, 90 - r) * 0.6;
        if (s >= thr) {
          rowCnt[y]++;
          if (x < rowMin[y]) rowMin[y] = x;
          if (x > rowMax[y]) rowMax[y] = x;
        }
      }
    }

    /* 只保留红色像素足够多的行，避免鼻孔 / 痘印把嘴唇框拉高 */
    let best = 0;
    for (let y = y0; y <= y1; y++) best = Math.max(best, rowCnt[y]);
    if (best < 8) return null;
    const need = Math.max(3, best * 0.25);
    let minX = w, maxX = -1, minY = h, maxY = -1, cnt = 0;
    for (let y = y0; y <= y1; y++) {
      if (rowCnt[y] < need) continue;
      cnt += rowCnt[y];
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (rowMin[y] < minX) minX = rowMin[y];
      if (rowMax[y] > maxX) maxX = rowMax[y];
    }
    if (cnt < 30 || maxX < 0) return null;
    return {
      cx: (minX + maxX) / 2,
      cy: (minY + maxY) / 2,
      rx: clamp((maxX - minX) / 2, fw * 0.08, fw * 0.3),
      ry: clamp((maxY - minY) / 2, fh * 0.015, fh * 0.09),
      score: maxS
    };
  }

  /* 测试人像：直接用程序绘制时的精确比例 */
  function testGeom(w, h) {
    const cx = w * 0.5;
    const eyeY = h * 0.455;
    const eyeDist = w * 0.17;
    const rx = w * 0.05, ry = h * 0.022;
    const r = Math.max(w, h) * 0.085;
    const eyes = [
      { cx: cx - w * 0.085, cy: eyeY, rx, ry, r },
      { cx: cx + w * 0.085, cy: eyeY, rx, ry, r }
    ];
    return {
      mode: "test",
      cx, eyeY, eyeDist, eyes,
      brows: eyes.map(e => ({ cx: e.cx, cy: eyeY - h * 0.062, w: w * 0.16, h: h * 0.026 })),
      nose: { x: cx, y: h * 0.562, w: w * 0.055 },
      mouth: { cx, cy: h * 0.602, rx: w * 0.064, ry: h * 0.024 },
      cheeks: [
        { x: cx - w * 0.135, y: h * 0.548, r: w * 0.105 },
        { x: cx + w * 0.135, y: h * 0.548, r: w * 0.105 }
      ],
      oval: { cx, cy: h * 0.47, rx: w * 0.238, ry: h * 0.272 },
      faceTop: h * 0.21, faceBottom: h * 0.73, faceW: w * 0.45,
      found: { eye: 2, brow: 2, mouth: 1, nose: 1 },
      quality: 1
    };
  }

  /* 照片：先找脸，再在每个五官的窗口里找特征 */
  function detectPhotoGeom(data, mask, w, h) {
    const box = maskBox(mask, w, h, 0.5);
    const fb = faceProfile(mask, w, h) || { x0: box.x0, y0: box.y0, x1: box.x1, y1: box.y1 };
    const fw = Math.max(24, fb.x1 - fb.x0);
    const fh = Math.max(24, fb.y1 - fb.y0);
    const cx = (fb.x0 + fb.x1) / 2;
    const faceTopY = fb.y0 + fh * 0.02;

    /* 肤色平均亮度，用来定“暗区”阈值 */
    let sum = 0, n = 0;
    for (let i = 0; i < w * h; i += 5) {
      if (mask[i] > 0.5) { sum += lumAt(data, i * 4); n++; }
    }
    const skinLum = n ? sum / n : 145;

    const eyeY0 = faceTopY + fh * 0.44;
    const eyeOff = fw * 0.21;
    const eyeThr = Math.max(30, skinLum * 0.66);
    const found = { eye: 0, brow: 0, mouth: 0, nose: 0 };

    const eyeX = [cx - eyeOff, cx + eyeOff];
    const eyes = eyeX.map(px => {
      const c = darkCentroid(data, w, h,
        px - fw * 0.15, px + fw * 0.15,
        eyeY0 - fh * 0.035, eyeY0 + fh * 0.085, eyeThr);
      let ex = px, ey = eyeY0;
      if (c && c.weight > 40) { ex = c.x; ey = c.y; found.eye++; }
      return { cx: ex, cy: ey, rx: fw * 0.102, ry: fh * 0.045, r: Math.max(fw * 0.13, fh * 0.1) };
    });

    const eyeDist = Math.max(fw * 0.24, Math.abs(eyes[1].cx - eyes[0].cx));
    const eyeY = (eyes[0].cy + eyes[1].cy) / 2;

    /* 眉毛：眼睛上方一条更窄的暗带 */
    const browThr = Math.max(35, skinLum * 0.72);
    const brows = eyes.map(e => {
      const c = darkCentroid(data, w, h,
        e.cx - eyeDist * 0.55, e.cx + eyeDist * 0.55,
        e.cy - eyeDist * 0.72, e.cy - eyeDist * 0.14, browThr);
      if (c && c.weight > 30) {
        found.brow++;
        return { cx: c.x, cy: c.y, w: eyeDist * 1.05, h: eyeDist * 0.24 };
      }
      return { cx: e.cx, cy: e.cy - eyeDist * 0.5, w: eyeDist * 1.05, h: eyeDist * 0.24 };
    });

    /* 嘴唇：下半脸中央红色最强的一团；失败就按比例回退 */
    let mouth = findLips(data, w, h,
      cx - fw * 0.17, cx + fw * 0.17,
      faceTopY + fh * 0.7, faceTopY + fh * 0.95,
      fw, fh);
    if (!mouth || mouth.cy < eyeY + eyeDist * 0.55 || mouth.rx < mouth.ry * 1.2) {
      mouth = { cx, cy: eyeY + eyeDist * 1.35, rx: eyeDist * 0.72, ry: eyeDist * 0.21 };
    } else {
      found.mouth = 1;
    }

    /* 鼻子：鼻尖在两眼中线、嘴唇上方 */
    const noseMidY = eyeY + (mouth.cy - eyeY) * 0.62;
    const nc = darkCentroid(data, w, h,
      cx - fw * 0.1, cx + fw * 0.1,
      mouth.cy - eyeDist * 0.95, mouth.cy - eyeDist * 0.2,
      Math.max(30, skinLum * 0.7));
    let nose = { x: cx, y: noseMidY, w: eyeDist * 0.55 };
    if (nc && nc.weight > 25) {
      nose = { x: cx + (nc.x - cx) * 0.5, y: Math.min(noseMidY, nc.y - eyeDist * 0.12), w: eyeDist * 0.55 };
      found.nose = 1;
    }

    const cheeks = [
      { x: cx - Math.min(fw * 0.25, mouth.rx * 1.9), y: eyeY + (mouth.cy - eyeY) * 0.52, r: eyeDist * 0.92 },
      { x: cx + Math.min(fw * 0.25, mouth.rx * 1.9), y: eyeY + (mouth.cy - eyeY) * 0.52, r: eyeDist * 0.92 }
    ];

    return {
      mode: "photo",
      cx, eyeY, eyeDist, eyes, brows,
      nose, mouth, cheeks,
      oval: { cx, cy: faceTopY + fh * 0.5, rx: fw * 0.52, ry: fh * 0.52 },
      faceTop: faceTopY, faceBottom: faceTopY + fh, faceW: fw,
      found,
      quality: (found.eye + found.brow + found.mouth + found.nose) / 5
    };
  }

  function computeGeom() {
    if (LAB.isTest) return testGeom(LAB.w, LAB.h);
    return detectPhotoGeom(LAB.base.data, LAB.mask, LAB.w, LAB.h);
  }

  /* ============================================================
     V4 · MediaPipe 468 点：静态照片直接送 FaceMesh，无需摄像头
     加载失败 / 未检测到人脸时，沿用上面的像素启发式结果
     ============================================================ */
  const FM = { loading: null, mesh: null, busy: false, wantToken: null };

  function ensureFaceMesh() {
    if (FM.loading) return FM.loading;
    FM.loading = (async () => {
      if (!window.FaceMesh) await loadScriptOnce(MK_MP_BASE + "/face_mesh.js");
      const fm = new window.FaceMesh({ locateFile: f => MK_MP_BASE + "/" + f });
      fm.setOptions({
        maxNumFaces: 1,
        refineLandmarks: true,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
      });
      FM.mesh = fm;
      return fm;
    })().catch(err => { FM.loading = null; throw err; });
    return FM.loading;
  }

  /* 468 点 → 页面所需的眼 / 眉 / 鼻 / 唇 / 脸轮廓几何 */
  function landmarksToGeom(lm, w, h) {
    const P = i => ({ x: lm[i].x * w, y: lm[i].y * h });
    const avg = list => {
      const pts = list.map(P);
      return {
        x: pts.reduce((s, p) => s + p.x, 0) / pts.length,
        y: pts.reduce((s, p) => s + p.y, 0) / pts.length
      };
    };
    const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

    const forehead = P(10), chin = P(152);
    const faceL = P(234), faceR = P(454);
    const cx = (faceL.x + faceR.x) / 2;
    const faceW = Math.max(24, dist(faceL, faceR));
    const faceH = Math.max(24, Math.abs(chin.y - forehead.y));

    /* 眼角点：33/133 与 362/263，按图像左右排序，保持与启发式一致 */
    const rawEyes = [
      { outer: P(33), inner: P(133), brow: [70, 63, 105, 66, 107] },
      { outer: P(263), inner: P(362), brow: [300, 293, 334, 296, 336] }
    ].sort((a, b) => (a.outer.x + a.inner.x) - (b.outer.x + b.inner.x));

    const eyes = rawEyes.map(e => {
      const ecx = (e.outer.x + e.inner.x) / 2;
      const ecy = (e.outer.y + e.inner.y) / 2;
      const rx = Math.max(4, dist(e.outer, e.inner) * 0.62);
      return { cx: ecx, cy: ecy, rx, ry: rx * 0.55, r: rx * 1.9 };
    });
    const eyeDist = Math.max(faceW * 0.2, dist(eyes[0], eyes[1]));
    const eyeY = (eyes[0].cy + eyes[1].cy) / 2;

    const brows = rawEyes.map(e => {
      const b = avg(e.brow);
      return { cx: b.x, cy: b.y, w: eyeDist * 1.05, h: eyeDist * 0.24 };
    });

    const lipL = P(61), lipR = P(291), lipTop = P(0), lipBottom = P(17);
    const mouth = {
      cx: (lipL.x + lipR.x) / 2,
      cy: (lipTop.y + lipBottom.y) / 2,
      rx: Math.max(6, dist(lipL, lipR) * 0.54),
      ry: 0
    };
    mouth.ry = Math.max(Math.abs(lipBottom.y - lipTop.y) * 0.52, mouth.rx * 0.2);

    const noseTip = P(1);
    const nose = { x: noseTip.x, y: noseTip.y, w: eyeDist * 0.55 };

    const cheeks = [
      { x: cx - eyeDist * 0.95, y: eyeY + (mouth.cy - eyeY) * 0.55, r: eyeDist * 0.9 },
      { x: cx + eyeDist * 0.95, y: eyeY + (mouth.cy - eyeY) * 0.55, r: eyeDist * 0.9 }
    ];

    return {
      mode: "mesh",
      cx, eyeY, eyeDist, eyes, brows, nose, mouth, cheeks,
      oval: {
        cx,
        cy: (forehead.y + chin.y) / 2,
        rx: faceW * 0.53,
        ry: faceH * 0.52
      },
      faceTop: forehead.y,
      faceBottom: chin.y,
      faceW,
      found: { eye: 2, brow: 2, mouth: 1, nose: 1 },
      quality: 1
    };
  }

  /* 上传照片后异步升级：先展示启发式结果，模型就绪后再精修。
     用串行队列处理重复上传 / 切换清晰度：推理途中来了新照片，
     丢弃旧结果并接着跑最新一帧，而不是被 busy 挡在门外。 */
  async function upgradeToMesh() {
    if (LAB.isTest || !LAB.origCanvas) return;
    FM.wantToken = LAB.token;
    if (FM.busy) return;
    FM.busy = true;
    try {
      const fm = await ensureFaceMesh();
      while (FM.wantToken !== null) {
        const token = FM.wantToken;
        FM.wantToken = null;
        const source = LAB.origCanvas;
        if (!source || LAB.isTest) break;
        $("labFace").textContent = "五官：正在加载 468 点模型…";

        let res;
        try {
          res = await new Promise((resolve, reject) => {
            const timer = setTimeout(() => reject(new Error("模型推理超时")), 25000);
            fm.onResults(r => { clearTimeout(timer); resolve(r); });
            Promise.resolve(fm.send({ image: source })).catch(err => {
              clearTimeout(timer); reject(err);
            });
          });
        } catch (err) {
          if (token === LAB.token) $("labFace").textContent = "五官：像素启发式（模型不可用）";
          break;
        }

        if (token !== LAB.token) continue;

        const lms = res && res.multiFaceLandmarks;
        if (!lms || !lms.length) {
          $("labFace").textContent = "五官：未检测到人脸 · 像素启发式";
          break;
        }
        LAB.mesh = lms[0];
        LAB.geom = landmarksToGeom(LAB.mesh, LAB.w, LAB.h);
        LAB.eyes = LAB.geom.eyes;
        LAB.faceMask = buildFaceMask(LAB.geom, LAB.mask, LAB.w, LAB.h);
        LAB.cx = LAB.geom.cx;
        LAB.cy = LAB.geom.oval.cy + LAB.geom.oval.ry * 0.32;
        LAB.R = Math.max(LAB.geom.oval.rx * 1.35, LAB.geom.oval.ry * 0.85);
        $("labFace").textContent = "五官：MediaPipe 468 点";
        processLab();
      }
    } catch (err) {
      $("labFace").textContent = "五官：像素启发式（模型不可用）";
    } finally {
      FM.busy = false;
    }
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

  /* ---------- 妆容：全部按识别到的五官坐标落笔 ---------- */

  function hexToRgba(hex, a) {
    const v = hex.replace("#", "");
    const n = parseInt(v.length === 3 ? v.split("").map(c => c + c).join("") : v, 16);
    return "rgba(" + ((n >> 16) & 255) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")";
  }

  function clipFace(ctx, g) {
    ctx.beginPath();
    ctx.ellipse(g.oval.cx, g.oval.cy, g.oval.rx, g.oval.ry, 0, 0, TAU);
    ctx.clip();
  }

  /* 唇形：上唇两个唇峰 + 下唇弧线，跟着识别到的嘴部中心与宽高走 */
  function lipPath(ctx, m) {
    const { cx, cy, rx, ry } = m;
    ctx.beginPath();
    ctx.moveTo(cx - rx, cy + ry * 0.08);
    ctx.bezierCurveTo(cx - rx * 0.66, cy - ry * 0.92, cx - rx * 0.3, cy - ry * 0.78, cx - rx * 0.12, cy - ry * 0.2);
    ctx.bezierCurveTo(cx - rx * 0.05, cy - ry * 0.55, cx + rx * 0.05, cy - ry * 0.55, cx + rx * 0.12, cy - ry * 0.2);
    ctx.bezierCurveTo(cx + rx * 0.3, cy - ry * 0.78, cx + rx * 0.66, cy - ry * 0.92, cx + rx, cy + ry * 0.08);
    ctx.bezierCurveTo(cx + rx * 0.66, cy + ry * 1.06, cx - rx * 0.66, cy + ry * 1.06, cx - rx, cy + ry * 0.08);
    ctx.closePath();
  }

  /* 眼影：沿上眼睑向外上方铺开的月牙形 */
  function eyeShadowPath(ctx, e) {
    const { cx, cy, rx, ry } = e;
    ctx.beginPath();
    ctx.moveTo(cx - rx, cy);
    ctx.quadraticCurveTo(cx - rx * 0.38, cy - ry * 2.5, cx + rx * 0.15, cy - ry * 1.6);
    ctx.quadraticCurveTo(cx + rx * 0.82, cy - ry * 0.95, cx + rx, cy);
    ctx.quadraticCurveTo(cx, cy + ry * 0.35, cx - rx, cy);
    ctx.closePath();
  }

  function drawMakeup(ctx, g) {
    const k = LAB.params.makeupIntensity / 100;
    if (k <= 0.01) return;

    const lipColor = LAB.params.lipColor;
    const shadowColor = LAB.params.shadowColor;
    const blushColor = LAB.params.blushColor;
    if (lipColor === "none" && shadowColor === "none" && blushColor === "none") return;

    const parts = { lip: null, blush: null, shadow: null };
    if (lipColor !== "none") parts.lip = { color: lipColor, alpha: 0.55, gloss: 0.3 };
    if (shadowColor !== "none") parts.shadow = { color: shadowColor, alpha: 0.36 };
    if (blushColor !== "none") parts.blush = { color: blushColor, alpha: 0.34 };

    const m = g.mouth;
    ctx.save();
    clipFace(ctx, g);

    /* 口红：multiply 吃进唇色，再加唇缝与高光 */
    if (parts.lip) {
      const lp = parts.lip;
      ctx.globalCompositeOperation = "multiply";
      ctx.globalAlpha = lp.alpha * k;
      ctx.fillStyle = lp.color;
      lipPath(ctx, m);
      ctx.fill();

      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = 0.2 * k;
      ctx.strokeStyle = "rgba(86,28,34,0.9)";
      ctx.lineWidth = Math.max(1, m.ry * 0.22);
      ctx.beginPath();
      ctx.moveTo(m.cx - m.rx * 0.9, m.cy + m.ry * 0.08);
      ctx.quadraticCurveTo(m.cx, m.cy + m.ry * 0.24, m.cx + m.rx * 0.9, m.cy + m.ry * 0.08);
      ctx.stroke();

      if (lp.gloss) {
        ctx.globalAlpha = lp.gloss * k;
        ctx.fillStyle = "rgba(255,255,255,0.7)";
        ctx.beginPath();
        ctx.ellipse(m.cx - m.rx * 0.12, m.cy + m.ry * 0.42, m.rx * 0.3, m.ry * 0.2, -0.15, 0, TAU);
        ctx.fill();
      }
    }

    /* 腮红：以识别到的脸颊为圆心，向外羽化 */
    if (parts.blush) {
      ctx.globalCompositeOperation = "multiply";
      g.cheeks.forEach(c => {
        ctx.globalAlpha = parts.blush.alpha * k;
        const rg = ctx.createRadialGradient(c.x, c.y, 1, c.x, c.y, c.r * 1.3);
        rg.addColorStop(0, hexToRgba(parts.blush.color, 1));
        rg.addColorStop(0.65, hexToRgba(parts.blush.color, 0.45));
        rg.addColorStop(1, hexToRgba(parts.blush.color, 0));
        ctx.fillStyle = rg;
        ctx.beginPath(); ctx.arc(c.x, c.y, c.r * 1.3, 0, TAU); ctx.fill();
      });
    }

    /* 眼影：贴着上眼睑铺，边界靠渐变羽化 */
    if (parts.shadow) {
      ctx.globalCompositeOperation = "multiply";
      g.eyes.forEach(e => {
        ctx.globalAlpha = parts.shadow.alpha * k;
        const rg = ctx.createLinearGradient(e.cx, e.cy - e.ry * 2.3, e.cx, e.cy + e.ry * 0.3);
        rg.addColorStop(0, hexToRgba(parts.shadow.color, 0.2));
        rg.addColorStop(0.62, hexToRgba(parts.shadow.color, 0.95));
        rg.addColorStop(1, hexToRgba(parts.shadow.color, 0.15));
        ctx.fillStyle = rg;
        eyeShadowPath(ctx, e);
        ctx.fill();
      });
    }

    ctx.restore();
  }

  /* ---------- 立体光影：鼻梁 / 颧骨提亮，下颌压暗 ---------- */
  function drawSculpt(ctx, g, amount) {
    if (amount <= 0.01) return;
    const k = amount;
    ctx.save();
    clipFace(ctx, g);

    const noseTop = g.eyes[0].cy + g.eyeDist * 0.1;
    const noseBot = g.mouth.cy - g.eyeDist * 0.5;

    ctx.globalCompositeOperation = "screen";
    const bridge = ctx.createLinearGradient(g.nose.x, noseTop, g.nose.x, noseBot);
    bridge.addColorStop(0, "rgba(255,246,236,0)");
    bridge.addColorStop(0.5, "rgba(255,246,236,0.6)");
    bridge.addColorStop(1, "rgba(255,246,236,0)");
    ctx.fillStyle = bridge;
    ctx.globalAlpha = 0.55 * k;
    ctx.beginPath();
    ctx.ellipse(g.nose.x, (noseTop + noseBot) / 2, g.eyeDist * 0.16, (noseBot - noseTop) / 2, 0, 0, TAU);
    ctx.fill();

    g.cheeks.forEach(c => {
      const rg = ctx.createRadialGradient(c.x, c.y - c.r * 0.25, 1, c.x, c.y - c.r * 0.25, c.r * 0.85);
      rg.addColorStop(0, "rgba(255,242,232,0.32)");
      rg.addColorStop(1, "rgba(255,242,232,0)");
      ctx.fillStyle = rg;
      ctx.globalAlpha = 0.9 * k;
      ctx.beginPath(); ctx.arc(c.x, c.y - c.r * 0.25, c.r * 0.85, 0, TAU); ctx.fill();
    });

    ctx.globalCompositeOperation = "multiply";
    [-1, 1].forEach(s => {
      const sx = g.cx + s * g.faceW * 0.44;
      const sy = g.mouth.cy - g.eyeDist * 0.1;
      const rg = ctx.createRadialGradient(sx, sy, 1, sx, sy, g.faceW * 0.34);
      rg.addColorStop(0, "rgba(138,90,68,0.55)");
      rg.addColorStop(1, "rgba(138,90,68,0)");
      ctx.fillStyle = rg;
      ctx.globalAlpha = 0.5 * k;
      ctx.beginPath(); ctx.arc(sx, sy, g.faceW * 0.34, 0, TAU); ctx.fill();
    });
    ctx.restore();
  }

  /* ---------- 五官识别可视化（调试 / 展示） ---------- */
  function drawFaceOverlay(ctx, g) {
    ctx.save();
    ctx.lineWidth = 1.6;

    /* V4：模型可用时叠加 468 点网格，直观看到定位依据 */
    if (LAB.mesh) {
      ctx.fillStyle = "rgba(255,255,255,0.5)";
      const dotR = Math.max(0.8, Math.min(LAB.w, LAB.h) * 0.0022);
      for (let i = 0; i < LAB.mesh.length; i++) {
        const p = LAB.mesh[i];
        ctx.beginPath();
        ctx.arc(p.x * LAB.w, p.y * LAB.h, dotR, 0, TAU);
        ctx.fill();
      }
    }

    ctx.strokeStyle = "rgba(52,211,153,0.85)";
    ctx.beginPath();
    ctx.ellipse(g.oval.cx, g.oval.cy, g.oval.rx, g.oval.ry, 0, 0, TAU);
    ctx.stroke();

    g.brows.forEach(b => {
      ctx.strokeStyle = "rgba(244,114,182,0.95)";
      ctx.beginPath();
      ctx.ellipse(b.cx, b.cy, b.w / 2, b.h / 2, 0, 0, TAU);
      ctx.stroke();
    });

    g.eyes.forEach(e => {
      ctx.strokeStyle = "rgba(34,211,238,0.95)";
      ctx.beginPath();
      ctx.ellipse(e.cx, e.cy, e.rx, e.ry, 0, 0, TAU);
      ctx.stroke();
      ctx.fillStyle = "rgba(34,211,238,1)";
      ctx.beginPath(); ctx.arc(e.cx, e.cy, 2.4, 0, TAU); ctx.fill();
    });

    ctx.strokeStyle = "rgba(251,191,36,0.95)";
    ctx.beginPath();
    lipPath(ctx, g.mouth);
    ctx.stroke();

    ctx.fillStyle = "rgba(124,92,255,0.95)";
    ctx.beginPath(); ctx.arc(g.nose.x, g.nose.y, 3, 0, TAU); ctx.fill();

    ctx.fillStyle = "rgba(255,255,255,0.85)";
    ctx.font = Math.max(10, Math.round(Math.min(LAB.w, LAB.h) * 0.022)) + "px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText("眉", g.brows[0].cx, g.brows[0].cy - g.brows[0].h);
    ctx.fillText("眼", g.eyes[0].cx, g.eyes[0].cy + g.eyes[0].ry + 14);
    ctx.fillText("鼻", g.nose.x, g.nose.y - 6);
    ctx.fillText("唇", g.mouth.cx, g.mouth.cy + g.mouth.ry + 14);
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
      ctx.save();
      ctx.translate(s.x, s.y);
      ctx.rotate(s.rot || 0);
      ctx.font = size + "px serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(s.emoji, 0, 0);
      if (idx === LAB.selectedSticker) {
        ctx.strokeStyle = "rgba(178,58,47,0.9)";
        ctx.setLineDash([6, 5]);
        ctx.lineWidth = 2;
        ctx.strokeRect(-size * 0.6, -size * 0.6, size * 1.2, size * 1.2);
        ctx.setLineDash([]);
      }
      ctx.restore();
    });
  }

  function stickerRadius() { return Math.max(LAB.w, LAB.h) * 0.07; }

  function hitSticker(x, y) {
    const r = stickerRadius();
    for (let i = LAB.stickers.length - 1; i >= 0; i--) {
      const s = LAB.stickers[i];
      if (Math.hypot(x - s.x, y - s.y) < r * (s.scale || 1)) return i;
    }
    return -1;
  }

  /* 把「像素结果 + 光影 + 妆容 + 贴纸」合到一张画布（导出用） */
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
      drawSculpt(x, LAB.geom, LAB.params.sculpt / 100);
      drawMakeup(x, LAB.geom);
    }
    paintStickers(x);
    return c;
  }

  function renderLab() {
    if (!LAB.lastResult) return;
    const ctx = $("labCanvas").getContext("2d");
    ctx.putImageData(LAB.lastResult, 0, 0);

    const g = LAB.geom;
    const drawLayers = () => {
      drawSculpt(ctx, g, LAB.params.sculpt / 100);
      drawMakeup(ctx, g);
      paintStickers(ctx);
    };

    if (LAB.cmp && !LAB.showMask && LAB.origCanvas) {
      // 左半：原图
      ctx.save();
      ctx.beginPath(); ctx.rect(0, 0, LAB.divider, LAB.h); ctx.clip();
      ctx.drawImage(LAB.origCanvas, 0, 0);
      ctx.restore();
      // 右半：美颜后 + 光影 / 妆容 / 贴纸
      ctx.save();
      ctx.beginPath(); ctx.rect(LAB.divider, 0, LAB.w - LAB.divider, LAB.h); ctx.clip();
      drawLayers();
      ctx.restore();
    } else if (!LAB.showMask) {
      drawLayers();
    }

    if (LAB.showFace && !LAB.showMask) drawFaceOverlay(ctx, g);
    setDividerVisible(LAB.cmp && !LAB.showMask);
    updateDividerPos();
  }

  /* ---------- 像素级后处理：亮眼 / 调色 / 锐化 / 颗粒 ---------- */
  function brightenEyes(px, w, h, g, amount) {
    if (amount <= 0.01) return;
    g.eyes.forEach(e => {
      const rx = e.rx * 1.3, ry = e.ry * 1.5;
      const x0 = Math.max(0, Math.floor(e.cx - rx)), x1 = Math.min(w - 1, Math.ceil(e.cx + rx));
      const y0 = Math.max(0, Math.floor(e.cy - ry)), y1 = Math.min(h - 1, Math.ceil(e.cy + ry));
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const dx = (x - e.cx) / rx, dy = (y - e.cy) / ry;
          const d2 = dx * dx + dy * dy;
          if (d2 >= 1) continue;
          const wgt = (1 - d2) * amount * 0.5;
          const p = (y * w + x) * 4;
          px[p] = clamp(px[p] + (255 - px[p]) * wgt * 0.55, 0, 255);
          px[p + 1] = clamp(px[p + 1] + (255 - px[p + 1]) * wgt * 0.5, 0, 255);
          px[p + 2] = clamp(px[p + 2] + (255 - px[p + 2]) * wgt * 0.45, 0, 255);
        }
      }
    });
  }

  function adjustTone(px, P) {
    const { bright, contrast, temp, sat } = P;
    if (!bright && !contrast && !temp && !sat) return;
    const add = bright * 0.55;
    const v = contrast * 1.28;
    const cf = (259 * (v + 255)) / (255 * (259 - v));
    const shift = temp * 0.4;
    const sf = 1 + sat / 100;
    for (let i = 0; i < px.length; i += 4) {
      let r = (px[i] + add - 128) * cf + 128 + shift;
      let g = (px[i + 1] + add - 128) * cf + 128;
      let b = (px[i + 2] + add - 128) * cf + 128 - shift;
      const gray = 0.299 * r + 0.587 * g + 0.114 * b;
      r = gray + (r - gray) * sf;
      g = gray + (g - gray) * sf;
      b = gray + (b - gray) * sf;
      px[i] = clamp(r, 0, 255);
      px[i + 1] = clamp(g, 0, 255);
      px[i + 2] = clamp(b, 0, 255);
    }
  }

  function sharpenPixels(px, w, h, amount) {
    if (amount <= 0.01) return;
    const low = gaussianBlur(px, w, h, 1);
    const a = amount * 1.1;
    for (let i = 0; i < px.length; i += 4) {
      px[i] = clamp(px[i] + a * (px[i] - low[i]), 0, 255);
      px[i + 1] = clamp(px[i + 1] + a * (px[i + 1] - low[i + 1]), 0, 255);
      px[i + 2] = clamp(px[i + 2] + a * (px[i + 2] - low[i + 2]), 0, 255);
    }
  }

  function addGrain(px, amount) {
    const a = amount * 24;
    if (a <= 0.6) return;
    for (let i = 0; i < px.length; i += 4) {
      const n = (Math.random() - 0.5) * a;
      px[i] = clamp(px[i] + n, 0, 255);
      px[i + 1] = clamp(px[i + 1] + n, 0, 255);
      px[i + 2] = clamp(px[i + 2] + n, 0, 255);
    }
  }

  /* V4 渲染耗时曲线：记录最近 24 帧，用来观察像素量 / 参数对性能的影响 */
  const PERF = { list: [] };

  function pushPerf(ms) {
    PERF.list.push(ms);
    if (PERF.list.length > 24) PERF.list.shift();
    const sum = PERF.list.reduce((s, v) => s + v, 0);
    const avg = Math.round(sum / PERF.list.length);
    const max = Math.max.apply(null, PERF.list);
    if ($("perfAvg")) $("perfAvg").textContent = avg;
    if ($("perfMax")) $("perfMax").textContent = max;
    drawPerf();
  }

  function drawPerf() {
    const cv = $("perfCanvas");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const w = cv.width, h = cv.height;
    ctx.clearRect(0, 0, w, h);
    if (!PERF.list.length) return;

    /* 只有一帧时先画端点，避免卡片空白 */
    if (PERF.list.length === 1) {
      const y = h - 10 - (1 / 1.15) * (h - 26);
      ctx.beginPath();
      ctx.arc(w - 4, y, 3.5, 0, TAU);
      ctx.fillStyle = "#b23a2f";
      ctx.fill();
      return;
    }
    const max = Math.max.apply(null, PERF.list) * 1.15 || 1;
    const step = w / 23;
    const xy = PERF.list.map((v, i) => [i * step, h - 10 - (v / max) * (h - 26)]);

    /* 面积填充 + 折线 + 末端点 */
    ctx.beginPath();
    xy.forEach((p, i) => { i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); });
    ctx.lineTo(xy[xy.length - 1][0], h);
    ctx.lineTo(xy[0][0], h);
    ctx.closePath();
    ctx.fillStyle = "rgba(178,58,47,0.09)";
    ctx.fill();

    ctx.beginPath();
    xy.forEach((p, i) => { i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); });
    ctx.strokeStyle = "#b23a2f";
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.stroke();

    const last = xy[xy.length - 1];
    ctx.beginPath();
    ctx.arc(last[0] - 1, last[1], 3.5, 0, TAU);
    ctx.fillStyle = "#b23a2f";
    ctx.fill();
  }

  function processLab() {
    if (!LAB.base) return;
    const t0 = performance.now();
    const w = LAB.w, h = LAB.h, mask = LAB.mask, P = LAB.params;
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

    /* 1. 形变：瘦脸（双向）→ 小脸（仅横向）→ 大眼 */
    if (P.slim > 0.5) {
      px = slimWarp(px, w, h, mask, LAB.cx, LAB.cy, LAB.R, (P.slim / 100) * 0.45, 0.32);
    }
    if (P.smallFace > 0.5) {
      px = slimWarp(px, w, h, mask, LAB.cx, LAB.cy, LAB.R, (P.smallFace / 100) * 0.34, 0);
    }
    if (P.eye > 0.5) {
      px = eyeWarp(px, w, h, LAB.eyes, (P.eye / 100) * 0.35);
    }

    /* 2. 保边磨皮：只混合脸部肤色区域，背景与头发保持原样 */
    if (P.smooth > 0.5) {
      const r = 1 + Math.round((P.smooth / 100) * 3);
      const sigmaR = 12 + P.smooth * 0.28;
      const bil = bilateral(px, w, h, r, sigmaR);
      const baseT = (P.smooth / 100) * 0.9;
      const fm = LAB.faceMask;
      for (let i = 0, q = 0; i < px.length; i += 4, q++) {
        const t = baseT * (fm ? fm[q] : 1);
        if (t < 0.001) continue;
        px[i] = px[i] * (1 - t) + bil[i] * t;
        px[i + 1] = px[i + 1] * (1 - t) + bil[i + 1] * t;
        px[i + 2] = px[i + 2] * (1 - t) + bil[i + 2] * t;
      }
      /* 高频回贴：把原图微纹理按比例加回，避免塑料脸 */
      if (P.texture > 0.5) {
        const low = gaussianBlur(LAB.base.data, w, h, 2);
        const baseAlpha = (P.texture / 100) * 0.5;
        for (let i = 0, q = 0; i < px.length; i += 4, q++) {
          const alpha = baseAlpha * (fm ? fm[q] : 1);
          if (alpha < 0.001) continue;
          px[i] = clamp(px[i] + alpha * (LAB.base.data[i] - low[i]), 0, 255);
          px[i + 1] = clamp(px[i + 1] + alpha * (LAB.base.data[i + 1] - low[i + 1]), 0, 255);
          px[i + 2] = clamp(px[i + 2] + alpha * (LAB.base.data[i + 2] - low[i + 2]), 0, 255);
        }
      }
    }

    /* 3. 美白：只提亮脸部肤色区域，背景不变 */
    if (P.whiten > 0.5) {
      const a = P.whiten / 100;
      const fm = LAB.faceMask;
      for (let i = 0, p = 0; i < w * h; i++, p += 4) {
        const m = (fm ? fm[i] : 1) * a;
        if (m < 0.01) continue;
        px[p] = px[p] + (255 - px[p]) * 0.5 * m;
        px[p + 1] = px[p + 1] + (246 - px[p + 1]) * 0.45 * m;
        px[p + 2] = px[p + 2] + (242 - px[p + 2]) * 0.4 * m;
      }
    }

    /* 4. 亮眼（识别到的瞳孔区域） */
    if (P.eyeBright > 0.5) brightenEyes(px, w, h, LAB.geom, P.eyeBright / 100);

    /* 5. 调色：亮度 / 对比 / 色温 / 饱和度 */
    adjustTone(px, P);

    /* 6. 锐化 */
    if (P.sharpen > 0.5) sharpenPixels(px, w, h, P.sharpen / 100);

    /* 7. 风格滤镜（像素级色彩映射） */
    if (P.filter !== "none" && P.filterStrength > 0.5) {
      px = applyFilter(px, w, h, P.filter, P.filterStrength);
    }

    /* 8. 颗粒 */
    if (P.grain > 0.5) addGrain(px, P.grain / 100);

    LAB.lastResult = new ImageData(px, w, h);
    renderLab();
    const cost = Math.round(performance.now() - t0);
    $("labTime").textContent = cost + " ms";
    pushPerf(cost);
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

  /* V4 贴纸手势：双指捏合缩放 + 旋转；桌面滚轮缩放、Shift + 滚轮旋转 */
  function bindStickerGestures() {
    const cv = $("labCanvas");
    if (!cv) return;
    const pts = new Map();
    const G = { active: false, d0: 0, a0: 0, scale0: 1, rot0: 0, idx: -1 };

    const two = () => {
      const it = Array.from(pts.values());
      return {
        d: Math.hypot(it[0].x - it[1].x, it[0].y - it[1].y),
        a: Math.atan2(it[1].y - it[0].y, it[1].x - it[0].x),
        mx: (it[0].x + it[1].x) / 2,
        my: (it[0].y + it[1].y) / 2
      };
    };

    cv.addEventListener("pointerdown", e => {
      if (e.pointerType === "mouse") return;        // 鼠标沿用单指拖动 + 滚轮
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pts.size !== 2) return;
      const t = two();
      const p = clientToCanvas({ clientX: t.mx, clientY: t.my });
      if (LAB.selectedSticker < 0) LAB.selectedSticker = hitSticker(p.x, p.y);
      G.idx = LAB.selectedSticker;
      if (G.idx < 0) return;
      const s = LAB.stickers[G.idx];
      if (!s) return;
      G.active = true;
      G.d0 = Math.max(10, t.d);
      G.a0 = t.a;
      G.scale0 = s.scale;
      G.rot0 = s.rot || 0;
      LAB.dragSticker = -1;
      LAB.dragging = false;
      try { cv.setPointerCapture(e.pointerId); } catch (_) {}
      renderLab();
    });

    cv.addEventListener("pointermove", e => {
      if (!pts.has(e.pointerId)) return;
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (!G.active || pts.size < 2) return;
      const s = LAB.stickers[G.idx];
      if (!s) return;
      const t = two();
      s.scale = clamp(G.scale0 * (t.d / G.d0), 0.3, 4);
      s.rot = G.rot0 + (t.a - G.a0);
      renderLab();
    });

    const end = e => {
      pts.delete(e.pointerId);
      if (pts.size < 2) G.active = false;
    };
    cv.addEventListener("pointerup", end);
    cv.addEventListener("pointercancel", end);

    cv.addEventListener("wheel", e => {
      if (LAB.selectedSticker < 0) return;
      const s = LAB.stickers[LAB.selectedSticker];
      if (!s) return;
      e.preventDefault();
      if (e.shiftKey) {
        s.rot = (s.rot || 0) + (e.deltaY > 0 ? 0.09 : -0.09);
      } else {
        s.scale = clamp(s.scale * (e.deltaY > 0 ? 0.93 : 1.075), 0.3, 4);
      }
      renderLab();
    }, { passive: false });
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
    x.fillStyle = "#faf8f4"; x.fillRect(0, 0, cw, ch);
    x.fillStyle = "#57514a"; x.font = "13px ui-monospace, monospace";
    x.fillText("原图", pad, pad + 12);
    x.fillText("美颜后", pad + w + gap, pad + 12);
    x.drawImage(LAB.origCanvas, pad, pad + labelH, w, h);
    x.drawImage(composeImage(), pad + w + gap, pad + labelH, w, h);

    const a = document.createElement("a");
    a.download = "beauty-compare.png";
    a.href = cv.toDataURL("image/png");
    document.body.appendChild(a); a.click(); a.remove();
  }

  /* 导出单图 */
  function exportSingle() {
    if (!LAB.lastResult) return;
    const a = document.createElement("a");
    a.download = "beauty-result.png";
    a.href = composeImage().toDataURL("image/png");
    document.body.appendChild(a); a.click(); a.remove();
  }

  /* 一键美颜：给出一组自然的默认参数，再手动微调 */
  function applyOneKey() {
    Object.assign(LAB.params, {
      smooth: 55, whiten: 30, texture: 35,
      slim: 12, smallFace: 10, eye: 10, eyeBright: 20,
      bright: 4, contrast: 8, temp: 4, sat: 6, sculpt: 30, sharpen: 12, grain: 6,
      filterStrength: 80, makeupIntensity: 65,
      filter: "none",
      lipColor: "#c96a75", shadowColor: "#e0bfa0", blushColor: "#f3a493"
    });
    syncUI();
    processLab();
  }

  function syncUI() {
    const P = LAB.params;
    ["smooth", "whiten", "texture", "slim", "smallFace", "eye", "eyeBright",
     "bright", "contrast", "temp", "sat", "sculpt", "sharpen", "grain",
     "filterStrength", "makeupIntensity"].forEach(id => {
      const el = $(id);
      if (el) {
        el.value = P[id];
        const out = $(id + "Out");
        if (out) out.textContent = P[id];
      }
    });
    document.querySelectorAll("#filterRow .chip").forEach(b =>
      b.classList.toggle("active", b.getAttribute("data-filter") === P.filter));

    const colorKeys = { lipRow: "lipColor", shadowRow: "shadowColor", blushRow: "blushColor" };
    Object.keys(colorKeys).forEach(id => {
      const row = document.getElementById(id);
      if (!row) return;
      row.querySelectorAll(".swatch").forEach(s =>
        s.classList.toggle("active", s.getAttribute("data-color") === P[colorKeys[id]]));
    });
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

  /* 动效开关：切换 body.no-motion，并记住偏好 */
  function bindMotion() {
    const btn = $("motionToggle");
    const label = $("motionLabel");
    if (!btn) return;
    let off = false;
    try { off = localStorage.getItem("beauty-motion") === "off"; } catch (e) { off = false; }

    const apply = () => {
      document.body.classList.toggle("no-motion", off);
      btn.setAttribute("aria-pressed", String(off));
      if (label) label.textContent = off ? "动效 · 关" : "动效 · 开";
    };

    apply();
    btn.addEventListener("click", () => {
      off = !off;
      apply();
      try { localStorage.setItem("beauty-motion", off ? "off" : "on"); } catch (e) {}
    });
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
    bindRange("texture", "texture", true);
    bindRange("slim", "slim", true);
    bindRange("smallFace", "smallFace", true);
    bindRange("eye", "eye", true);
    bindRange("eyeBright", "eyeBright", true);
    bindRange("bright", "bright", true);
    bindRange("contrast", "contrast", true);
    bindRange("temp", "temp", true);
    bindRange("sat", "sat", true);
    bindRange("sculpt", "sculpt", false);
    bindRange("sharpen", "sharpen", true);
    bindRange("grain", "grain", true);
    bindRange("filterStrength", "filterStrength", true);
    bindRange("makeupIntensity", "makeupIntensity", false);

    $("maskToggle").addEventListener("change", e => {
      LAB.showMask = e.target.checked;
      processLab();
    });
    $("faceToggle").addEventListener("change", e => {
      LAB.showFace = e.target.checked;
      renderLab();
    });
    $("cmpToggle").addEventListener("change", e => {
      LAB.cmp = e.target.checked;
      renderLab();
    });
    $("exportBtn").addEventListener("click", exportCompare);
    $("exportSingleBtn").addEventListener("click", exportSingle);
    $("oneKeyBtn").addEventListener("click", applyOneKey);

    /* 风格滤镜 / 妆容风格 */
    bindChips("filterRow", "filter", v => { LAB.params.filter = v; scheduleLab(); });

    /* 唇色 / 眼影 / 腮红色板（auto = 跟随妆容风格） */
    const bindSwatches = (rowId, key) => {
      const row = document.getElementById(rowId);
      if (!row) return;
      row.querySelectorAll(".swatch").forEach(sw => {
        sw.addEventListener("click", () => {
          row.querySelectorAll(".swatch").forEach(s => s.classList.remove("active"));
          sw.classList.add("active");
          LAB.params[key] = sw.getAttribute("data-color") || "none";
          renderLab();
        });
      });
    };
    bindSwatches("lipRow", "lipColor");
    bindSwatches("shadowRow", "shadowColor");
    bindSwatches("blushRow", "blushColor");

    /* 贴纸：点击 palette 里的按钮 → 在画布中心放一张 */
    const pal = document.getElementById("stickerPal");
    if (pal) {
      pal.querySelectorAll(".sticker-btn").forEach(b => {
        b.addEventListener("click", () => {
          const emoji = b.getAttribute("data-emoji");
          const scale = Number(b.getAttribute("data-scale")) || 1;
          LAB.stickers.push({ emoji, scale, rot: 0, x: LAB.w / 2, y: LAB.h / 2 });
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
        URL.revokeObjectURL(url);
        LAB.sourceImg = img;
        rebuildFromSource();
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        $("labFace").textContent = "五官：图片读取失败，请换 JPG / PNG";
      };
      img.src = url;
    });

    /* V4 清晰度档位：只作用于上传照片，切换时贴纸按比例保留 */
    bindChips("qualityRow", "max", v => {
      LAB.maxSide = Number(v) || 560;
      if (LAB.sourceImg) {
        rebuildFromSource();
      } else {
        $("labInfo").textContent = LAB.w + " × " + LAB.h + "（测试人像 · 上传照片后档位生效）";
      }
    });

    $("labReset").addEventListener("click", () => {
      if (!portrait) portrait = makePortrait(520, 620);
      LAB.sourceImg = null;
      LAB.stickers = [];
      loadBaseFromCanvas(portrait, true);
    });
  }

  /* ============================================================
     图像工具箱：智能抠图 / 证件照 / 拼图
     ============================================================ */

  const TOOL = {
    cut: { img: null, tol: 36, bg: "none", w: 0, h: 0, data: null, alpha: null, timer: null },
    id: { img: null, w: 295, h: 413, bg: "#ffffff" },
    col: { imgs: [], layout: "auto", gap: 8, radius: 10 }
  };

  function loadImageFile(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("image decode failed")); };
      img.src = url;
    });
  }

  function downloadCanvas(cv, name) {
    const a = document.createElement("a");
    a.download = name;
    a.href = cv.toDataURL("image/png");
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function setToolEmpty(id, empty) {
    const el = document.getElementById(id);
    if (el) el.hidden = !empty;
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    r = Math.max(0, Math.min(r, w / 2, h / 2));
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function drawCover(ctx, img, x, y, w, h, radius) {
    const ir = img.width / img.height;
    const br = w / h;
    let sw = img.width, sh = img.height, sx = 0, sy = 0;
    if (ir > br) { sw = img.height * br; sx = (img.width - sw) / 2; }
    else { sh = img.width / br; sy = (img.height - sh) / 2; }
    ctx.save();
    if (radius > 0) {
      ctx.beginPath();
      roundRectPath(ctx, x, y, w, h, radius);
      ctx.clip();
    }
    ctx.drawImage(img, sx, sy, sw, sh, x, y, w, h);
    ctx.restore();
  }

  /* 从四条边取背景颜色样本（16 级量化后聚类） */
  function bgSamples(data, w, h) {
    const counts = new Map();
    const ring = Math.max(2, Math.round(Math.min(w, h) * 0.02));
    const add = (x, y) => {
      const p = (y * w + x) * 4;
      const key = ((data[p] >> 4) << 8) | ((data[p + 1] >> 4) << 4) | (data[p + 2] >> 4);
      let e = counts.get(key);
      if (!e) { e = { n: 0, r: 0, g: 0, b: 0 }; counts.set(key, e); }
      e.n++; e.r += data[p]; e.g += data[p + 1]; e.b += data[p + 2];
    };
    for (let x = 0; x < w; x++) {
      for (let k = 0; k < ring; k++) add(x, k);
    }
    const sideEnd = Math.round(h * 0.82);
    for (let y = 0; y < sideEnd; y++) {
      for (let k = 0; k < ring; k++) { add(k, y); add(w - 1 - k, y); }
    }
    /* 底边只取两角，避免人像的脖子 / 肩膀把肤色当成背景 */
    const corner = Math.max(ring, Math.round(w * 0.12));
    for (let x = 0; x < corner; x++) {
      for (let k = 0; k < ring; k++) { add(x, h - 1 - k); add(w - 1 - x, h - 1 - k); }
    }
    const list = Array.from(counts.values())
      .map(e => ({ r: e.r / e.n, g: e.g / e.n, b: e.b / e.n, n: e.n }))
      .sort((a, b) => b.n - a.n);
    const total = list.reduce((s, e) => s + e.n, 0);
    const top = list.filter((e, i) => i < 8 && e.n > total * 0.008);
    return top.length ? top : list.slice(0, 1);
  }

  /* 抠图：颜色距离 + 从边界开始的连通域生长，最后羽化 alpha */
  function cutoutAlpha(data, w, h, tol) {
    const clusters = bgSamples(data, w, h);
    const t2 = tol * tol * 3;
    const bg = new Uint8Array(w * h);
    for (let i = 0, p = 0; i < w * h; i++, p += 4) {
      const r = data[p], g = data[p + 1], b = data[p + 2];
      let best = 1e9;
      for (let c = 0; c < clusters.length; c++) {
        const cl = clusters[c];
        const dr = r - cl.r, dg = g - cl.g, db = b - cl.b;
        const d = dr * dr + dg * dg + db * db;
        if (d < best) best = d;
      }
      if (best <= t2) bg[i] = 1;
    }

    const remove = new Uint8Array(w * h);
    const stack = [];
    const push = (x, y) => {
      if (x < 0 || y < 0 || x >= w || y >= h) return;
      const j = y * w + x;
      if (bg[j] && !remove[j]) { remove[j] = 1; stack.push(j); }
    };
    for (let x = 0; x < w; x++) { push(x, 0); push(x, h - 1); }
    for (let y = 0; y < h; y++) { push(0, y); push(w - 1, y); }
    while (stack.length) {
      const idx = stack.pop();
      const x = idx % w, y = (idx / w) | 0;
      push(x - 1, y); push(x + 1, y); push(x, y - 1); push(x, y + 1);
    }

    const alpha = new Float32Array(w * h);
    let removed = 0;
    for (let i = 0; i < w * h; i++) {
      if (remove[i]) removed++;
      else alpha[i] = 1;
    }
    return { alpha: boxBlurMask(alpha, w, h, 1), ratio: removed / (w * h) };
  }

  function renderCut() {
    const st = TOOL.cut;
    if (!st.data) return;
    const cv = $("cutCanvas");
    const ctx = cv.getContext("2d");
    cv.width = st.w;
    cv.height = st.h;
    const src = new ImageData(new Uint8ClampedArray(st.data), st.w, st.h);
    for (let i = 0; i < st.alpha.length; i++) src.data[i * 4 + 3] = Math.round(st.alpha[i] * 255);
    const off = document.createElement("canvas");
    off.width = st.w;
    off.height = st.h;
    off.getContext("2d").putImageData(src, 0, 0);
    ctx.clearRect(0, 0, st.w, st.h);
    if (st.bg !== "none") {
      ctx.fillStyle = st.bg;
      ctx.fillRect(0, 0, st.w, st.h);
    }
    ctx.drawImage(off, 0, 0);
  }

  function prepareCut(img) {
    const st = TOOL.cut;
    const scale = Math.min(1, 600 / Math.max(img.width, img.height));
    st.w = Math.max(1, Math.round(img.width * scale));
    st.h = Math.max(1, Math.round(img.height * scale));
    const cv = $("cutCanvas");
    cv.width = st.w;
    cv.height = st.h;
    const ctx = cv.getContext("2d");
    ctx.drawImage(img, 0, 0, st.w, st.h);
    st.data = ctx.getImageData(0, 0, st.w, st.h).data;
    const res = cutoutAlpha(st.data, st.w, st.h, st.tol);
    st.alpha = res.alpha;
    setToolEmpty("cutEmpty", false);
    renderCut();
  }

  /* 证件照：用五官几何把头部放到标准位置，再换底色 */
  function renderIdPhoto() {
    const st = TOOL.id;
    const cv = $("idCanvas");
    const ctx = cv.getContext("2d");
    cv.width = st.w;
    cv.height = st.h;
    ctx.fillStyle = st.bg;
    ctx.fillRect(0, 0, st.w, st.h);
    if (!st.img) return;

    const sw = Math.min(560, st.img.width);
    const sh = Math.max(1, Math.round(st.img.height * sw / st.img.width));
    const tmp = document.createElement("canvas");
    tmp.width = sw;
    tmp.height = sh;
    const tctx = tmp.getContext("2d");
    tctx.drawImage(st.img, 0, 0, sw, sh);
    const data = tctx.getImageData(0, 0, sw, sh).data;
    const mask = buildMask(data, sw, sh);
    const g = detectPhotoGeom(data, mask, sw, sh);

    const faceH = Math.max(30, g.faceBottom - g.faceTop);
    const headTop = g.faceTop - faceH * 0.34;
    const headH = (g.faceBottom - headTop) * 1.16;
    const k = (st.h * 0.7) / headH;
    const dw = sw * k, dh = sh * k;
    const dx = st.w / 2 - g.cx * k;
    const dy = st.h * 0.44 - ((headTop + g.faceBottom) / 2) * k;

    const cut = cutoutAlpha(data, sw, sh, 42);
    if (cut.ratio > 0.03 && cut.ratio < 0.92) {
      const lay = document.createElement("canvas");
      lay.width = sw;
      lay.height = sh;
      const lctx = lay.getContext("2d");
      const buf = lctx.createImageData(sw, sh);
      buf.data.set(data);
      for (let i = 0; i < cut.alpha.length; i++) buf.data[i * 4 + 3] = Math.round(cut.alpha[i] * 255);
      lctx.putImageData(buf, 0, 0);
      ctx.drawImage(lay, 0, 0, sw, sh, dx, dy, dw, dh);
    } else {
      ctx.drawImage(st.img, dx, dy, dw, dh);
    }
    setToolEmpty("idEmpty", false);
  }

  /* 拼图：按布局切格，每张图居中裁切填满 */
  function renderCollage() {
    const st = TOOL.col;
    const cv = $("colCanvas");
    const ctx = cv.getContext("2d");
    const n = st.imgs.length;
    setToolEmpty("colEmpty", n === 0);
    if (!n) {
      cv.width = 600;
      cv.height = 600;
      ctx.clearRect(0, 0, 600, 600);
      return;
    }

    let layout = st.layout;
    if (layout === "auto") {
      layout = n <= 2 ? "h" : n === 3 ? "v" : n === 4 ? "grid2" : "grid3";
    }

    let cols, rows, W, H;
    if (layout === "h" && n <= 4) {
      cols = n; rows = 1; W = 1200; H = 800;
    } else if (layout === "v") {
      cols = 1; rows = n; W = 800; H = 1200;
    } else if (layout === "grid2") {
      cols = 2; rows = 2; W = 1000; H = 1000;
    } else {
      cols = 3;
      rows = Math.ceil(n / 3);
      W = 1080;
      H = Math.round(1080 * rows / 3);
    }

    cv.width = W;
    cv.height = H;
    ctx.fillStyle = "#0b0d13";
    ctx.fillRect(0, 0, W, H);

    const gap = st.gap;
    const cw = (W - gap * (cols + 1)) / cols;
    const ch = (H - gap * (rows + 1)) / rows;
    st.imgs.forEach((img, i) => {
      const r = Math.floor(i / cols);
      const c = i % cols;
      drawCover(ctx, img, gap + c * (cw + gap), gap + r * (ch + gap), cw, ch, st.radius);
    });
  }

  function updateColCount() {
    const n = TOOL.col.imgs.length;
    $("colCount").textContent = n
      ? "已选 " + n + " 张，同一张图会自动居中裁切填满格子。"
      : "已选 0 张，最多 9 张，添加后自动拼贴。";
  }

  /* ---------- AI 美妆：OpenMakeupSDK（MediaPipe FaceMesh + WebGL） ---------- */
  const MK_CDN = "https://fastly.jsdelivr.net/npm";
  const MK_SDK_URL = MK_CDN + "/open-makeup-sdk@0.1.0/src/index.js";
  const MK_ASSETS = MK_CDN + "/open-makeup-sdk@0.1.0/assets";
  const MK_MP_BASE = MK_CDN + "/@mediapipe/face_mesh@0.4.1633559619";

  const MKSDK = {
    loading: null, mk: null, video: null, canvas: null, src: null, srcCtx: null,
    stream: null, img: null, cat: "lipstick", want: false, drawTimer: null
  };

  const MK_COLORS = {
    lipstick: [["玫瑰", "#c96a75"], ["正红", "#d02b3f"], ["豆沙", "#b97a72"], ["蜜桃", "#e58f86"], ["莓果", "#8e2748"]],
    eyeshadow: [["大地", "#b9835f"], ["香槟", "#e0bfa0"], ["粉调", "#d98fa3"], ["紫调", "#8f6fb5"], ["蓝灰", "#6c7f99"]],
    blush: [["蜜桃", "#f3a493"], ["玫瑰", "#e07a86"], ["奶杏", "#f0b790"], ["紫霞", "#c08ad0"]],
    eyeliner: [["黑色", "#111111"], ["深棕", "#4a3226"]],
    mascara: [["黑色", "#111111"], ["深棕", "#4a3226"]]
  };

  function setMkHint(text) {
    const el = $("mkHint");
    if (el) el.textContent = text;
  }

  function loadScriptOnce(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.crossOrigin = "anonymous";
      s.onload = () => resolve();
      s.onerror = () => reject(new Error("MediaPipe 脚本加载失败"));
      document.head.appendChild(s);
    });
  }

  function waitFor(fn, timeout) {
    return new Promise((resolve, reject) => {
      const t0 = performance.now();
      const tick = () => {
        if (fn()) return resolve();
        if (performance.now() - t0 > timeout) return reject(new Error("模型材质加载超时"));
        setTimeout(tick, 120);
      };
      tick();
    });
  }

  /* 静态照片伪装成摄像头：把源画布 captureStream 接到 video */
  class PhotoCamera {
    constructor(video, opts) {
      this.video = video;
      this.opts = opts;
      this.on = false;
    }
    async start() {
      this.on = true;
      const loop = async () => {
        if (!this.on) return;
        try {
          if (this.video.readyState >= 2) await this.opts.onFrame();
        } catch (err) { /* 单帧失败不打断循环 */ }
        requestAnimationFrame(loop);
      };
      loop();
    }
    stop() { this.on = false; }
  }

  function ensureMakeupSDK() {
    if (MKSDK.loading) return MKSDK.loading;
    MKSDK.loading = (async () => {
      setMkHint("正在加载 MediaPipe 模型（约 10 MB）…");
      if (!window.FaceMesh) await loadScriptOnce(MK_MP_BASE + "/face_mesh.js");
      window.Camera = PhotoCamera;
      const { OpenMakeup } = await import(MK_SDK_URL);
      const mk = new OpenMakeup({
        video: MKSDK.video,
        renderCanvas: MKSDK.canvas,
        assetsBaseUrl: MK_ASSETS,
        mediapipeBaseUrl: MK_MP_BASE
      });
      await mk.init();
      const prev = $("mkPreview");
      if (prev) prev.hidden = true;
      await waitFor(() => mk.engine && mk.engine.lipsMat && mk.engine.blushMat && mk.engine.eyeShadowMat, 12000);
      /* 在 SDK 渲染回调里直接取 WebGL 画布，避免透明缓冲区导出空白 */
      const fm = mk.engine._faceMesh;
      const orig = mk.engine._onResults;
      fm.onResults(res => {
        orig(res);
        if (MKSDK.want && res.multiFaceLandmarks && res.multiFaceLandmarks.length) {
          MKSDK.want = false;
          const a = document.createElement("a");
          a.download = "makeup.png";
          a.href = MKSDK.canvas.toDataURL("image/png");
          document.body.appendChild(a);
          a.click();
          a.remove();
          setMkHint("已导出带妆照。");
        }
      });
      MKSDK.mk = mk;
      setMkHint("模型已就绪，选一个颜色开始上妆。");
      return mk;
    })().catch(err => {
      MKSDK.loading = null;
      setMkHint("模型加载失败：" + err.message + "，请检查网络后重试。");
      throw err;
    });
    return MKSDK.loading;
  }

  function drawMakeupSource() {
    if (!MKSDK.img || !MKSDK.srcCtx) return;
    const W = 420, H = 520;
    const img = MKSDK.img;
    const s = Math.max(W / img.width, H / img.height);
    const w = img.width * s, h = img.height * s;
    MKSDK.srcCtx.clearRect(0, 0, W, H);
    MKSDK.srcCtx.drawImage(img, (W - w) / 2, (H - h) / 2, w, h);
  }

  async function prepareMakeupPhoto(img) {
    MKSDK.img = img;
    if (!MKSDK.src) {
      MKSDK.src = document.createElement("canvas");
      MKSDK.src.width = 420;
      MKSDK.src.height = 520;
      MKSDK.src.style.display = "none";
      document.body.appendChild(MKSDK.src);
      MKSDK.srcCtx = MKSDK.src.getContext("2d");
    }
    drawMakeupSource();
    const prev = $("mkPreview");
    if (prev) {
      prev.src = MKSDK.src.toDataURL("image/jpeg", 0.92);
      prev.hidden = false;
    }
    setToolEmpty("mkEmpty", false);
    if (!MKSDK.drawTimer) {
      MKSDK.drawTimer = setInterval(drawMakeupSource, 180);
    }
    if (!MKSDK.src.captureStream) {
      setMkHint("当前浏览器不支持 canvas 视频流，请用最新版 Chrome / Edge 或 Safari。");
      return;
    }
    if (!MKSDK.stream) {
      MKSDK.stream = MKSDK.src.captureStream(15);
      MKSDK.video.srcObject = MKSDK.stream;
      try {
        await MKSDK.video.play();
      } catch (err) { /* 部分浏览器需要用户手势，点颜色时会再试 */ }
    }
    try {
      await ensureMakeupSDK();
    } catch (err) { /* 提示已在 ensure 里给出，保留照片预览 */ }
  }

  function renderMkColors() {
    const row = $("mkColorRow");
    if (!row) return;
    row.innerHTML = "";
    const none = document.createElement("button");
    none.type = "button";
    none.className = "swatch none active";
    none.textContent = "无";
    none.setAttribute("data-color", "none");
    none.setAttribute("aria-label", "清除这个部位");
    row.appendChild(none);
    (MK_COLORS[MKSDK.cat] || []).forEach(pair => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "swatch";
      b.style.setProperty("--c", pair[1]);
      b.setAttribute("data-color", pair[1]);
      b.setAttribute("aria-label", pair[0]);
      row.appendChild(b);
    });
  }

  function initMakeupTool() {
    if (!$("mkInput")) return;
    MKSDK.video = $("mkVideo");
    MKSDK.canvas = $("mkCanvas");
    renderMkColors();

    const mkInput = $("mkInput");
    if (mkInput) {
      const label = mkInput.closest("label");
      if (label) {
        label.addEventListener("click", e => {
          if (e.target === mkInput) return;
          e.preventDefault();
          mkInput.click();
        });
      }
    }

    $("mkInput").addEventListener("change", async e => {
      const f = e.target.files && e.target.files[0];
      e.target.value = "";
      if (!f) return;
      try {
        setMkHint("正在读取照片…");
        await prepareMakeupPhoto(await loadImageFile(f));
      } catch (err) {
        setMkHint("图片读取失败：可能是 HEIC 等不支持的格式，请转成 JPG / PNG 后重试。");
      }
    });

    $("mkCatRow").querySelectorAll(".chip").forEach(chip => {
      chip.addEventListener("click", () => {
        $("mkCatRow").querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
        chip.classList.add("active");
        MKSDK.cat = chip.getAttribute("data-cat") || "lipstick";
        renderMkColors();
      });
    });

    $("mkColorRow").addEventListener("click", async e => {
      const b = e.target.closest(".swatch");
      if (!b) return;
      if (!MKSDK.img) { setMkHint("请先上传一张正脸照片。"); return; }
      $("mkColorRow").querySelectorAll(".swatch").forEach(s => s.classList.remove("active"));
      b.classList.add("active");
      const color = b.getAttribute("data-color");
      const finish = MKSDK.cat === "lipstick" ? "glossy" : MKSDK.cat === "eyeshadow" ? "shimmer" : "matte";
      try {
        if (MKSDK.video && MKSDK.video.paused) {
          try { await MKSDK.video.play(); } catch (err) {}
        }
        const mk = await ensureMakeupSDK();
        if (color === "none") {
          mk.clear(MKSDK.cat);
          setMkHint("已清除这个部位。");
        } else {
          await mk.apply(MKSDK.cat, { color, finish });
          setMkHint("已上妆，稍等片刻看效果。");
        }
      } catch (err) {
        setMkHint("上妆失败：" + err.message);
      }
    });

    $("mkSave").addEventListener("click", () => {
      if (!MKSDK.img || !MKSDK.mk) { setMkHint("请先上传照片并等待模型就绪。"); return; }
      MKSDK.want = true;
      setMkHint("正在生成带妆照…");
      setTimeout(() => {
        if (MKSDK.want) {
          MKSDK.want = false;
          setMkHint("没有检测到人脸，请换一张正脸、无遮挡的照片。");
        }
      }, 4000);
    });
  }

  function initTools() {
    if (!$("cutInput")) return;
    initMakeupTool();

    /* 抠图 */
    $("cutInput").addEventListener("change", async e => {
      const f = e.target.files && e.target.files[0];
      e.target.value = "";
      if (!f) return;
      try {
        prepareCut(await loadImageFile(f));
      } catch (err) {
        alert("图片读取失败，请换一张 JPG / PNG 试试。");
      }
    });

    $("cutTol").addEventListener("input", e => {
      const v = +e.target.value;
      $("cutTolOut").textContent = v;
      TOOL.cut.tol = v;
      if (!TOOL.cut.data) return;
      clearTimeout(TOOL.cut.timer);
      TOOL.cut.timer = setTimeout(() => {
        TOOL.cut.alpha = cutoutAlpha(TOOL.cut.data, TOOL.cut.w, TOOL.cut.h, v).alpha;
        renderCut();
      }, 120);
    });

    const bindToolSwatches = (rowId, group, after) => {
      const row = document.getElementById(rowId);
      if (!row) return;
      row.querySelectorAll(".swatch").forEach(sw => {
        sw.addEventListener("click", () => {
          row.querySelectorAll(".swatch").forEach(s => s.classList.remove("active"));
          sw.classList.add("active");
          TOOL[group].bg = sw.getAttribute("data-bg") || "none";
          after();
        });
      });
    };
    bindToolSwatches("cutBgRow", "cut", renderCut);

    $("cutSave").addEventListener("click", () => {
      if (!TOOL.cut.data) { alert("请先上传一张图片。"); return; }
      downloadCanvas($("cutCanvas"), "cutout.png");
    });

    /* 证件照 */
    $("idInput").addEventListener("change", async e => {
      const f = e.target.files && e.target.files[0];
      e.target.value = "";
      if (!f) return;
      try {
        TOOL.id.img = await loadImageFile(f);
        renderIdPhoto();
      } catch (err) {
        alert("图片读取失败，请换一张 JPG / PNG 试试。");
      }
    });

    $("idSizeRow").querySelectorAll(".chip").forEach(chip => {
      chip.addEventListener("click", () => {
        $("idSizeRow").querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
        chip.classList.add("active");
        TOOL.id.w = +chip.getAttribute("data-w");
        TOOL.id.h = +chip.getAttribute("data-h");
        renderIdPhoto();
      });
    });
    bindToolSwatches("idBgRow", "id", renderIdPhoto);

    $("idSave").addEventListener("click", () => {
      if (!TOOL.id.img) { alert("请先上传一张正脸照片。"); return; }
      downloadCanvas($("idCanvas"), "id-photo.png");
    });

    /* 拼图 */
    $("colInput").addEventListener("change", async e => {
      const files = Array.from(e.target.files || []).slice(0, 9 - TOOL.col.imgs.length);
      e.target.value = "";
      if (!files.length) return;
      try {
        const imgs = await Promise.all(files.map(loadImageFile));
        TOOL.col.imgs.push(...imgs);
        updateColCount();
        renderCollage();
      } catch (err) {
        alert("有图片读取失败，请换 JPG / PNG 再试。");
      }
    });

    $("colLayoutRow").querySelectorAll(".chip").forEach(chip => {
      chip.addEventListener("click", () => {
        $("colLayoutRow").querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
        chip.classList.add("active");
        TOOL.col.layout = chip.getAttribute("data-layout") || "auto";
        renderCollage();
      });
    });

    $("colGap").addEventListener("input", e => {
      TOOL.col.gap = +e.target.value;
      $("colGapOut").textContent = e.target.value;
      renderCollage();
    });
    $("colRadius").addEventListener("input", e => {
      TOOL.col.radius = +e.target.value;
      $("colRadiusOut").textContent = e.target.value;
      renderCollage();
    });

    $("colClear").addEventListener("click", () => {
      TOOL.col.imgs = [];
      updateColCount();
      renderCollage();
    });

    $("colSave").addEventListener("click", () => {
      if (!TOOL.col.imgs.length) { alert("请先添加图片。"); return; }
      downloadCanvas($("colCanvas"), "collage.png");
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
    bindStickerGestures();
    bindNav();
    bindMotion();
    initTools();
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
