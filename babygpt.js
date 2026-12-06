// Baby GPT, running in the browser.
// A plain-JS forward pass of the character-level transformer from
// github.com/pranavsaranaway/baby-gpt. No libraries, no server: the weights are
// loaded from babygpt-weights.js and every matrix multiply happens right here.

(function () {
  // ---------- weights ----------

  // float16 -> float32 lookup table (weights ship as float16 to halve the download)
  function half2floatTable() {
    const table = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1;
      const e = (h >> 10) & 0x1f;
      const f = h & 0x3ff;
      if (e === 0) table[h] = s * Math.pow(2, -14) * (f / 1024);
      else if (e === 31) table[h] = f ? NaN : s * Infinity;
      else table[h] = s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return table;
  }

  function decodeWeights(meta, b64) {
    const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const halves = new Uint16Array(bytes.buffer);
    const table = half2floatTable();
    const W = {};
    for (const [name, { shape, offset }] of Object.entries(meta.tensors)) {
      const size = shape.reduce((a, b) => a * b, 1);
      const t = new Float32Array(size);
      for (let i = 0; i < size; i++) t[i] = table[halves[offset + i]];
      W[name] = t;
    }
    return W;
  }

  // ---------- math ----------

  // y = W x + b, with W stored [out, in] like nn.Linear
  function linear(x, W, b, outDim) {
    const inDim = x.length;
    const y = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let s = b ? b[o] : 0;
      const row = o * inDim;
      for (let i = 0; i < inDim; i++) s += W[row + i] * x[i];
      y[o] = s;
    }
    return y;
  }

  function layerNorm(x, g, b) {
    const n = x.length;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (x[i] - mean) ** 2;
    const inv = 1 / Math.sqrt(v / n + 1e-5);
    const y = new Float32Array(n);
    for (let i = 0; i < n; i++) y[i] = (x[i] - mean) * inv * g[i] + b[i];
    return y;
  }

  function softmax(x) {
    let max = -Infinity;
    for (const v of x) if (v > max) max = v;
    const y = new Float32Array(x.length);
    let sum = 0;
    for (let i = 0; i < x.length; i++) sum += y[i] = Math.exp(x[i] - max);
    for (let i = 0; i < x.length; i++) y[i] /= sum;
    return y;
  }

  // ---------- model ----------

  function createModel(meta, b64) {
    const W = decodeWeights(meta, b64);
    const { n_embed: C, n_head: H, n_layer: L, block_size: maxT, chars } = meta;
    const hs = C / H;
    const V = chars.length;
    const scale = Math.pow(C, -0.5); // matches the repo's `C ** -0.5`
    const stoi = new Map(chars.map((c, i) => [c, i]));
    let cache, pos;

    function reset() {
      // cache[layer][head] = { k: [], v: [] } of Float32Array(hs) per position
      cache = Array.from({ length: L }, () => Array.from({ length: H }, () => ({ k: [], v: [] })));
      pos = 0;
    }

    // Feed one token at the next position; returns logits for the token after it.
    // If `record` is given, record[layer][head] collects each position's attention row.
    function step(token, record) {
      const x = new Float32Array(C);
      for (let i = 0; i < C; i++) {
        x[i] = W["token_embedding_table.weight"][token * C + i] + W["positon_embedding_table.weight"][pos * C + i];
      }
      for (let l = 0; l < L; l++) {
        const p = `blocks.${l}.`;
        const h = layerNorm(x, W[p + "ln1.weight"], W[p + "ln1.bias"]);
        const heads = new Float32Array(C);
        for (let hd = 0; hd < H; hd++) {
          const hp = `${p}sa_heads.heads.${hd}.`;
          const q = linear(h, W[hp + "query.weight"], null, hs);
          const c = cache[l][hd];
          c.k.push(linear(h, W[hp + "key.weight"], null, hs));
          c.v.push(linear(h, W[hp + "value.weight"], null, hs));
          const scores = new Float32Array(c.k.length);
          for (let j = 0; j < c.k.length; j++) {
            let s = 0;
            for (let d = 0; d < hs; d++) s += q[d] * c.k[j][d];
            scores[j] = s * scale;
          }
          const att = softmax(scores);
          if (record) record[l][hd].push(att);
          for (let j = 0; j < att.length; j++) {
            for (let d = 0; d < hs; d++) heads[hd * hs + d] += att[j] * c.v[j][d];
          }
        }
        const sa = linear(heads, W[p + "sa_heads.proj.weight"], W[p + "sa_heads.proj.bias"], C);
        for (let i = 0; i < C; i++) x[i] += sa[i];
        const h2 = layerNorm(x, W[p + "ln2.weight"], W[p + "ln2.bias"]);
        const ff = linear(h2, W[p + "ffwd.net.0.weight"], W[p + "ffwd.net.0.bias"], 4 * C);
        for (let i = 0; i < ff.length; i++) if (ff[i] < 0) ff[i] = 0;
        const out = linear(ff, W[p + "ffwd.net.2.weight"], W[p + "ffwd.net.2.bias"], C);
        for (let i = 0; i < C; i++) x[i] += out[i];
      }
      pos++;
      const xf = layerNorm(x, W["ln_f.weight"], W["ln_f.bias"]);
      return linear(xf, W["lm_head.weight"], W["lm_head.bias"], V);
    }

    // Run a whole context through the model; returns logits after its last char.
    function prefill(ids) {
      reset();
      let logits;
      for (const id of ids.slice(-maxT)) logits = step(id);
      return logits;
    }

    // Attention weights for a whole string: result[layer][head][query] = row over keys.
    // Saves and restores the generation cache so it can run mid-generation.
    function attention(ids) {
      const saved = { cache, pos };
      const record = Array.from({ length: L }, () => Array.from({ length: H }, () => []));
      reset();
      for (const id of ids.slice(0, maxT)) step(id, record);
      ({ cache, pos } = saved);
      return record;
    }

    function sample(logits, temperature) {
      const scaled = logits.map((v) => v / temperature);
      const probs = softmax(scaled);
      let r = Math.random();
      for (let i = 0; i < probs.length; i++) {
        r -= probs[i];
        if (r <= 0) return { id: i, probs };
      }
      return { id: probs.length - 1, probs };
    }

    return {
      chars,
      maxT,
      encode: (s) => [...s].filter((c) => stoi.has(c)).map((c) => stoi.get(c)),
      decode: (ids) => ids.map((i) => chars[i]).join(""),
      prefill,
      step,
      attention,
      nLayer: L,
      nHead: H,
      sample,
      get position() {
        return pos;
      },
    };
  }

  if (typeof module !== "undefined") {
    module.exports = { createModel };
    return;
  }

  // ---------- page UI ----------

  const root = document.querySelector("section.babygpt");
  if (!root) return;

  const promptEl = root.querySelector("#babygpt-prompt");
  const outEl = root.querySelector("#babygpt-output");
  const runBtn = root.querySelector("#babygpt-run");
  const tempEl = root.querySelector("#babygpt-temp");
  const tempVal = root.querySelector("#babygpt-temp-val");
  const statusEl = root.querySelector("#babygpt-status");
  const topkEl = root.querySelector("#babygpt-topk");
  const pickerEl = root.querySelector("#babygpt-models");
  const presetsEl = root.querySelector("#babygpt-presets");
  const blurbEl = root.querySelector("#babygpt-model-blurb");
  const MAX_NEW = 500;

  // Same architecture, different training text. Each model's weights live in models/<key>.js.
  const MODELS = {
    shakespeare: {
      label: "Shakespeare",
      blurb: "Trained on ~1 MB of Shakespeare's plays.",
      presets: ["ROMEO:\n", "JULIET:\n", "KING HENRY:\n", "To be, or not to be"],
      attnText: "To be, or not to be, that is the question",
    },
    arxiv: {
      label: "ML papers",
      blurb: "Trained on 4,000 recent arXiv abstracts from NLP and machine learning. Confident, fluent, and completely made up.",
      presets: ["Abstract: We propose", "Abstract: Large language models", "Abstract: In this paper", "Abstract: We show that"],
      attnText: "We propose a novel attention method",
    },
  };

  const loaded = {}; // key -> model
  const loading = {}; // key -> Promise
  let current = "shakespeare";
  let model = null;
  let running = false;
  let runId = 0; // bumps on every new run or model switch; stale loops see it and stop

  function loadModel(key = current) {
    if (loading[key]) return loading[key];
    if (key === current) statusEl.textContent = "Loading weights…";
    loading[key] = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = `models/${key}.js`;
      s.onload = () => {
        const entry = window.BABYGPT_MODELS && window.BABYGPT_MODELS[key];
        if (!entry) return s.onerror();
        loaded[key] = createModel(entry.meta, entry.weights);
        delete window.BABYGPT_MODELS[key]; // the decoded copy is all we need
        resolve(loaded[key]);
      };
      s.onerror = () => {
        if (key === current) statusEl.textContent = "Couldn't load the model weights.";
        delete loading[key];
        reject();
      };
      document.head.appendChild(s);
    });
    return loading[key];
  }

  function renderPresets() {
    presetsEl.innerHTML = "";
    for (const prompt of MODELS[current].presets) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "babygpt-preset";
      b.textContent = prompt.trim();
      b.addEventListener("click", () => {
        promptEl.value = prompt;
        promptEl.focus();
      });
      presetsEl.appendChild(b);
    }
  }

  function renderPicker() {
    pickerEl.innerHTML = "";
    for (const [key, { label }] of Object.entries(MODELS)) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "babygpt-model" + (key === current ? " active" : "");
      b.setAttribute("aria-pressed", String(key === current));
      b.textContent = label;
      b.addEventListener("click", () => selectModel(key));
      pickerEl.appendChild(b);
    }
  }

  async function selectModel(key) {
    if (key === current && model) return;
    running = false; // stop any generation from the previous model
    runId++;
    runBtn.textContent = "Generate";
    current = key;
    model = null;
    renderPicker();
    renderPresets();
    blurbEl.textContent = MODELS[key].blurb;
    promptEl.value = MODELS[key].presets[0];
    attnInput.value = MODELS[key].attnText;
    outEl.textContent = "Press Generate to watch it write.";
    topkEl.innerHTML = "";
    try {
      const m = await loadModel(key);
      if (current !== key) return; // user switched again while this was loading
      model = m;
      statusEl.textContent = "Ready. Runs entirely in your browser.";
      initAttention();
    } catch {}
  }

  renderPicker();
  renderPresets();
  blurbEl.textContent = MODELS[current].blurb;

  // Start downloading the weights once the demo is close to the viewport.
  new IntersectionObserver((entries, obs) => {
    if (entries.some((e) => e.isIntersecting)) {
      selectModel(current);
      obs.disconnect();
    }
  }, { rootMargin: "300px" }).observe(root);

  const show = (c) => (c === "\n" ? "⏎" : c === " " ? "␣" : c);

  function renderTopK(probs, chars) {
    const top = [...probs].map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
    topkEl.innerHTML = "";
    for (const [p, i] of top) {
      const row = document.createElement("div");
      row.className = "babygpt-topk-row";
      row.innerHTML = `<span class="babygpt-topk-char"></span><span class="babygpt-topk-bar"><span></span></span><span class="babygpt-topk-p"></span>`;
      row.children[0].textContent = show(chars[i]);
      row.children[1].firstChild.style.width = `${(p * 100).toFixed(1)}%`;
      row.children[2].textContent = `${(p * 100).toFixed(0)}%`;
      topkEl.appendChild(row);
    }
  }

  tempEl.addEventListener("input", () => (tempVal.textContent = Number(tempEl.value).toFixed(1)));

  async function generate() {
    if (running) {
      running = false; // acts as Stop
      return;
    }
    let model;
    try {
      model = await loadModel(); // local copy: a model switch mid-run can't swap it out
    } catch {
      return;
    }
    const ids = model.encode(promptEl.value || "\n");
    if (!ids.length) ids.push(model.encode("\n")[0]);
    const prompt = model.decode(ids);
    outEl.innerHTML = "";
    const promptSpan = document.createElement("span");
    promptSpan.className = "babygpt-prompt-text";
    promptSpan.textContent = prompt;
    const genSpan = document.createElement("span");
    outEl.append(promptSpan, genSpan);

    running = true;
    const runKey = current;
    const myRun = ++runId;
    runBtn.textContent = "Stop";
    statusEl.textContent = "Generating…";
    let logits = model.prefill(ids);
    let context = ids.slice();
    let produced = 0;

    const tick = () => {
      if (myRun !== runId) return; // superseded by a newer run or a model switch
      if (!running || produced >= MAX_NEW) return finish();
      // a few characters per frame keeps it smooth without hogging the main thread
      for (let n = 0; n < 3 && produced < MAX_NEW; n++) {
        const { id, probs } = model.sample(logits, Number(tempEl.value));
        if (n === 0) renderTopK(probs, model.chars);
        genSpan.textContent += model.chars[id];
        context.push(id);
        produced++;
        // context window full: slide it and rebuild the cache
        logits = model.position >= model.maxT ? model.prefill(context.slice(-model.maxT / 2)) : model.step(id);
      }
      outEl.scrollTop = outEl.scrollHeight;
      requestAnimationFrame(tick);
    };

    function finish() {
      running = false;
      runBtn.textContent = "Generate";
      if (current === runKey) statusEl.textContent = `Done: ${produced} characters, one at a time.`;
    }

    requestAnimationFrame(tick);
  }

  runBtn.addEventListener("click", generate);
  promptEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) generate();
  });

  // ---------- attention heatmap ----------

  const attnInput = root.querySelector("#attn-input");
  const headsEl = root.querySelector("#attn-heads");
  const descEl = root.querySelector("#attn-desc");
  const stripEl = root.querySelector("#attn-strip");
  const gridEl = root.querySelector("#attn-grid");
  let attn = null; // [layer][head][query][key]
  let text = "";
  let layer = 0;
  let head = 0;
  let query = 0;

  // Shade with the accent color; sqrt makes small weights visible without washing out big ones.
  const shade = (w) => `rgba(223, 109, 20, ${Math.sqrt(w).toFixed(3)})`;
  const pct = (w) => `${Math.round(w * 100)}%`;

  // Describe a head from its actual weights: how far back does it usually look?
  function describeHead(rows) {
    const counts = {};
    let peak = 0;
    const from = Math.min(3, rows.length - 1); // skip the first few, they have little to look at
    for (let q = from; q < rows.length; q++) {
      const row = rows[q];
      const k = row.indexOf(Math.max(...row));
      counts[q - k] = (counts[q - k] || 0) + 1;
      peak += row[k];
    }
    const n = rows.length - from;
    const [offset, hits] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    const where =
      offset === "0" ? "itself" : offset === "1" ? "the previous character" : `the character ${offset} back`;
    const focus = peak / n > 0.6 ? "sharply focused" : "spread over nearby characters";
    return `Most often looks at ${where} (${Math.round((hits / n) * 100)}% of rows), ${focus}.`;
  }

  function renderHeads() {
    headsEl.innerHTML = "";
    for (let l = 0; l < model.nLayer; l++) {
      for (let h = 0; h < model.nHead; h++) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "babygpt-preset" + (l === layer && h === head ? " active" : "");
        b.setAttribute("aria-pressed", String(l === layer && h === head));
        b.textContent = `Layer ${l + 1} · Head ${h + 1}`;
        b.addEventListener("click", () => {
          layer = l;
          head = h;
          renderHeads();
          renderAttention();
        });
        headsEl.appendChild(b);
      }
    }
  }

  function selectQuery(q) {
    query = q;
    const row = attn[layer][head][q];
    stripEl.querySelectorAll(".attn-char").forEach((el, k) => {
      el.style.background = k <= q ? shade(row[k]) : "transparent";
      el.classList.toggle("is-query", k === q);
      el.classList.toggle("is-future", k > q);
    });
    gridEl.querySelectorAll(".attn-row").forEach((el, r) => el.classList.toggle("is-query", r === q));
    const best = row.indexOf(Math.max(...row));
    descEl.innerHTML = "";
    const line1 = document.createElement("span");
    line1.textContent = describeHead(attn[layer][head]);
    const line2 = document.createElement("strong");
    line2.textContent = `“${show(text[q])}” at position ${q + 1} looks most at “${show(text[best])}” (${pct(row[best])}).`;
    descEl.append(line1, document.createElement("br"), line2);
  }

  function renderAttention() {
    const rows = attn[layer][head];
    const T = text.length;

    stripEl.innerHTML = "";
    [...text].forEach((c, k) => {
      const s = document.createElement("button");
      s.type = "button";
      s.className = "attn-char";
      s.textContent = c === " " ? " " : c;
      s.title = `Position ${k + 1}`;
      s.addEventListener("click", () => selectQuery(k));
      stripEl.appendChild(s);
    });

    gridEl.innerHTML = "";
    gridEl.style.setProperty("--cols", T);
    const corner = document.createElement("span");
    corner.className = "attn-label";
    gridEl.appendChild(corner);
    for (let k = 0; k < T; k++) {
      const lab = document.createElement("span");
      lab.className = "attn-label";
      lab.textContent = show(text[k]);
      gridEl.appendChild(lab);
    }
    for (let q = 0; q < T; q++) {
      const row = document.createElement("div");
      row.className = "attn-row";
      row.addEventListener("click", () => selectQuery(q));
      const lab = document.createElement("span");
      lab.className = "attn-label";
      lab.textContent = show(text[q]);
      row.appendChild(lab);
      for (let k = 0; k < T; k++) {
        const cell = document.createElement("span");
        cell.className = "attn-cell";
        if (k <= q) {
          cell.style.background = shade(rows[q][k]);
          cell.title = `“${show(text[q])}” → “${show(text[k])}”: ${pct(rows[q][k])}`;
        }
        row.appendChild(cell);
      }
      gridEl.appendChild(row);
    }
    selectQuery(Math.min(query, T - 1));
  }

  function updateAttention() {
    const ids = model.encode(attnInput.value);
    if (!ids.length) return;
    text = model.decode(ids);
    attn = model.attention(ids);
    query = text.length - 1;
    renderAttention();
  }

  let attnTimer;
  attnInput.addEventListener("input", () => {
    clearTimeout(attnTimer);
    attnTimer = setTimeout(() => model && updateAttention(), 150);
  });

  // Called by loadModel() once the weights are in.
  function initAttention() {
    renderHeads();
    updateAttention();
  }
})();
