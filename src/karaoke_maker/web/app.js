"use strict";
const $ = (id) => document.getElementById(id);
const VOLUMES = ["backing", "lead", "guide"];
const SCALE_HOP = 50; // gap values a second
let song = null; // what the server last said about the open song
let lines = []; // its timed lyrics, as edited here
let job = null;

// ---------- talking to the server
async function api(path, options = {}) {
  const reply = await fetch("/api/" + path, { ...options, headers: { "X-Karaoke": "1" } });
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(data.error || "Something went wrong");
  return data;
}
const at = (name, rest = "") => "songs/" + encodeURIComponent(name) + rest;
function complain(error) {
  $("message").textContent = error ? error.message || String(error) : "";
  $("message").hidden = !error;
}
/** Runs something that may fail, and shows why if it does. */
const attempt = (fn) => async (...args) => {
  complain(null);
  try { return await fn(...args); } catch (error) { complain(error); }
};
const clock = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

addEventListener("error", (event) => complain(event.error || event.message));
addEventListener("unhandledrejection", (event) => complain(event.reason));
const pause = (ms) => new Promise((done) => setTimeout(done, ms));

// ---------- live mix: the separated tracks play together, each with its own volume
const player = {
  context: null, raw: null, plan: "", buffers: null, gains: {}, sources: [], from: 0, began: 0, playing: false, duration: 0, loading: 0, starting: 0, scale: 1,

  async load(name, scale) {
    const ticket = ++this.loading;
    this.stop();
    this.buffers = this.raw = null;
    this.from = 0;
    // Only decodes; the sound itself is opened by a click (see wake).
    const decoder = new OfflineAudioContext(2, 1, 44100);
    const [band, backing, lead] = await Promise.all(["band", "backing", "lead"].map(async (part) => {
      const reply = await fetch("/api/" + at(name, "/sound/" + part));
      if (!reply.ok) throw new Error("The sound could not be loaded");
      return decoder.decodeAudioData(await reply.arrayBuffer());
    }));
    if (ticket !== this.loading) return false;
    this.raw = { band, backing, lead };
    this.plan = "";
    this.duration = band.duration;
    this.scale = scale;
    this.setVolumes();
    await this.remix(name);
    return ticket === this.loading;
  },
  /** Opens the sound. Browsers keep it silent unless this happens during a click or key press. */
  wake() {
    if (this.context) return;
    this.context = new AudioContext();
    this.gains = {};
    for (const part of ["band", "backing", "lead", "guide"]) {
      this.gains[part] = new GainNode(this.context, { gain: 0 });
      this.gains[part].connect(this.context.destination);
    }
    this.setVolumes();
  },
  setVolumes() {
    if (!this.context) return;
    const { backing, lead, guide } = volumes();
    const wanted = { band: 1, backing, lead, guide: Math.max(0, guide - lead) };
    for (const [part, v] of Object.entries(wanted)) this.gains[part].gain.setTargetAtTime(v / this.scale, this.context.currentTime, 0.02);
  },
  /**
   * Makes the lead, backing and guide as the video will have them: voices move between lead and backing where the lyrics
   * say so, and the guide is the lead where the band stops (which depends on the backing volume).
   */
  async remix(name) {
    const { backing } = volumes();
    const plan = await api(at(name, "/mix?backing=" + backing));
    if (!this.raw || !song || song.name !== name || backing !== volumes().backing) return;
    const key = JSON.stringify(plan);
    if (key === this.plan) return;
    this.plan = key;
    const { band, lead: a, backing: b } = this.raw;
    const fresh = () => new AudioBuffer({ numberOfChannels: 2, length: a.length, sampleRate: a.sampleRate });
    const next = { band, backing: fresh(), lead: fresh(), guide: fresh() };
    const hop = a.sampleRate / SCALE_HOP, last = plan.gaps.length - 1;
    for (let c = 0; c < 2; c++) {
      const from = [a, b].map((x) => x.getChannelData(c));
      const to = [next.lead, next.backing, next.guide].map((x) => x.getChannelData(c));
      for (let i = 0; i < a.length; i++) {
        const x = Math.max(0, i / hop - 0.5), k = Math.min(Math.floor(x), last), k2 = Math.min(k + 1, last), part = x - k;
        const value = (v) => (v[k] === v[k2] ? v[k] : v[k] + (v[k2] - v[k]) * part);
        const up = value(plan.toLead), down = value(plan.toBacking), gap = value(plan.gaps);
        to[0][i] = from[0][i] * (1 - down) + from[1][i] * up;
        to[1][i] = from[1][i] * (1 - up) + from[0][i] * down;
        to[2][i] = to[0][i] * gap;
      }
    }
    this.buffers = next;
    if (this.playing) this.play(this.now());
  },
  now() {
    if (!this.playing || !this.context) return this.from;
    return Math.min(this.duration, this.from + Math.max(0, this.context.currentTime - this.began));
  },
  play(t = this.now()) {
    return this.begin(t).catch((error) => { this.stop(); complain(error); });
  },
  async begin(t) {
    if (!this.buffers) return;
    this.stop();
    const ticket = this.starting;
    this.from = t >= this.duration - 0.05 ? 0 : Math.max(0, t);
    $("video").pause();
    this.wake();
    const { context } = this;
    if (context.state !== "running") {
      $("play").textContent = "Starting…";
      await Promise.race([context.resume(), pause(3000)]);
      if (ticket !== this.starting) return; // paused, or started elsewhere, in the meantime
      if (context.state !== "running") this.giveUp();
    }
    this.began = context.currentTime + 0.03;
    this.sources = Object.entries(this.buffers).map(([part, buffer]) => {
      const source = new AudioBufferSourceNode(context, { buffer });
      source.connect(this.gains[part]);
      source.start(this.began, this.from);
      return source;
    });
    this.playing = true;
    $("play").textContent = "Pause";
    // A device that is not really playing leaves the clock standing still.
    await pause(1500);
    if (ticket === this.starting && context.currentTime < this.began) this.giveUp();
  },
  giveUp() {
    this.context.close().catch(() => {});
    this.context = null; // the next click starts afresh
    throw new Error("The browser did not start the sound. Press Play again; if that fails, check that this site is allowed to play sound and that your sound output works.");
  },
  stop() {
    this.from = this.now();
    this.starting++;
    for (const source of this.sources) source.stop();
    this.sources = [];
    this.playing = false;
    if (this.buffers) $("play").textContent = "Play";
  },
  seek(t) {
    if (this.playing) this.play(t);
    else this.from = Math.min(this.duration, Math.max(0, t));
  },
};
const volumes = () => Object.fromEntries(VOLUMES.map((id) => [id, Number($(id).value)]));
function showVolumes() {
  for (const id of VOLUMES) $(id).parentElement.querySelector("output").textContent = Math.round($(id).value * 100) + "%";
}

// ---------- the waveform strip: the lead vocal and the words around the current moment
const SPAN = 12; // seconds shown
function drawWave(t) {
  const canvas = $("wave"), ratio = devicePixelRatio || 1;
  const w = canvas.clientWidth, h = 110;
  if (!w) return;
  if (canvas.width !== Math.round(w * ratio)) { canvas.width = Math.round(w * ratio); canvas.height = h * ratio; }
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, w, h);
  const left = t - SPAN / 3, x = (s) => ((s - left) / SPAN) * w;
  const current = lineAt(t);
  lines.forEach((words, i) => {
    const a = x(words[0].start), b = x(endOf(words));
    if (b < 0 || a > w) return;
    g.fillStyle = i === current ? "#4a3c8f" : "#2c2554";
    g.fillRect(a, 0, Math.max(2, b - a), h);
  });
  if (player.buffers) {
    const data = player.buffers.lead.getChannelData(0), rate = player.buffers.lead.sampleRate, per = (SPAN / w) * rate;
    g.fillStyle = "#8f83cf";
    for (let px = 0; px < w; px++) {
      const from = Math.floor((left * rate) + px * per);
      if (from < 0 || from >= data.length) continue;
      let peak = 0;
      for (let i = from; i < Math.min(data.length, from + per); i += 8) peak = Math.max(peak, Math.abs(data[i]));
      const size = Math.max(1, peak * 2.2 * 70);
      g.fillRect(px, 68 - size / 2, 1, size);
    }
  }
  g.font = "12px system-ui, sans-serif";
  let free = -Infinity;
  for (const words of lines) for (const word of words) {
    const a = x(word.start);
    if (a < -80 || a > w) continue;
    g.fillStyle = word.start <= t ? "#ffcd3c" : "#f2effc";
    g.fillRect(a, 20, 1, h - 20);
    if (a >= free) { const shown = word.text.replace(/[{}]/g, ""); g.fillText(shown, a + 2, 14); free = a + g.measureText(shown).width + 7; }
  }
  g.fillStyle = "#ffffff";
  g.fillRect(w / 3 - 1, 0, 2, h);
}

// ---------- timed lines
const endOf = (words) => Math.max(...words.map((w) => w.end));
const textOf = (words) => words.map((w) => w.text).join(" ");
function lineAt(t) {
  let found = -1;
  lines.forEach((words, i) => { if (words[0].start <= t + 0.01) found = i; });
  return found;
}
function spread(text, start, end) {
  const parts = text.split(/\s+/).filter(Boolean), total = parts.reduce((n, p) => n + p.length + 1, 0);
  let t = start;
  return parts.map((p) => { const from = t; t += ((end - start) * (p.length + 1)) / total; return { start: from, end: t, text: p }; });
}
function shift(words, by) {
  const move = Math.max(by, -words[0].start);
  for (const w of words) { w.start += move; w.end += move; }
}
/** Who sings a line, as its brackets say: {lead}, (backing), or "" for left to the model. */
function voiceOf(words) {
  const text = textOf(words);
  if (/^\{[^{}]*\}$/.test(text)) return "lead";
  if (/^\([^()]*\)$/.test(text)) return "backing";
  return /[{}()]/.test(text) ? "some" : "";
}
function setVoice(words, voice) {
  const was = voiceOf(words);
  for (const w of words) w.text = w.text.replace(voice === "backing" || (voice === "" && was !== "some") ? /[{}()]/g : /[{}]/g, "") || "–";
  const [open, close] = { lead: "{}", backing: "()" }[voice] ?? ["", ""];
  words[0].text = open + words[0].text;
  words.at(-1).text += close;
}
let saving = Promise.resolve(), saveTimer = 0;
function saveLinesSoon() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(flushLines, 500);
}
/** Saves edits still waiting, and resolves once they are stored. */
function flushLines() {
  if (saveTimer) {
    clearTimeout(saveTimer);
    saveTimer = 0;
    const { name } = song, body = JSON.stringify(lines);
    saving = saving.catch(() => {}).then(async () => {
      const next = await api(at(name, "/lines"), { method: "PUT", body });
      if (song?.name !== name) return;
      show(next);
      if (player.raw) await player.remix(name);
    });
    saving.catch(complain);
  }
  return saving;
}
function changed(index) {
  const line = lines[index];
  lines.sort((a, b) => a[0].start - b[0].start);
  drawLines();
  saveLinesSoon();
  return lines.indexOf(line);
}
function drawLines() {
  const list = $("lines"), top = list.scrollTop;
  list.replaceChildren(...lines.map((words, i) => {
    const row = document.createElement("li");
    const button = (label, title, fn) => {
      const b = document.createElement("button");
      b.textContent = label; b.title = title; b.setAttribute("aria-label", `${title}: ${textOf(words)}`);
      b.onclick = fn;
      return b;
    };
    const start = button(clock(words[0].start) + "." + Math.floor((words[0].start % 1) * 10), "Play from this line", () => player.play(Math.max(0, words[0].start - 0.6)));
    const text = document.createElement("input");
    text.value = textOf(words);
    text.setAttribute("aria-label", "Words of this line");
    text.onchange = () => {
      const parts = text.value.trim().split(/\s+/).filter(Boolean);
      if (!parts.length) { text.value = textOf(words); return; }
      // A corrected spelling keeps the timing; a different number of words shares out the line's time.
      if (parts.length === words.length) parts.forEach((p, k) => { words[k].text = p; });
      else lines[i] = spread(text.value, words[0].start, Math.max(endOf(words), words[0].start + 0.5));
      changed(i);
    };
    const voice = document.createElement("select");
    voice.setAttribute("aria-label", "Who sings: " + textOf(words));
    const now = voiceOf(words);
    for (const [value, label] of [["", "Auto"], ["lead", "Lead"], ["backing", "Backing"], ...(now === "some" ? [["some", "Mixed"]] : [])]) voice.append(new Option(label, value, false, value === now));
    voice.className = now;
    voice.onchange = () => { setVoice(words, voice.value); $("lines").children[changed(i)].querySelector("select").focus(); };
    const tools = document.createElement("span");
    const nudge = (by) => () => { shift(words, by); const to = changed(i); if (player.playing) player.play(Math.max(0, words[0].start - 0.6)); focusTool(to, by < 0 ? 0 : 1); };
    tools.append(
      button("−", "Start 0.1 s earlier", nudge(-0.1)),
      button("+", "Start 0.1 s later", nudge(0.1)),
      button("Now", "Start at the moment you are hearing", () => { shift(words, player.now() - words[0].start); changed(i); }),
      button("✕", "Remove this line", () => {
        if (lines.length === 1) return complain("At least one line is needed");
        lines.splice(i, 1); drawLines(); saveLinesSoon();
      }),
    );
    row.append(start, text, voice, tools);
    return row;
  }));
  list.scrollTop = top;
  highlighted = -2;
}
const focusTool = (row, tool) => $("lines").children[row]?.querySelectorAll("span button")[tool]?.focus();
let highlighted = -2;
function highlight(t) {
  const i = lineAt(t);
  if (i === highlighted) return;
  const list = $("lines");
  for (const old of list.querySelectorAll(".now")) old.classList.remove("now");
  highlighted = i;
  const row = list.children[i];
  if (!row) return;
  row.classList.add("now");
  // Follows the song, except while someone is editing a line.
  if (player.playing && !list.contains(document.activeElement)) list.scrollTop = row.offsetTop - list.clientHeight / 2;
}

// ---------- the open song
function show(next) {
  const other = !song || song.name !== next.name;
  const video = other || song.video !== next.video;
  song = next;
  $("unready").hidden = song.ready;
  $("editor").hidden = !song.ready;
  if (other) {
    for (const id of VOLUMES) $(id).value = song[id];
    showVolumes();
    $("words").value = song.lyrics;
  }
  for (const id of ["title", "artist", "size", "model"]) if (document.activeElement !== $(id)) $(id).value = song[id];
  $("fast").checked = song.fast;
  $("no-background").hidden = !song.background;
  const file = (name, query = "") => "/api/" + at(song.name, "/files/" + name) + query;
  $("video").hidden = $("downloads").hidden = !song.video;
  if (video) {
    if (song.video) $("video").src = file("karaoke.mp4", "?v=" + song.video);
    else $("video").removeAttribute("src");
  }
  $("stale").hidden = !song.stale;
  $("d-video").href = file("karaoke.mp4", "?download");
  $("d-sound").href = file("karaoke.wav", "?download");
  $("d-lrc").href = file("lyrics.lrc", "?download");
  buttons();
}
const open = attempt(async (name) => {
  if (song && saveTimer) await flushLines();
  player.stop();
  location.hash = encodeURIComponent(name);
  const next = await api(at(name));
  song = null;
  $("create").hidden = true;
  $("song").hidden = false;
  show(next);
  lines = next.lines;
  drawLines();
  marks();
  $("play").disabled = true;
  $("play").textContent = "Loading…";
  if (!next.ready) return;
  if (!next.preview) { // made on the command line or by an older version: the tracks to listen to are missing or out of date
    if (!job?.running) await start("preview");
    return;
  }
  if (await player.load(name, next.previewScale)) {
    $("seek").max = player.duration;
    $("play").disabled = false;
    $("play").textContent = "Play";
  }
});
async function save(changes) {
  const { name } = song;
  const next = await api(at(name), { method: "PUT", body: JSON.stringify(changes) });
  if (song?.name === name) show(next);
}

// ---------- songs and jobs
let names = [];
function marks() {
  $("songs").replaceChildren(...names.map((name) => {
    const item = document.createElement("li"), b = document.createElement("button");
    b.textContent = name.replace(/-karaoke$/, "");
    b.setAttribute("aria-current", String(song?.name === name && !$("song").hidden));
    b.onclick = () => open(name);
    item.append(b);
    return item;
  }));
}
function buttons() {
  const busy = Boolean(job?.running);
  for (const id of ["render", "retime", "prepare"]) $(id).disabled = busy;
}
function showJob(now) {
  const seen = job && (job.running || (job.error && job.error !== "Cancelled"));
  $("job").hidden = !seen;
  buttons();
  if (!seen) return;
  $("job-name").textContent = job.name.replace(/-karaoke$/, "");
  $("job-stage").textContent = job.running ? job.stage : "Failed: " + job.error;
  $("job-bar").hidden = $("job-time").hidden = $("cancel").hidden = !job.running;
  if (job.progress === null) $("job-bar").removeAttribute("value");
  else $("job-bar").value = job.progress;
  $("job-time").textContent = clock(Math.max(0, now - job.began));
}
async function refresh() {
  const data = await api("songs");
  names = data.songs;
  job = data.job;
  showJob(data.now);
  marks();
}
async function start(kind) {
  await flushLines();
  const data = await api(at(song.name, "/" + kind), { method: "POST" });
  job = data.job;
  showJob(data.now);
}
async function poll() {
  try {
    const before = job;
    const data = await api("job");
    job = data.job;
    showJob(data.now);
    if (before?.running && job && !job.running && !job.error) {
      await refresh();
      if (song?.name === job.name) {
        if (job.kind === "render") show(await api(at(song.name)));
        else await open(song.name);
      }
    }
  } catch { /* the server has stopped, or is busy; the next try will tell */ }
  setTimeout(poll, job?.running ? 1000 : 4000);
}

// ---------- controls
$("new").onclick = () => {
  complain(null);
  player.stop();
  $("song").hidden = true;
  $("create").hidden = false;
  marks();
};
$("c-file").onchange = () => {
  const file = $("c-file").files[0];
  if (file && !$("c-title").value) $("c-title").value = file.name.replace(/\.[^.]+$/, "");
};
$("create").onsubmit = (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  attempt(async () => {
    const file = $("c-file").files[0], youtube = $("c-youtube").value.trim();
    if (file && youtube) throw new Error("Choose either a sound file or a YouTube address, not both");
    const about = { title: $("c-title").value, artist: $("c-artist").value, lyrics: $("c-lyrics").value, language: $("c-language").value, fast: $("c-fast").checked, youtube, filename: file?.name ?? "" };
    const { name } = await api("songs", { method: "POST", body: new Blob([JSON.stringify(about), "\n", ...(file ? [file] : [])]) });
    $("create").reset();
    await refresh();
    await open(name);
  })().finally(() => { button.disabled = false; });
};
$("prepare").onclick = attempt(() => start("prepare"));
$("render").onclick = attempt(async () => { await saving.catch(() => {}); await settle(); await start("render"); });
$("retime").onclick = attempt(async () => {
  await flushLines();
  await save({ lyrics: $("words").value, fast: $("fast").checked, model: $("model").value });
  await start("prepare");
});
$("cancel").onclick = attempt(() => api("cancel", { method: "POST" }));
$("play").onclick = () => {
  complain(null);
  if (player.playing) player.stop();
  else player.play();
};
$("seek").oninput = () => player.seek(Number($("seek").value));
$("wave").onclick = (event) => {
  const box = $("wave").getBoundingClientRect();
  player.seek(player.now() - SPAN / 3 + ((event.clientX - box.left) / box.width) * SPAN);
};
$("video").onplay = () => player.stop();
$("all-lead").onclick = () => {
  for (const words of lines) if (!voiceOf(words)) setVoice(words, "lead");
  drawLines();
  saveLinesSoon();
};
$("words").parentElement.ontoggle = () => { if ($("words").parentElement.open) $("words").value = lines.map(textOf).join("\n"); };
$("add").onclick = () => {
  const t = player.now();
  const line = [{ start: t, end: t + 1, text: "New" }, { start: t + 1, end: t + 2, text: "line" }];
  lines.push(line);
  const row = $("lines").children[changed(lines.length - 1)];
  row.querySelector("input").select();
};
let volumeTimer = 0, unsaved = null;
/** Stores a volume change that is still waiting. */
async function settle() {
  clearTimeout(volumeTimer);
  if (unsaved) { const changes = unsaved; unsaved = null; await save(changes); }
}
for (const id of VOLUMES) $(id).oninput = () => {
  showVolumes();
  player.setVolumes();
  unsaved = volumes();
  clearTimeout(volumeTimer);
  volumeTimer = setTimeout(attempt(async () => { await settle(); if (id === "backing") await player.remix(song.name); }), 300);
};
for (const id of ["title", "artist", "size"]) $(id).onchange = attempt(() => save({ [id]: $(id).value }));
$("background").onchange = attempt(async () => {
  const file = $("background").files[0];
  if (file) show(await api(at(song.name, "/background?filename=" + encodeURIComponent(file.name)), { method: "PUT", body: file }));
  $("background").value = "";
});
$("no-background").onclick = attempt(async () => show(await api(at(song.name, "/background"), { method: "PUT" })));
document.addEventListener("keydown", (event) => {
  if (event.code !== "Space" || event.target.closest("button, input:not([type=range]), textarea, select, summary, video, a") || $("song").hidden || $("play").disabled) return;
  event.preventDefault();
  $("play").click();
});
addEventListener("beforeunload", (event) => { if (saveTimer || unsaved) event.preventDefault(); });

(function frame() {
  if (song && !$("song").hidden && !$("editor").hidden) {
    const t = player.now();
    if (player.playing && t >= player.duration) player.stop();
    if (document.activeElement !== $("seek") || player.playing) $("seek").value = t;
    $("clock").textContent = `${clock(t)} / ${clock(player.duration)}`;
    drawWave(t);
    highlight(t);
  }
  requestAnimationFrame(frame);
})();

attempt(async () => {
  await refresh();
  const wanted = decodeURIComponent(location.hash.slice(1));
  if (names.includes(wanted)) await open(wanted);
  else if (names.length) await open(names[0]);
  else $("create").hidden = false;
  poll();
})();
