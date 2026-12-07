// The play page: the world model runs on this computer's GPU through ONNX Runtime Web (WebGPU),
// the game rules and bots in fuse_web.wasm, and game.js joins them as tools/play.py --public does
// for one person: when the model loses a bomber (yours or a bot) it starts again from the game,
// so bombers die only in the game, and a round ends when a team or you have no bomber left.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import {BOMB, BOT, LiveGame, VIEW, TILE, atlases, loadWasm} from "./game.js";

const LATENT_MS = 100;  // game time of one step: 2 frames, 20 frames a second
const ROUND_PAUSE_MS = 1500;  // the end of a round stays on show before the next one
const TOKENS = 17 * 17, PATCH = 2 * 16 * 16 * 3;
const KEYS = {ArrowUp: 1, KeyW: 1, ArrowDown: 2, KeyS: 2, ArrowLeft: 3, KeyA: 3,
              ArrowRight: 4, KeyD: 4};  // e.code: the physical key, so Shift does not change it
const TOUCH = matchMedia("(pointer: coarse)").matches;  // phones: no keys, so watch only
const DEBUG = new URLSearchParams(location.search).has("debug");

const $ = id => document.getElementById(id);
const header = $("h"), status = $("s"), canvas = $("c"), ctx2d = canvas.getContext("2d");
let seat = TOUCH ? 0 : 1;  // the bomber you play, 0 to watch all 4
const held = [];  // move keys in press order; the newest one wins
let bomb = false;  // a bomb press waits for the next step, so it is never lost

function help() {
  header.textContent = TOUCH ? "Watching: playing needs a keyboard." : seat
    ? `You are bomber ${seat}. Arrows or WASD move, space lays a bomb. 1 to 4 picks a bomber, 0 watches.`
    : "Watching all 4. Press 1, 2, 3 or 4 to play that bomber (1 2 on top, 3 4 below).";
}

addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;  // Ctrl+2 switches tabs, not bombers
  const k = KEYS[e.code];
  if (k && !held.includes(k)) held.push(k);
  if (e.code === "Space" && !e.repeat) bomb = true;
  if (/^Digit[0-4]$/.test(e.code) && !e.repeat) { seat = Number(e.code.slice(5)); held.length = 0; if (!canvas.hidden) help(); }
  if (k || e.code === "Space") e.preventDefault();
});
addEventListener("keyup", e => { const i = held.indexOf(KEYS[e.code]); if (i >= 0) held.splice(i, 1); });
addEventListener("blur", () => { held.length = 0; });  // no keyup comes after a focus loss

async function fetchBytes(url, onProgress, size = 0) {  // size: Vercel sends no Content-Length
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  if (!onProgress || !size || !r.body) return r.arrayBuffer();
  const out = new Uint8Array(size);
  let at = 0;
  for (const reader = r.body.getReader(); ;) {
    const {done, value} = await reader.read();
    if (done) break;
    out.set(value, at);
    at += value.length;
    onProgress(at / size);
  }
  return out.buffer;
}

/** n standard normal numbers (Marsaglia's polar method). */
function gaussian(n) {
  const out = new Float32Array(n);
  for (let k = 0; k < n;) {
    const u = 2 * Math.random() - 1, v = 2 * Math.random() - 1, s = u * u + v * v;
    if (s >= 1 || s === 0) continue;
    const f = Math.sqrt(-2 * Math.log(s) / s);
    out[k++] = u * f;
    if (k < n) out[k++] = v * f;
  }
  return out;
}

function draw(views) {
  const grid = seat === 0, w = grid ? 2 * VIEW : VIEW, h = grid ? 2 * (TILE + VIEW) : TILE + VIEW;
  if (canvas.width !== w) { canvas.width = w; canvas.height = h; canvas.classList.toggle("grid", grid); }
  const img = ctx2d.createImageData(w, h);
  for (const [i, v] of views.entries()) {
    if (!grid && i !== seat - 1) continue;
    const ox = grid ? (i % 2) * VIEW : 0, oy = grid ? (i >> 1) * (TILE + VIEW) : 0;
    for (let y = 0; y < TILE + VIEW; y++) {
      for (let x = 0; x < VIEW; x++) {
        const p = (y * VIEW + x) * 3, q = ((oy + y) * w + ox + x) * 4;
        img.data[q] = v[p]; img.data[q + 1] = v[p + 1]; img.data[q + 2] = v[p + 2]; img.data[q + 3] = 255;
      }
    }
  }
  ctx2d.putImageData(img, 0, 0);
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

/** The GPU, or null. The first request can come back empty while the GPU process starts. */
async function adapter() {
  for (let k = 0; k < 3 && navigator.gpu; k++) {
    const a = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
    if (a) return a;
    await sleep(500);
  }
  return null;
}

async function main() {
  const gpu = await adapter();
  if (!gpu) {
    $("load").hidden = true;
    // Chrome on Linux turns WebGPU off by default; with only the first flag it gives a CPU adapter.
    const linux = /Linux/.test(navigator.userAgent) && !/Android/.test(navigator.userAgent);
    header.innerHTML = "This demo runs the model on your GPU, and this browser has no WebGPU. " +
      (linux ? "In Chrome on Linux, open chrome://flags, turn on \"Unsafe WebGPU Support\" and " +
        "\"Vulkan\", then relaunch Chrome. " : "Try Chrome or Edge on a computer. ") +
      "<a href=\"/\">Back to the video</a>";
    return;
  }
  const what = $("what"), bar = $("bar");
  what.textContent = "Downloading the model (68 MB)";
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  ort.env.wasm.numThreads = 1;  // threads need cross-origin isolation; the GPU does the work
  ort.env.webgpu.adapter = gpu;
  const meta = await new Response(await fetchBytes("meta.json")).json();
  const [wasmBytes, atlasBytes, onnx] = await Promise.all([fetchBytes("fuse_web.wasm"),
    fetchBytes("atlas.bin"), fetchBytes("fuse.onnx", p => { bar.value = p; }, meta.onnx_bytes)]);
  what.textContent = "Starting the model on the GPU";
  bar.removeAttribute("value");
  const session = await ort.InferenceSession.create(onnx, {executionProviders: ["webgpu"]});
  const times = {noise: 0, run: 0, step: 0, n: 0};  // ?debug: ms per step in the console
  const model = async (ctx, c, into) => {
    const t0 = performance.now();
    const noise = gaussian(TOKENS * PATCH);
    const t1 = performance.now();
    const r = await session.run({
      ctx: new ort.Tensor("uint8", ctx, [c, 2, 272, 272, 3]),
      into: new ort.Tensor("int64", BigInt64Array.from(into, BigInt), [c + 1, 4]),
      noise: new ort.Tensor("float32", noise, [1, 1, TOKENS, PATCH]),
    });
    times.noise += t1 - t0; times.run += performance.now() - t1;
    return {frames: r.frames.data, shown: r.shown.data};
  };
  const w = await loadWasm(wasmBytes, atlasBytes, meta);
  const atl = atlases(atlasBytes, meta);
  const newGame = () => new LiveGame(w, model, meta, atl, (Math.random() * 2 ** 32) >>> 0);
  // The first steps of a game have 1 to window - 1 context latents: compile each size now.
  const warm = newGame();
  for (let c = 1; c < meta.window && !warm.done; c++) {
    what.textContent = `Starting the model on the GPU (${c} of ${meta.window - 1})`;
    await warm.step([BOT, BOT, BOT, BOT]);
  }
  $("load").hidden = true;
  canvas.hidden = false;
  help();

  let game = newGame(), ended = null, rate = 0, shown = 0;
  for (;;) {
    if (document.hidden) { await sleep(250); continue; }  // a hidden tab plays no steps
    const tic = performance.now();
    if (ended !== null) {
      if (tic - ended < ROUND_PAUSE_MS) { await sleep(50); continue; }
      game = newGame(); ended = null; bomb = false;
    }
    const me = seat - 1;  // -1 when watching
    const keys = [0, 1, 2, 3].map(i => i !== me ? BOT : bomb ? BOMB : game.steer(i, held));
    bomb = false;
    const frames = await game.step(keys);
    times.step += performance.now() - tic;
    if (DEBUG && ++times.n % 50 === 0) {
      console.log(`ms per step: all ${(times.step / 50).toFixed(1)}, model run ${(times.run / 50).toFixed(1)}, noise ${(times.noise / 50).toFixed(1)}`);
      times.noise = times.run = times.step = 0;
    }
    const alive = game.alive();
    const synced = game.lost().some(Boolean);  // the model drew a live bomber dead or lost it
    if (synced) game.resync();
    if (DEBUG && synced) console.log(`resync at step ${game.steps}`);
    const over = game.done || !(alive[0] || alive[2]) || !(alive[1] || alive[3]) || (me >= 0 && !alive[me]);
    if (DEBUG && over) console.log(`round over at step ${game.steps}, alive ${alive}`);
    if (!synced || over) {  // the frames that lost a bomber would flash a death first
      const n = ++shown;  // frame 1 half a step later, while the next step runs
      draw(frames[0]);
      const half = Math.max(LATENT_MS, performance.now() - tic) / 2;
      setTimeout(() => { if (n === shown) draw(frames[1]); }, half);
    }
    if (over) ended = performance.now();
    await sleep(Math.max(0, tic + LATENT_MS - performance.now()));
    const r = 1000 / (performance.now() - tic);
    rate = rate ? 0.9 * rate + 0.1 * r : r;
    status.textContent = over ? "Round over. The next round starts in a moment."
      : `${Math.round(2 * rate)} frames per second` +
        (rate < 8 ? " (your GPU is slower than the game, so it plays in slow motion)" : "");
  }
}

main().catch(e => {
  $("load").hidden = true; canvas.hidden = true;
  header.textContent = `The demo stopped: ${e.message}`;
  console.error(e);
});
