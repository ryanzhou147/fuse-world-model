// Plays one game with site/play/game.js and fuse_web.wasm for tests/test_web.py: the "model"
// draws the true arena, as tests/test_wm_play.py's TrueArena. Reads {wasm, atlas, meta, seed,
// plan, resync, hide, hidden, flaky, tie, cover, covered, worn, wear} as JSON on stdin; prints
// one JSON line per step: the actions, hashes of the views and of the model's context, the
// tracked bombers, the misses, the lost seats and the model's draws.
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {BOMB, BOT, LiveGame, atlases, loadWasm} from "../site/play/game.js";

const job = JSON.parse(readFileSync(0, "utf8"));
const meta = JSON.parse(readFileSync(job.meta, "utf8"));
const atlasBytes = readFileSync(job.atlas).buffer;
const w = await loadWasm(readFileSync(job.wasm), atlasBytes, meta);
const sha = (...parts) => {
  const h = createHash("sha1");
  for (const p of parts) h.update(p);
  return h.digest("hex");
};

let game, step = 0, draws = 0;
const S = 272;
const within = ([a, b]) => a <= game.steps && game.steps < b;
const wear = (arena, [x, y], add) => {  // the tile over px (x, y) add levels brighter
  for (let r = Math.max(0, y - 8); r < Math.min(S, y + 8); r++) {
    for (let o = (r * S + Math.max(0, x - 8)) * 3; o < (r * S + Math.min(S, x + 8)) * 3; o++) {
      arena[o] = Math.min(255, arena[o] + add);
    }
  }
};
const blank = (arena, [x, y]) => {  // a black tile over px (x, y)
  for (let r = Math.max(0, y - 8); r < Math.min(S, y + 8); r++) {
    arena.fill(0, (r * S + Math.max(0, x - 8)) * 3, (r * S + Math.min(S, x + 8)) * 3);
  }
};
// the true arena; bot job.hidden is not drawn in job.hide steps; in the last frame, bot 3 is not
// drawn in the first draw of job.flaky steps, and in job.tie steps the first draw drops bot 3 and
// the second bot 2
const model = async () => {
  draws = game.steps === step ? draws + 1 : 1;
  step = game.steps;
  const hide = [], last = [];
  if (within(job.hide)) hide.push(job.hidden);
  if (within(job.flaky) && draws === 1) last.push(3);
  if (within(job.tie)) last.push(draws === 1 ? 3 : 2);
  const out = new Uint8Array(2 * S * S * 3);
  for (let f = 0; f < 2; f++) {
    const arena = game.trueArena(f);
    for (const seat of f === 1 ? [...hide, ...last] : hide) blank(arena, game.truePx(f)[seat]);
    if (within(job.worn)) wear(arena, game.truePx(f)[3], job.wear);
    out.set(arena, f * S * S * 3);
  }
  return out;
};
game = new LiveGame(w, model, meta, atlases(atlasBytes, meta), job.seed);
const trueArena = game.trueArena.bind(game);
game.trueArena = f => {  // bot job.covered is not drawn in the true arena in job.cover steps
  const arena = trueArena(f);
  if (within(job.cover)) blank(arena, game.truePx(f)[job.covered]);
  return arena;
};
for (const [k, held] of job.plan.entries()) {
  if (game.done) break;
  if (k === job.resync) game.resync();
  const person = held === "bomb" ? BOMB : game.steer(0, held);
  const frames = await game.step([person, BOT, BOT, BOT]);
  console.log(JSON.stringify({
    act: game.into.at(-1),
    views: sha(...frames.flat()), ctx: sha(game.ctx), bombers: game.bombers,
    misses: game.misses, lost: game.lost(), draws,
  }));
}
