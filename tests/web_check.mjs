// Plays one game with site/play/game.js and fuse_web.wasm for tests/test_web.py: the "model"
// draws the true arena, as tests/test_wm_play.py's TrueArena. Reads {wasm, atlas, meta, seed,
// plan, resync, hide, hidden} as JSON on stdin; prints one JSON line per step: the actions, hashes
// of the views and of the model's context, the tracked bombers, the misses, buried and lost seats.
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

let game;
const S = 272;
const model = async () => {  // the true arena; bot job.hidden is not drawn in job.hide steps
  const out = new Uint8Array(2 * S * S * 3);
  for (let f = 0; f < 2; f++) {
    const arena = game.trueArena(f);
    if (job.hide[0] <= game.steps && game.steps < job.hide[1]) {
      const [x, y] = game.truePx(f)[job.hidden];
      for (let r = Math.max(0, y - 8); r < Math.min(S, y + 8); r++) {
        arena.fill(0, (r * S + Math.max(0, x - 8)) * 3, (r * S + Math.min(S, x + 8)) * 3);
      }
    }
    out.set(arena, f * S * S * 3);
  }
  return out;
};
game = new LiveGame(w, model, meta, atlases(atlasBytes, meta), job.seed);
for (const [k, held] of job.plan.entries()) {
  if (game.done) break;
  if (k === job.resync) game.resync();
  const person = held === "bomb" ? BOMB : game.steer(0, held);
  const frames = await game.step([person, BOT, BOT, BOT]);
  game.buryLost();
  console.log(JSON.stringify({
    act: game.into.at(-1),
    views: sha(...frames.flat()), ctx: sha(game.ctx), bombers: game.bombers,
    misses: game.misses, gone: game.gone, lost: game.lost(),
  }));
}
