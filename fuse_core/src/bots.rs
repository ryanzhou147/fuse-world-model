//! Rule bots for physics Bomberman. They think in cells and move smoothly: each step a bot
//! escapes fire if it is in danger, else bombs an enemy or wood when it can escape, kicks a
//! bomb at an enemy in line, or walks to the nearest target. A random style per bot sets how
//! often it acts at random, bombs, hunts and kicks, so the data has many ways of playing.

use crate::game::{Rng, A, BOMB, DOWN, LEFT, NO_ITEM, PASSAGE, RIGHT, STOP, TEAM, UP, WOOD};
use crate::state::*;
use std::collections::VecDeque;

const NEVER: i32 = i32::MAX;
/// Ticks to cross one cell at bomber speed.
const CROSS: i32 = CELL / SPEED;
/// A cell is unsafe if fire reaches it within this many ticks after the bot arrives.
const MARGIN: i32 = 2 * CROSS;
const MOVES: [(i8, i32, i32); 4] = [(UP, -1, 0), (DOWN, 1, 0), (LEFT, 0, -1), (RIGHT, 0, 1)];

#[derive(Clone, Copy, Debug)]
pub struct Style {
    /// Chance of a random action in a step.
    pub epsilon: f64,
    /// Chance to bomb when a bomb would hit a target and the bot can escape.
    pub bomb_rate: f64,
    /// Extra cells a bot walks to reach an enemy instead of wood or an item.
    pub aggression: i32,
    /// Chance to kick a bomb at an enemy in line.
    pub kick_rate: f64,
    /// Live play: only safe random steps, escapes out of reach of knockback when it can, and an
    /// escape with no margin when none has one. Off for the bots that play the training data.
    pub careful: bool,
}

pub fn sample_style(rng: &mut Rng) -> Style {
    Style {
        epsilon: rng.uniform(0.0, 0.15),
        bomb_rate: rng.uniform(0.3, 1.0),
        aggression: rng.below(8) as i32,
        kick_rate: rng.uniform(0.2, 1.0),
        careful: false,
    }
}

/// Where a sliding bomb stops: it moves v + (v-1) + ... + 1 qpx from where it is now, unless
/// a wall, wood or a resting bomb comes first. shortcut: ignores the bounce back off a wall
/// (about a cell) and the roll to a centre; model them if bots die to kicked bombs too often.
fn rest_cell(s: &State, b: &Bomb) -> (usize, usize) {
    let (axis, v) = if b.vx != 0 { (0, b.vx) } else { (1, b.vy) };
    let mut end = [b.x, b.y];
    end[axis] += v.signum() * v.abs() * (v.abs() + 1) / 2;
    let goal = cell_of(end);
    let (mut r, mut c) = cell_of([b.x, b.y]);
    let (dr, dc) = if axis == 0 {
        (0, v.signum())
    } else {
        (v.signum(), 0)
    };
    while (r, c) != goal {
        let (nr, nc) = ((r as i32 + dr) as usize, (c as i32 + dc) as usize);
        let blocked = s.board[nr * s.g + nc] != PASSAGE
            || s.bombs
                .iter()
                .any(|o| !o.moving() && cell_of([o.x, o.y]) == (nr, nc));
        if blocked {
            break;
        }
        (r, c) = (nr, nc);
    }
    (r, c)
}

/// Earliest tick (from now) at which fire covers each cell, with chains; cells on fire now
/// count from tick 0. `extra`: a bomb the bot considers placing at a cell.
pub fn fire_times(s: &State, cfg: &Config, extra: Option<(usize, usize, i8)>) -> Vec<i32> {
    let g = s.g;
    let mut bombs: Vec<((usize, usize), i8, i32)> = s
        .bombs
        .iter()
        .map(|b| {
            let when = if b.lit { 1 } else { cfg.fuse - b.fuse };
            (
                if b.moving() {
                    rest_cell(s, b)
                } else {
                    cell_of([b.x, b.y])
                },
                b.range,
                when,
            )
        })
        .collect();
    if let Some((r, c, range)) = extra {
        bombs.push(((r, c), range, cfg.fuse));
    }
    let mut fire: Vec<i32> = s
        .flame_life
        .iter()
        .map(|&f| if f > 0 { 0 } else { NEVER })
        .collect();
    for _ in 0..bombs.len() + 1 {
        let mut changed = false;
        for k in 0..bombs.len() {
            let ((r, c), range, when) = bombs[k];
            for (dr, dc) in [(0i32, 0i32), (-1, 0), (1, 0), (0, -1), (0, 1)] {
                let reach = if (dr, dc) == (0, 0) { 0 } else { range as i32 };
                for d in 0..=reach {
                    let cell = (r as i32 + dr * d) as usize * g + (c as i32 + dc * d) as usize;
                    if s.board[cell] != PASSAGE && s.board[cell] != WOOD {
                        break;
                    }
                    fire[cell] = fire[cell].min(when);
                    let mut holds_bomb = false;
                    for (m, o) in bombs.iter_mut().enumerate() {
                        if m != k && o.0 .0 * g + o.0 .1 == cell {
                            holds_bomb = true;
                            if o.2 > when + 1 {
                                o.2 = when + 1; // chain: it goes off on the next tick
                                changed = true;
                            }
                        }
                    }
                    // shortcut: wood stays a stop after an earlier blast burns it, so a later
                    // blast through that cell is missed; track burn times if bots die to it.
                    if s.board[cell] == WOOD || (holds_bomb && d > 0) {
                        break;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    fire
}

fn walkable(s: &State, i: usize, cell: usize) -> bool {
    s.board[cell] == PASSAGE
        && !s.bombs.iter().any(|b| {
            !b.pass[i] && {
                let (r, c) = cell_of([b.x, b.y]);
                r * s.g + c == cell
            }
        })
}

/// Breadth-first search over cells from the bot's cell. Returns, per cell, the first move
/// and the arrival tick, avoiding cells that burn around the arrival time.
fn search(s: &State, i: usize, fire: &[i32], cfg: &Config) -> Vec<Option<(i8, i32)>> {
    search_with(s, i, fire, cfg, MARGIN)
}

fn search_with(
    s: &State,
    i: usize,
    fire: &[i32],
    cfg: &Config,
    margin: i32,
) -> Vec<Option<(i8, i32)>> {
    let g = s.g;
    let (r0, c0) = cell_of(s.pos[i]);
    let mut out = vec![None; g * g];
    out[r0 * g + c0] = Some((STOP, 0));
    let mut queue = VecDeque::from([(r0, c0)]);
    while let Some((r, c)) = queue.pop_front() {
        let (first, t) = out[r * g + c].unwrap();
        for (a, dr, dc) in MOVES {
            let (nr, nc) = ((r as i32 + dr) as usize, (c as i32 + dc) as usize);
            let cell = nr * g + nc;
            let arrive = t + CROSS;
            let lasts = cfg.flame_life as i32;
            let burns = fire[cell] != NEVER
                && fire[cell] <= arrive + margin
                && fire[cell] + lasts >= arrive;
            if out[cell].is_some() || !walkable(s, i, cell) || burns {
                continue;
            }
            out[cell] = Some((if first == STOP { a } else { first }, arrive));
            queue.push_back((nr, nc));
        }
    }
    out
}

/// First move to the nearest reached cell that no fire will touch and that is not in `avoid`
/// (empty: none), if any.
fn escape(s: &State, reach: &[Option<(i8, i32)>], fire: &[i32], avoid: &[bool]) -> Option<i8> {
    (0..s.g * s.g)
        .filter(|&cell| fire[cell] == NEVER && !avoid.get(cell).copied().unwrap_or(false))
        .filter_map(|cell| reach[cell])
        .min_by_key(|&(_, t)| t)
        .map(|(a, _)| a)
}

/// The cells a blast's knockback reaches: up to KNOCK_RADIUS from a bomb on either axis. A bot
/// that waits there is pushed about 2 cells, often into fire.
fn knock_zone(s: &State) -> Vec<bool> {
    let (g, k) = (s.g as i32, KNOCK_RADIUS / CELL);
    let mut zone = vec![false; s.g * s.g];
    for b in &s.bombs {
        let (r, c) = if b.moving() {
            rest_cell(s, b)
        } else {
            cell_of([b.x, b.y])
        };
        for nr in (r as i32 - k).max(0)..=(r as i32 + k).min(g - 1) {
            for nc in (c as i32 - k).max(0)..=(c as i32 + k).min(g - 1) {
                zone[(nr * g + nc) as usize] = true;
            }
        }
    }
    zone
}

/// Has bomber i a bomb to lay at (r, c), where no bomb overlaps?
fn can_lay(s: &State, i: usize, r: usize, c: usize) -> bool {
    let [cx, cy] = centre(r, c);
    s.ammo[i] > 0
        && !s
            .bombs
            .iter()
            .any(|b| (b.x - cx).abs() < CELL && (b.y - cy).abs() < CELL)
}

/// Can bomber i escape a bomb it lays at (r, c)?
fn escapes_own(s: &State, i: usize, cfg: &Config, r: usize, c: usize) -> bool {
    let fire2 = fire_times(s, cfg, Some((r, c, s.range[i])));
    escape(s, &search(s, i, &fire2, cfg), &fire2, &[]).is_some()
}

/// Does a bomb at (r, c) with this range hit an enemy of bomber i or wood?
fn bomb_hits(s: &State, i: usize, r: usize, c: usize, range: i8) -> bool {
    let enemies: Vec<(usize, usize)> = (0..A)
        .filter(|&j| s.alive[j] && TEAM[j] != TEAM[i])
        .map(|j| cell_of(s.pos[j]))
        .collect();
    for (_, dr, dc) in MOVES {
        for d in 0..=range as i32 {
            let (nr, nc) = ((r as i32 + dr * d) as usize, (c as i32 + dc * d) as usize);
            match s.board[nr * s.g + nc] {
                WOOD => return true,
                PASSAGE if enemies.contains(&(nr, nc)) => return true,
                PASSAGE => {}
                _ => break,
            }
        }
    }
    false
}

/// A move that kicks a resting bomb next to bomber i toward an enemy in the same line, or,
/// with `at_wood`, toward wood at least 2 cells away.
fn kick_move(s: &State, i: usize, cfg: &Config, at_wood: bool) -> Option<i8> {
    let (r, c) = cell_of(s.pos[i]);
    for (a, dr, dc) in MOVES {
        let (br, bc) = ((r as i32 + dr) as usize, (c as i32 + dc) as usize);
        let ready = s.bombs.iter().any(|b| {
            !b.moving()
                && !b.pass[i]
                && [b.x, b.y] == centre(br, bc) // the engine kicks only a bomb on its centre
                && cfg.fuse - b.fuse > 12
        });
        if !ready {
            continue;
        }
        for d in 2..8 {
            let (nr, nc) = ((r as i32 + dr * d) as usize, (c as i32 + dc * d) as usize);
            if s.board[nr * s.g + nc] == WOOD && at_wood && d > 2 {
                return Some(a);
            }
            if s.board[nr * s.g + nc] != PASSAGE {
                break;
            }
            if (0..A).any(|j| s.alive[j] && TEAM[j] != TEAM[i] && cell_of(s.pos[j]) == (nr, nc)) {
                return Some(a);
            }
        }
    }
    None
}

/// First move toward the nearest target: an item, a cell next to wood, or an enemy (whose
/// distance counts `aggression` cells less).
fn walk(s: &State, i: usize, reach: &[Option<(i8, i32)>], style: &Style) -> Option<i8> {
    let g = s.g;
    let enemy_cells: Vec<usize> = (0..A)
        .filter(|&j| s.alive[j] && TEAM[j] != TEAM[i])
        .map(|j| {
            let (r, c) = cell_of(s.pos[j]);
            r * g + c
        })
        .collect();
    let mut best: Option<(i32, i8)> = None;
    for cell in 0..g * g {
        let Some((a, t)) = reach[cell] else { continue };
        if a == STOP {
            continue;
        }
        let (r, c) = (cell / g, cell % g);
        let next_to_wood = MOVES.iter().any(|&(_, dr, dc)| {
            s.board[(r as i32 + dr) as usize * g + (c as i32 + dc) as usize] == WOOD
        });
        let item = s.board[cell] == PASSAGE && s.items[cell] != NO_ITEM;
        let enemy = enemy_cells.contains(&cell)
            || MOVES.iter().any(|&(_, dr, dc)| {
                enemy_cells.contains(&((r as i32 + dr) as usize * g + (c as i32 + dc) as usize))
            });
        let cost = if item {
            t - CROSS
        } else if enemy {
            t - style.aggression * CROSS
        } else if next_to_wood {
            t
        } else {
            continue;
        };
        if best.is_none_or(|(b, _)| cost < b) {
            best = Some((cost, a));
        }
    }
    best.map(|(_, a)| a)
}

fn bot_action(s: &State, i: usize, cfg: &Config, style: &Style, rng: &mut Rng) -> i8 {
    let random = rng.f64() < style.epsilon;
    let (r, c) = cell_of(s.pos[i]);
    let fire = fire_times(s, cfg, None);
    let danger = fire[r * s.g + c] != NEVER;
    if random && !style.careful {
        return rng.below(6) as i8;
    }
    let reach = search(s, i, &fire, cfg);
    if random && !danger {
        // A careful bot takes a random step only into a cell it can reach safely, and lays a
        // random bomb only when it can escape it.
        let a = rng.below(6) as i8;
        let safe = match MOVES.iter().find(|m| m.0 == a) {
            Some(&(_, dr, dc)) => {
                let next = (r as i32 + dr) as usize * s.g + (c as i32 + dc) as usize;
                matches!(reach[next], Some((first, _)) if first == a) // a detour does not count
            }
            None => a != BOMB || (can_lay(s, i, r, c) && escapes_own(s, i, cfg, r, c)),
        };
        if safe {
            return a;
        }
    }
    if danger {
        // A bomb next to the bot can be kicked away at a target, which is also an escape.
        if rng.f64() < style.kick_rate / 2.0 {
            if let Some(a) = kick_move(s, i, cfg, true) {
                return a;
            }
        }
        if !style.careful {
            return escape(s, &reach, &fire, &[]).unwrap_or_else(|| rng.below(5) as i8);
        }
        // Out of knockback reach first. The margin shrinks while a bot lays a bomb or crosses a
        // cell (arrival counts from the cell centre), so a plan that passed can fail later: then
        // run with no margin.
        let (zone, bare) = (knock_zone(s), search_with(s, i, &fire, cfg, 0));
        return [
            (&reach, &zone[..]),
            (&reach, &[][..]),
            (&bare, &zone[..]),
            (&bare, &[][..]),
        ]
        .iter()
        .find_map(|(m, z)| escape(s, m, &fire, z))
        .unwrap_or_else(|| rng.below(5) as i8);
    }
    if can_lay(s, i, r, c)
        && bomb_hits(s, i, r, c, s.range[i])
        && rng.f64() < style.bomb_rate
        && escapes_own(s, i, cfg, r, c)
    {
        return BOMB;
    }
    if rng.f64() < style.kick_rate {
        if let Some(a) = kick_move(s, i, cfg, rng.f64() < 0.5) {
            return a;
        }
    }
    walk(s, i, &reach, style).unwrap_or(STOP)
}

/// Actions of the four bombers of one game. Dead bombers get STOP.
pub fn bot_actions(s: &State, cfg: &Config, styles: &[Style; A], rng: &mut Rng) -> [i8; A] {
    std::array::from_fn(|i| {
        if s.alive[i] {
            bot_action(s, i, cfg, &styles[i], rng)
        } else {
            STOP
        }
    })
}
