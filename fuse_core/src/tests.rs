//! One test per physics rule, with the numbers of that rule.

use crate::game::{Rng, A, BOMB, ITEM_RANGE, LEFT, PASSAGE, RIGHT, STOP, UP, WOOD};
use crate::rules::{step, tick};
use crate::state::*;

const IDLE: [i8; A] = [STOP; A];

/// No wood, a fuse too long to matter, and bombers 1 to 3 parked on the bottom row.
fn open() -> (State, Config) {
    let cfg = Config {
        wood_prob: 0.0,
        fuse: 10_000,
        ..Config::default()
    };
    let mut s = reset(&cfg, &mut Rng::new(0, 0));
    for (i, c) in [(1, 15), (2, 11), (3, 7)] {
        s.pos[i] = centre(15, c);
    }
    (s, cfg)
}

fn with(a: i8) -> [i8; A] {
    [a, STOP, STOP, STOP]
}

fn resting_bomb(s: &mut State, r: usize, c: usize, owner: i8) {
    let [x, y] = centre(r, c);
    s.bombs.push(Bomb {
        x,
        y,
        vx: 0,
        vy: 0,
        fuse: 0,
        range: 2,
        owner,
        pass: [false; A],
        lit: false,
    });
}

#[test]
fn a_bomber_walks_2_px_per_tick_and_stops_at_a_wall() {
    let (mut s, cfg) = open();
    let start = s.pos[0];
    step(&mut s, &with(RIGHT), &cfg);
    assert_eq!(s.pos[0], [start[0] + 2 * SPEED, start[1]]);
    for _ in 0..2 {
        step(&mut s, &with(UP), &cfg); // the border is above row 1: the box stops at contact
    }
    assert_eq!(s.pos[0][1], CELL + BOMBER_HALF);
}

#[test]
fn a_bomber_slides_toward_the_centre_line_of_its_row() {
    let (mut s, cfg) = open();
    s.pos[0][1] += 20; // 5 px below the line of row 1
    tick(&mut s, &with(RIGHT), true, &cfg);
    assert_eq!(s.pos[0][1], centre(1, 1)[1] + 20 - ALIGN);
}

#[test]
fn the_owner_can_leave_its_bomb_but_not_walk_back_in() {
    let (mut s, cfg) = open();
    step(&mut s, &with(BOMB), &cfg);
    assert_eq!(s.bombs.len(), 1);
    assert_eq!(s.ammo[0], 0);
    for _ in 0..6 {
        step(&mut s, &with(RIGHT), &cfg); // 96 qpx: the box no longer overlaps the bomb
    }
    assert!(!s.bombs[0].pass[0]);
    let (contact, mut kicks) = (centre(1, 1)[0] + BOMB_HALF + BOMBER_HALF, 0);
    for _ in 0..6 {
        kicks += step(&mut s, &with(LEFT), &cfg).kicks[0]; // walks back into its bomb
        assert!(s.pos[0][0] >= contact, "the bomb blocks its owner now");
    }
    assert!(kicks >= 1);
}

#[test]
fn a_kicked_bomb_slides_300_qpx_in_24_ticks_on_open_floor() {
    let (mut s, cfg) = open();
    resting_bomb(&mut s, 1, 3, 1);
    s.pos[0] = [
        centre(1, 3)[0] - CELL / 2 - BOMBER_HALF - 2,
        centre(1, 3)[1],
    ];
    let mut kicks = 0;
    for _ in 0..30 {
        let ev = tick(&mut s, &with(RIGHT), true, &cfg);
        kicks += ev.kicks[0];
        if s.bombs[0].moving() {
            s.pos[0] = centre(13, 1);
        }
    }
    assert_eq!(kicks, 1);
    // 24 + 23 + ... + 1 = 300 qpx to 524, then a roll of 20 qpx to the centre of its cell.
    assert_eq!(s.bombs[0].x, centre(1, 8)[0]);
    assert!(!s.bombs[0].moving());
}

#[test]
fn a_sliding_bomb_bounces_off_a_wall_at_half_speed() {
    let (mut s, cfg) = open();
    resting_bomb(&mut s, 1, 14, 1);
    s.bombs[0].vx = KICK_SPEED; // the border is at column 16, 2 cells away
    s.pos[0] = centre(13, 1);
    let mut v = Vec::new();
    for _ in 0..6 {
        tick(&mut s, &IDLE, false, &cfg);
        v.push(s.bombs[0].vx);
    }
    // 928 -> 952 -> 975 -> contact at 992 (the border at 1024 minus the half size): bounce.
    assert_eq!(&v[..4], &[23, 22, -11, -10]);
}

#[test]
fn a_sliding_bomb_gives_its_speed_to_a_resting_bomb() {
    let (mut s, cfg) = open();
    resting_bomb(&mut s, 1, 3, 1);
    resting_bomb(&mut s, 1, 5, 1);
    s.bombs[0].vx = KICK_SPEED;
    s.pos[0] = centre(13, 1);
    for _ in 0..3 {
        tick(&mut s, &IDLE, false, &cfg); // 224 -> 248 -> 271 -> contact at 288 with speed 22
    }
    assert_eq!((s.bombs[0].vx, s.bombs[1].vx), (0, 22));
}

/// Did some tick swap the speeds of bombs 0 and 1 exactly?
fn swaps_within(s: &mut State, cfg: &Config, ticks: usize) -> bool {
    (0..ticks).any(|_| {
        let before = (s.bombs[0].vx, s.bombs[1].vx);
        tick(s, &IDLE, false, cfg);
        before.0 != before.1 && (s.bombs[0].vx, s.bombs[1].vx) == (before.1, before.0)
    })
}

#[test]
fn a_fast_bomb_that_catches_a_slow_one_swaps_speeds_in_either_bomb_order() {
    for order in [[0, 1], [1, 0]] {
        let (mut s, cfg) = open();
        s.pos[0] = centre(13, 1);
        resting_bomb(&mut s, 1, 3, 1);
        resting_bomb(&mut s, 1, 3, 1);
        let (fast, slow) = (order[0], order[1]);
        (s.bombs[fast].x, s.bombs[fast].vx) = (300, 20);
        (s.bombs[slow].x, s.bombs[slow].vx) = (370, 5);
        let (a, b) = (s.bombs[0].clone(), s.bombs[1].clone());
        s.bombs = vec![a, b];
        assert!(swaps_within(&mut s, &cfg, 6), "order {order:?}");
    }
}

#[test]
fn two_sliding_bombs_that_meet_head_on_swap_speeds() {
    let (mut s, cfg) = open();
    resting_bomb(&mut s, 1, 3, 1);
    resting_bomb(&mut s, 1, 6, 1);
    s.bombs[0].vx = 20;
    s.bombs[1].vx = -12;
    s.pos[0] = centre(13, 1);
    assert!(swaps_within(&mut s, &cfg, 10)); // a bounce would give half speeds instead
}

#[test]
fn a_sliding_bomb_stops_at_a_bomber() {
    let (mut s, cfg) = open();
    resting_bomb(&mut s, 1, 3, 1);
    s.bombs[0].vx = KICK_SPEED;
    s.pos[0] = centre(1, 6);
    for _ in 0..10 {
        tick(&mut s, &IDLE, false, &cfg);
    }
    assert!(!s.bombs[0].moving());
    // It stops at contact (360), then rolls back to the centre of its cell.
    assert_eq!(s.bombs[0].x, centre(1, 5)[0]);
}

#[test]
fn a_blast_burns_wood_shows_its_item_and_lights_bombs_for_the_next_tick() {
    let (mut s, mut cfg) = open();
    cfg.fuse = 50;
    let g = s.g;
    s.board[3 * g + 3] = WOOD; // 2 cells below the bomb at (1, 3)
    s.items[3 * g + 3] = ITEM_RANGE;
    resting_bomb(&mut s, 1, 3, 1);
    resting_bomb(&mut s, 1, 5, 1);
    s.bombs[1].fuse = -10; // explodes later on its own
    s.pos[0] = centre(13, 13);
    for _ in 0..cfg.fuse {
        tick(&mut s, &IDLE, false, &cfg);
    }
    assert_eq!(s.bombs.len(), 1, "the first bomb went off at fuse end");
    assert_eq!(s.board[3 * g + 3], PASSAGE);
    assert_eq!(s.items[3 * g + 3], ITEM_RANGE);
    assert!(s.bombs[0].lit);
    assert_eq!(
        s.flame_life[2 * g + 3],
        cfg.flame_life,
        "row 2 col 3 is open (odd column)"
    );
    tick(&mut s, &IDLE, false, &cfg);
    assert!(s.bombs.is_empty(), "the lit bomb went off on the next tick");
}

#[test]
fn fire_kills_a_bomber_on_the_cell_and_pushes_a_near_one_away() {
    let (mut s, mut cfg) = open();
    cfg.fuse = 1;
    resting_bomb(&mut s, 3, 3, 3);
    s.pos[0] = centre(1, 3); // in the fire (2 cells up, range 2)
    s.pos[1] = [centre(3, 3)[0] - 40, centre(3, 3)[1] - 100]; // off the cross, 1.6 cells away
    let ev = tick(&mut s, &IDLE, false, &cfg);
    assert!(ev.died[0] && ev.killer[0] == 1 << 3);
    assert_eq!(s.push[0], [0, 0], "a bomber on fire is not pushed");
    assert!(s.alive[1]);
    assert_eq!(s.push[1], [0, -KNOCK_SPEED]); // it decays from the next tick's move
}

#[test]
fn a_bomber_takes_an_item_under_its_centre() {
    let (mut s, cfg) = open();
    let g = s.g;
    s.items[g + 2] = ITEM_RANGE;
    for _ in 0..4 {
        step(&mut s, &with(RIGHT), &cfg);
    }
    assert_eq!(s.range[0], cfg.start_range + 1);
    assert_eq!(s.items[g + 2], 0);
}

#[test]
fn a_team_wins_when_the_other_team_is_gone() {
    let (mut s, cfg) = open();
    s.alive[1] = false;
    s.alive[3] = false;
    let ev = tick(&mut s, &IDLE, false, &cfg);
    assert!(ev.done && ev.winner == 0);
}

#[test]
fn the_same_seed_and_actions_give_the_same_game() {
    let cfg = Config::default();
    let play = |seed: u64| {
        let mut rng = Rng::new(seed, 1);
        let mut s = reset(&cfg, &mut Rng::new(seed, 0));
        let mut states = Vec::new();
        loop {
            let a = std::array::from_fn(|_| rng.below(6) as i8);
            let ev = step(&mut s, &a, &cfg);
            states.push(s.clone());
            if ev.done {
                return states;
            }
        }
    };
    for seed in 0..100 {
        assert_eq!(play(seed), play(seed));
    }
}

#[test]
fn two_bombers_kicking_one_bomb_in_the_same_tick_do_not_move_it() {
    let (mut s, cfg) = open();
    resting_bomb(&mut s, 1, 5, 2);
    let [x, y] = centre(1, 5);
    s.pos[0] = [x - BOMB_HALF - BOMBER_HALF - 2, y];
    s.pos[1] = [x + BOMB_HALF + BOMBER_HALF + 2, y];
    let ev = tick(&mut s, &[RIGHT, LEFT, STOP, STOP], true, &cfg);
    assert_eq!(ev.kicks, [0; A]);
    assert!(!s.bombs[0].moving());
}

#[test]
fn a_bomb_that_crosses_the_line_counts_as_a_wall() {
    let (mut s, cfg) = open();
    resting_bomb(&mut s, 3, 1, 1); // column 1, moving down toward row 5
    resting_bomb(&mut s, 5, 3, 1); // row 5, moving left across column 1
    s.bombs[0].vy = 20;
    s.bombs[1].vx = -6;
    s.bombs[1].x = centre(5, 1)[0] + 40;
    s.pos[0] = centre(13, 13);
    let mut bounced = false;
    for _ in 0..6 {
        tick(&mut s, &IDLE, false, &cfg);
        bounced |= s.bombs[0].vy < 0;
    }
    assert!(bounced);
}

#[test]
fn a_bomb_stops_the_fire_and_catches_it() {
    let (mut s, mut cfg) = open();
    cfg.fuse = 1;
    resting_bomb(&mut s, 1, 3, 1);
    s.bombs[0].range = 4;
    resting_bomb(&mut s, 1, 5, 1);
    s.bombs[1].fuse = -100;
    s.pos[0] = centre(13, 13);
    tick(&mut s, &IDLE, false, &cfg);
    let g = s.g;
    assert!(s.flame_life[g + 5] > 0 && s.flame_life[g + 6] == 0);
    assert!(s.bombs[0].lit);
}

#[test]
fn a_bomb_is_not_placed_where_it_would_overlap_another() {
    let (mut s, cfg) = open();
    resting_bomb(&mut s, 1, 2, 1);
    s.bombs[0].x -= 20; // still rolling toward its centre, 5 px into cell 1
    step(&mut s, &with(BOMB), &cfg);
    assert_eq!(s.bombs.len(), 1);
}

#[test]
fn pushes_from_two_blasts_in_one_tick_add() {
    let (mut s, mut cfg) = open();
    cfg.fuse = 1;
    resting_bomb(&mut s, 3, 4, 1);
    resting_bomb(&mut s, 3, 6, 1);
    for b in s.bombs.iter_mut() {
        b.range = 1;
    }
    s.pos[0] = centre(1, 5); // 1 cell to the side and 2 rows above each bomb, out of the fire
    tick(&mut s, &IDLE, false, &cfg);
    assert_eq!(s.push[0], [0, -2 * KNOCK_SPEED]);
}

#[test]
fn the_lowest_seat_places_first_and_takes_an_item_first() {
    let (mut s, cfg) = open();
    s.pos[2] = s.pos[0];
    step(&mut s, &[BOMB, STOP, BOMB, STOP], &cfg);
    assert_eq!(
        (s.bombs.len(), s.bombs[0].owner, s.ammo[2]),
        (1, 0, cfg.start_ammo)
    );
    let (mut s, cfg) = open();
    s.items[s.g + 2] = ITEM_RANGE;
    s.pos[0] = centre(1, 2);
    s.pos[2] = centre(1, 2);
    tick(&mut s, &IDLE, false, &cfg);
    assert_eq!(
        (s.range[0], s.range[2]),
        (cfg.start_range + 1, cfg.start_range)
    );
}

#[test]
fn knockback_on_a_tie_is_horizontal_and_moves_136_qpx() {
    let (mut s, mut cfg) = open();
    cfg.fuse = 1;
    resting_bomb(&mut s, 3, 3, 1);
    s.bombs[0].range = 1;
    s.pos[0] = centre(1, 5); // 128 qpx right of and above the bomb
    tick(&mut s, &IDLE, false, &cfg);
    assert_eq!(s.push[0], [KNOCK_SPEED, 0]);
    let (mut s, cfg) = open();
    s.pos[0] = centre(1, 3);
    s.push[0] = [KNOCK_SPEED, 0];
    for _ in 0..20 {
        tick(&mut s, &IDLE, false, &cfg);
    }
    assert_eq!(s.pos[0][0], centre(1, 3)[0] + 136);
}

#[test]
fn a_push_stops_at_a_wall_and_never_kicks() {
    let (mut s, cfg) = open();
    s.push[0] = [-KNOCK_SPEED, 0]; // the border is 8 qpx to the left
    tick(&mut s, &IDLE, false, &cfg);
    assert_eq!((s.pos[0][0], s.push[0]), (CELL + BOMBER_HALF, [0, 0]));
    let (mut s, cfg) = open();
    resting_bomb(&mut s, 1, 4, 1);
    s.pos[0] = centre(1, 2);
    s.push[0] = [KNOCK_SPEED, 0];
    let kicks: i32 = (0..10)
        .map(|_| tick(&mut s, &IDLE, false, &cfg).kicks[0])
        .sum();
    assert_eq!(kicks, 0);
    assert!(!s.bombs[0].moving());
}

#[test]
fn a_kick_needs_the_bomber_within_4_px_of_the_bomb_line() {
    // One tick: the corner slide takes 8 qpx off first, so 24 and 25 become 16 and 17.
    for (dy, kicked) in [(24, true), (25, false)] {
        let (mut s, cfg) = open();
        let g = s.g;
        for r in 1..g - 1 {
            for c in 1..g - 1 {
                s.board[r * g + c] = PASSAGE; // no pillars, so only the line rule matters
            }
        }
        resting_bomb(&mut s, 1, 5, 1);
        s.pos[0] = [
            centre(1, 5)[0] - BOMB_HALF - BOMBER_HALF - 1,
            centre(1, 5)[1] + dy,
        ];
        let ev = tick(&mut s, &with(RIGHT), true, &cfg);
        assert_eq!(ev.kicks[0] > 0, kicked, "offset {dy} qpx");
    }
}

#[test]
fn a_bomb_moving_across_the_line_counts_as_a_wall_even_when_on_it() {
    let (mut s, cfg) = open();
    s.pos[0] = centre(13, 13);
    resting_bomb(&mut s, 1, 3, 1);
    resting_bomb(&mut s, 3, 5, 1);
    (s.bombs[0].x, s.bombs[0].vx) = (centre(1, 5)[0] - CELL - 1, KICK_SPEED);
    s.bombs[1].y = centre(1, 5)[1]; // on row 1's line now, moving down along column 5
    s.bombs[1].vy = 10;
    tick(&mut s, &IDLE, false, &cfg); // bomb 0 moves first and meets bomb 1 on the line
    assert_eq!((s.bombs[0].vx, s.bombs[1].vx), (-KICK_SPEED / 2, 0));
}

#[test]
fn three_and_four_bomb_hits_give_the_same_speeds_in_any_bomb_order() {
    // Row 1, bombs in contact: (A hits B, A and C hit B) and (A hits B, B hits C, D hits C).
    let cases: [&[(i32, i32)]; 2] = [
        &[(200, 20), (264, 10), (328, -10)],
        &[(200, 20), (264, 10), (328, 0), (392, -15)],
    ];
    for case in cases {
        let run = |order: &[usize]| {
            let (mut s, cfg) = open();
            s.pos[0] = centre(13, 13);
            for &k in order {
                resting_bomb(&mut s, 1, 3, 1);
                let b = s.bombs.last_mut().unwrap();
                (b.x, b.vx) = (case[k].0 - 1, case[k].1);
            }
            tick(&mut s, &IDLE, false, &cfg);
            let mut v: Vec<(i32, i32)> = s.bombs.iter().map(|b| (b.x, b.vx)).collect();
            v.sort();
            v.iter().map(|&(_, vx)| vx).collect::<Vec<_>>()
        };
        let n = case.len();
        let forward: Vec<usize> = (0..n).collect();
        let backward: Vec<usize> = (0..n).rev().collect();
        assert_eq!(run(&forward), run(&backward), "{case:?}");
        if n == 3 {
            // A and C both hit B, so B is a wall for them: A -20/2 = -10, C would bounce to 5.
            // B hit C, so B takes C's -10 and C receives B's 10, which replaces its bounce.
            assert_eq!(run(&forward), [-10, -10, 10]);
        }
    }
}

#[test]
fn a_bomber_that_presses_bomb_stands_still_for_the_step() {
    let (mut s, cfg) = open();
    let start = s.pos[0];
    step(&mut s, &with(BOMB), &cfg);
    assert_eq!(s.pos[0], start);
}

#[test]
fn a_common_last_death_is_a_draw() {
    let (mut s, cfg) = open();
    s.alive[2] = false;
    s.alive[3] = false;
    let g = s.g;
    for i in 0..2 {
        let (r, c) = cell_of(s.pos[i]);
        s.flame_life[r * g + c] = 5;
    }
    let ev = tick(&mut s, &IDLE, false, &cfg);
    assert!(ev.done && ev.winner == -1);
}

#[test]
fn an_item_under_wood_survives_two_blasts_at_once() {
    let (mut s, mut cfg) = open();
    cfg.fuse = 1;
    let g = s.g;
    s.board[g + 5] = WOOD;
    s.items[g + 5] = ITEM_RANGE;
    resting_bomb(&mut s, 1, 3, 1);
    resting_bomb(&mut s, 1, 7, 1);
    s.pos[0] = centre(13, 13);
    tick(&mut s, &IDLE, false, &cfg);
    assert_eq!((s.board[g + 5], s.items[g + 5]), (PASSAGE, ITEM_RANGE));
}

/// Bot games last long enough and have kicks. Run with
/// `cargo test --release bots_make_physics_happen -- --ignored --nocapture`.
#[test]
#[ignore]
fn bots_make_physics_happen() {
    use crate::bots::{bot_actions, sample_style};
    let cfg = Config::default();
    let (games, mut ticks, mut kicks, mut wins) = (200, 0i64, 0i64, 0);
    let start = std::time::Instant::now();
    for seed in 0..games {
        let mut rng = Rng::new(seed, 7);
        let mut s = reset(&cfg, &mut Rng::new(seed, 0));
        let styles = std::array::from_fn(|_| sample_style(&mut rng));
        loop {
            let a = bot_actions(&s, &cfg, &styles, &mut rng);
            let ev = step(&mut s, &a, &cfg);
            kicks += ev.kicks.iter().map(|&k| k as i64).sum::<i64>();
            if ev.done {
                wins += (ev.winner >= 0) as i32;
                break;
            }
        }
        ticks += s.tick as i64;
    }
    let secs = start.elapsed().as_secs_f64();
    let per_game = ticks as f64 / games as f64 / 20.0;
    let kicks_per = kicks as f64 / (games * A as u64) as f64;
    println!("{per_game:.1} s per game, {kicks_per:.2} kicks per bomber per game, {wins} of {games} decided, {:.0} bomber-ticks/s on 1 core", ticks as f64 * A as f64 / secs);
    assert!(per_game >= 30.0, "games last {per_game:.1} s");
    assert!(kicks_per >= 1.0, "{kicks_per:.2} kicks per bomber per game");
}

/// A bot on its own bomb with 30 ticks of fuse left: the escape takes 24 ticks, so it fails the
/// 16-tick margin. A careful bot still runs and lives; the data bot's search finds no escape.
#[test]
fn a_careful_bot_escapes_its_bomb_when_the_margin_is_gone() {
    use crate::bots::{bot_actions, Style};
    let cfg = Config {
        wood_prob: 0.0,
        ..Config::default()
    };
    let mut s = reset(&cfg, &mut Rng::new(0, 0));
    for (i, c) in [(1, 15), (2, 11), (3, 7)] {
        s.pos[i] = centre(15, c);
    }
    s.pos[0] = centre(1, 3);
    resting_bomb(&mut s, 1, 3, 0);
    s.bombs[0].fuse = cfg.fuse - 30;
    s.bombs[0].pass[0] = true;
    let style = Style {
        epsilon: 0.0,
        bomb_rate: 0.0,
        aggression: 0,
        kick_rate: 0.0,
        careful: true,
    };
    let mut rng = Rng::new(0, 1);
    for _ in 0..25 {
        let a = bot_actions(&s, &cfg, &[style; A], &mut rng);
        step(&mut s, &[a[0], STOP, STOP, STOP], &cfg);
    }
    assert!(s.bombs.is_empty() && s.alive[0]); // the blast is over and the bot lives
}

/// A bot on its own fresh range-1 bomb at (1, 3): the nearest safe cells, 2 cells away, are all
/// in knockback reach, which pushes a bomber about 2 cells. The data bot runs to the first, (1,
/// 1); a careful bot runs 3 cells, to (1, 6), out of reach.
#[test]
fn a_careful_bot_escapes_out_of_knockback_reach() {
    use crate::bots::{bot_actions, Style};
    let cfg = Config {
        wood_prob: 0.0,
        ..Config::default()
    };
    let mut s = reset(&cfg, &mut Rng::new(0, 0));
    for (i, c) in [(1, 15), (2, 11), (3, 7)] {
        s.pos[i] = centre(15, c);
    }
    s.pos[0] = centre(1, 3);
    resting_bomb(&mut s, 1, 3, 0);
    s.bombs[0].pass[0] = true;
    s.bombs[0].range = 1;
    let style = |careful| Style {
        epsilon: 0.0,
        bomb_rate: 0.0,
        aggression: 0,
        kick_rate: 0.0,
        careful,
    };
    let first = |careful| bot_actions(&s, &cfg, &[style(careful); A], &mut Rng::new(0, 1))[0];
    assert_eq!((first(false), first(true)), (LEFT, RIGHT));
}

/// Fire burns on (1, 4) next to a bot at (1, 3). A data bot that acts at random sometimes walks
/// right into it; a careful one never does.
#[test]
fn a_careful_bot_takes_no_random_step_into_fire() {
    use crate::bots::{bot_actions, Style};
    let (mut s, cfg) = open();
    s.pos[0] = centre(1, 3);
    s.flame_life[s.g + 4] = cfg.flame_life;
    let right = |careful| {
        let style = Style {
            epsilon: 1.0,
            bomb_rate: 0.0,
            aggression: 0,
            kick_rate: 0.0,
            careful,
        };
        (0..200)
            .filter(|&k| bot_actions(&s, &cfg, &[style; A], &mut Rng::new(k, 1))[0] == RIGHT)
            .count()
    };
    assert!(right(false) > 0 && right(true) == 0);
}
