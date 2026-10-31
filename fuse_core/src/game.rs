//! Game constants, the fixed board layout and a small RNG.
//! Codes match `bomberwm.env.config` in Python.

pub const A: usize = 4;
pub const PASSAGE: i8 = 0;
pub const RIGID: i8 = 1;
pub const WOOD: i8 = 2;
pub const NO_ITEM: i8 = 0;
pub const ITEM_AMMO: i8 = 1;
pub const ITEM_RANGE: i8 = 2;
pub const STOP: i8 = 0;
pub const UP: i8 = 1;
pub const DOWN: i8 = 2;
pub const LEFT: i8 = 3;
pub const RIGHT: i8 = 4;
pub const BOMB: i8 = 5;
pub const NUM_ACTIONS: i8 = 6;
pub const TEAM: [usize; A] = [0, 1, 0, 1];

/// A g x g board: rigid border, pillars on even rows and columns, passage elsewhere.
pub fn fixed_board_g(g: usize) -> Vec<i8> {
    let mut board = vec![PASSAGE; g * g];
    for r in 0..g {
        for c in 0..g {
            let border = r == 0 || c == 0 || r == g - 1 || c == g - 1;
            let pillar = r % 2 == 0 && c % 2 == 0;
            if border || pillar {
                board[r * g + c] = RIGID;
            }
        }
    }
    board
}

/// xoshiro256** seeded through SplitMix64.
#[derive(Clone)]
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut x = seed ^ stream.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Rng([next(), next(), next(), next()])
    }

    pub fn u64(&mut self) -> u64 {
        let s = &mut self.0;
        let out = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Uniform in [0, 1).
    pub fn f64(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.f64() * n as f64) as usize
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
}
