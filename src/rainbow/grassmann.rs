//! Ray geometry tables (`BETWEEN`, `LINE_THROUGH`, `ALL_RAYS`) and exact stack-allocated
//! `F_4093` Rado/Edmonds matroid-ordered weighted Grassmann defense-overloading solver.

use crate::{
    core::{Color, PIECES, Piece, Position, bishop_attacks, rook_attacks},
    eval::VALUES,
};

/// 12-bit prime field `F_4093`: inverse table is 8 KiB (L1-resident), `4093^2 < u32::MAX`.
pub const GRASSMANN_PRIME: u32 = 4093;

const INV_MOD: [u16; GRASSMANN_PRIME as usize] = build_inv_mod();
const PHASE_WEIGHT: [[u16; 64]; 64] = build_phase_weights();

const fn mod_pow(mut base: u32, mut exp: u32, m: u32) -> u32 {
    let mut acc = 1u32;
    base %= m;
    while exp > 0 {
        if exp & 1 != 0 {
            acc = (acc * base) % m;
        }
        base = (base * base) % m;
        exp >>= 1;
    }
    acc
}

const fn build_inv_mod() -> [u16; GRASSMANN_PRIME as usize] {
    let mut table = [0u16; GRASSMANN_PRIME as usize];
    let mut a = 1u32;
    while a < GRASSMANN_PRIME {
        table[a as usize] = mod_pow(a, GRASSMANN_PRIME - 2, GRASSMANN_PRIME) as u16;
        a += 1;
    }
    table
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

const fn build_phase_weights() -> [[u16; 64]; 64] {
    let mut table = [[1u16; 64]; 64];
    let mut t = 0usize;
    while t < 64 {
        let mut d = 0usize;
        while d < 64 {
            let h = splitmix64((((t as u64) << 8) | (d as u64)) ^ 0x2026_1207_c0de_cafe);
            table[t][d] = (1 + (h % (GRASSMANN_PRIME as u64 - 1))) as u16;
            d += 1;
        }
        t += 1;
    }
    table
}

/// Exact ray bitmask between `a` and `b` (exclusive), and full line through `a` and `b`.
pub static BETWEEN: [[u64; 64]; 64] = build_between();
pub static LINE_THROUGH: [[u64; 64]; 64] = build_line_through();

/// All 4 lines (rank, file, both diagonals) intersecting `sq`.
pub const ALL_RAYS: [u64; 64] = build_all_rays();

const fn signum_i8(x: i8) -> i8 {
    if x > 0 {
        1
    } else if x < 0 {
        -1
    } else {
        0
    }
}

const fn build_between() -> [[u64; 64]; 64] {
    let mut table = [[0u64; 64]; 64];
    let mut a = 0usize;
    while a < 64 {
        let (ra, fa) = ((a / 8) as i8, (a % 8) as i8);
        let mut b = 0usize;
        while b < 64 {
            if a != b {
                let (rb, fb) = ((b / 8) as i8, (b % 8) as i8);
                let (dr, df) = (rb - ra, fb - fa);
                if dr == 0 || df == 0 || dr.abs() == df.abs() {
                    let (sr, sf) = (signum_i8(dr), signum_i8(df));
                    let (mut r, mut f) = (ra + sr, fa + sf);
                    let mut mask = 0u64;
                    while r != rb || f != fb {
                        mask |= 1u64 << ((r * 8 + f) as u8);
                        r += sr;
                        f += sf;
                    }
                    table[a][b] = mask;
                }
            }
            b += 1;
        }
        a += 1;
    }
    table
}

const fn build_line_through() -> [[u64; 64]; 64] {
    let mut table = [[0u64; 64]; 64];
    let mut a = 0usize;
    while a < 64 {
        let (ra, fa) = ((a / 8) as i8, (a % 8) as i8);
        let mut b = 0usize;
        while b < 64 {
            if a != b {
                let (rb, fb) = ((b / 8) as i8, (b % 8) as i8);
                let (dr, df) = (rb - ra, fb - fa);
                if dr == 0 || df == 0 || dr.abs() == df.abs() {
                    let (sr, sf) = (signum_i8(dr), signum_i8(df));
                    let mut mask = (1u64 << a) | (1u64 << b);
                    let (mut r, mut f) = (ra + sr, fa + sf);
                    while r >= 0 && r < 8 && f >= 0 && f < 8 {
                        mask |= 1u64 << ((r * 8 + f) as u8);
                        r += sr;
                        f += sf;
                    }
                    let (mut r, mut f) = (ra - sr, fa - sf);
                    while r >= 0 && r < 8 && f >= 0 && f < 8 {
                        mask |= 1u64 << ((r * 8 + f) as u8);
                        r -= sr;
                        f -= sf;
                    }
                    table[a][b] = mask;
                }
            }
            b += 1;
        }
        a += 1;
    }
    table
}

const fn build_all_rays() -> [u64; 64] {
    let dirs: [(i8, i8); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];
    let mut table = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let (r0, f0) = ((sq / 8) as i8, (sq % 8) as i8);
        let mut mask = 1u64 << sq;
        let mut d = 0;
        while d < 8 {
            let (dr, df) = dirs[d];
            let (mut r, mut f) = (r0 + dr, f0 + df);
            while r >= 0 && r < 8 && f >= 0 && f < 8 {
                mask |= 1u64 << ((r * 8 + f) as u8);
                r += dr;
                f += df;
            }
            d += 1;
        }
        table[sq] = mask;
        sq += 1;
    }
    table
}

/// Exact absolute pin rays for `color`: `(pinned_mask, pin_ray_by_sq)`.
#[inline]
fn pin_rays(position: &Position, color: Color) -> (u64, [u64; 64]) {
    let king = position.king_square(color);
    let own = position.occupancy(color);
    let opp = color.opposite();
    let occ = position.occupied();
    let opp_ortho = position.pieces(opp, Piece::Rook) | position.pieces(opp, Piece::Queen);
    let opp_diag = position.pieces(opp, Piece::Bishop) | position.pieces(opp, Piece::Queen);

    let mut pinned = 0u64;
    let mut rays = [u64::MAX; 64];
    let mut pinners = (rook_attacks(king, 0) & opp_ortho) | (bishop_attacks(king, 0) & opp_diag);
    while pinners != 0 {
        let pinner = pinners.trailing_zeros() as u8;
        pinners &= pinners - 1;
        let between = BETWEEN[king as usize][pinner as usize] & occ;
        if between.count_ones() == 1 && (between & own) != 0 {
            let p_sq = between.trailing_zeros() as usize;
            pinned |= between;
            rays[p_sq] = LINE_THROUGH[king as usize][pinner as usize];
        }
    }
    (pinned, rays)
}

/// Output of the single-pass Rado/Edmonds weighted Grassmann overload solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GrassmannOverload {
    pub targets: u8,
    pub defenders: u8,
    pub rank: u8,
    pub defended_weight: i32,
    pub dropped_weight: i32,
    pub max_dropped_weight: i32,
    /// True only when every attacked target had >= 1 legal defender (pure overload, not hanging).
    pub pure_overload: bool,
}

/// Stack-allocated `F_4093` matroid-ordered row reduction over a weighted bipartite graph.
/// `targets` holds `(target_id, weight, defender_bitmask)` (up to 16 targets, 16 defenders).
pub fn matroid_grassmann_solve(
    targets: &[(u8, i32, u64)],
    defender_ids: &[u8],
) -> GrassmannOverload {
    let t_len = targets.len().min(16);
    let d_len = defender_ids.len().min(16);
    if t_len == 0 {
        return GrassmannOverload::default();
    }

    let mut order = [0usize; 16];
    for (i, slot) in order.iter_mut().enumerate().take(t_len) {
        *slot = i;
    }
    for i in 1..t_len {
        let key = order[i];
        let kw = targets[key].1;
        let mut j = i;
        while j > 0 && targets[order[j - 1]].1 < kw {
            order[j] = order[j - 1];
            j -= 1;
        }
        order[j] = key;
    }

    let pure_overload = targets.iter().take(t_len).all(|&(_, _, mask)| mask != 0);

    let mut has_pivot = [false; 16];
    let mut basis = [[0u16; 16]; 16];
    let mut row = [0u16; 16];
    let mut rank = 0u8;
    let mut defended_weight = 0i32;
    let mut dropped_weight = 0i32;
    let mut max_dropped_weight = 0i32;

    for &idx in order.iter().take(t_len) {
        let (t_id, weight, d_mask) = targets[idx];
        if d_mask == 0 || d_len == 0 {
            dropped_weight += weight;
            max_dropped_weight = max_dropped_weight.max(weight);
            continue;
        }

        let w_row = &PHASE_WEIGHT[(t_id & 63) as usize];
        for (col, &d_id) in defender_ids.iter().enumerate().take(d_len) {
            row[col] = if (d_mask >> d_id) & 1 != 0 {
                w_row[(d_id & 63) as usize]
            } else {
                0
            };
        }

        let mut piv_col = None;
        for col in 0..d_len {
            let val = row[col] as u32;
            if val == 0 {
                continue;
            }
            if has_pivot[col] {
                let brow = &basis[col];
                for c in col..d_len {
                    let bval = brow[c] as u32;
                    if bval != 0 {
                        let prod = (val * bval) % GRASSMANN_PRIME;
                        let cur = row[c] as u32;
                        row[c] = if cur >= prod {
                            (cur - prod) as u16
                        } else {
                            (cur + GRASSMANN_PRIME - prod) as u16
                        };
                    }
                }
            } else {
                piv_col = Some(col);
                break;
            }
        }

        if let Some(pcol) = piv_col {
            let inv = INV_MOD[row[pcol] as usize] as u32;
            has_pivot[pcol] = true;
            for c in pcol..d_len {
                basis[pcol][c] = ((row[c] as u32 * inv) % GRASSMANN_PRIME) as u16;
            }
            rank += 1;
            defended_weight += weight;
        } else {
            dropped_weight += weight;
            max_dropped_weight = max_dropped_weight.max(weight);
        }
    }

    GrassmannOverload {
        targets: t_len as u8,
        defenders: d_len as u8,
        rank,
        defended_weight,
        dropped_weight,
        max_dropped_weight,
        pure_overload: pure_overload && dropped_weight > 0,
    }
}

/// Pin-filtered weighted Grassmann defense overloading for `def_side`.
pub(crate) fn chess_grassmann_overload(
    position: &Position,
    def_side: Color,
    opp_attacks_all: u64,
) -> GrassmannOverload {
    let opp = def_side.opposite();
    let king = position.king_square(def_side);
    let friendly_nonking = position.occupancy(def_side) & !(1u64 << king);
    let attacked = friendly_nonking & opp_attacks_all;
    if attacked.count_ones() < 2 {
        return GrassmannOverload::default();
    }

    let (pinned_mask, rays) = pin_rays(position, def_side);
    let mut targets = [(0u8, 0i32, 0u64); 16];
    let mut t_len = 0usize;
    let mut all_defs_mask = 0u64;

    let mut tmp = attacked;
    while tmp != 0 && t_len < 16 {
        let sq = tmp.trailing_zeros() as u8;
        tmp &= tmp - 1;
        let Some((_, piece)) = position.piece_at(sq) else {
            continue;
        };
        let target_val = VALUES[piece.index()];

        let eatts = position.attackers_to(sq, opp);
        let mut min_att_val = 1000i32;
        for pt in PIECES {
            if eatts & position.pieces(opp, pt) != 0 {
                let v = if pt == Piece::King {
                    1000
                } else {
                    VALUES[pt.index()]
                };
                min_att_val = min_att_val.min(v);
                break;
            }
        }
        let save_val = target_val.min(min_att_val);

        let mut legal_defs = 0u64;
        let mut d_tmp = position.attackers_to(sq, def_side);
        while d_tmp != 0 {
            let d_sq = d_tmp.trailing_zeros() as u8;
            d_tmp &= d_tmp - 1;
            if d_sq == king {
                if eatts.count_ones() >= 2 {
                    continue;
                }
            } else if (pinned_mask >> d_sq) & 1 != 0 && (rays[d_sq as usize] >> sq) & 1 == 0 {
                continue;
            }
            legal_defs |= 1u64 << d_sq;
        }
        all_defs_mask |= legal_defs;
        targets[t_len] = (sq, save_val, legal_defs);
        t_len += 1;
    }

    let mut defender_ids = [0u8; 16];
    let mut d_len = 0usize;
    let mut d_tmp = all_defs_mask;
    while d_tmp != 0 && d_len < 16 {
        defender_ids[d_len] = d_tmp.trailing_zeros() as u8;
        d_tmp &= d_tmp - 1;
        d_len += 1;
    }

    matroid_grassmann_solve(&targets[..t_len], &defender_ids[..d_len])
}
