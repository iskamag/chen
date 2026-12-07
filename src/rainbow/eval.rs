//! Pure-Integer Sun Lens-Flare + Sword Fresnel BRDF + `4x4` Mirror-PU Radiance Cascade +
//! `u64` Promotion Horizon Bit-Wave Evaluator.
//!
//! ZERO piece-square tables. ZERO named chess heuristics. ZERO floating-point arithmetic.

use super::grassmann::chess_grassmann_overload;
use crate::{
    core::{Color, KING_ATTACKS, KNIGHT_ATTACKS, Piece, Position, bishop_attacks, rook_attacks},
    eval::{Evaluator, VALUES},
};

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = 0x8080_8080_8080_8080;
const RANK_1: u64 = 0x0000_0000_0000_00FF;
const RANK_2: u64 = 0x0000_0000_0000_FF00;
const RANK_7: u64 = 0x00FF_0000_0000_0000;
const RANK_8: u64 = 0xFF00_0000_0000_0000;
const EDGE_MASK: u64 = RANK_1 | RANK_8 | FILE_A | FILE_H;

// Fixed-point Q4 square-root LUT: round(sqrt(i) * 16) for i in 0..=64
const ISQRT16: [i32; 65] = [
    0, 16, 23, 28, 32, 36, 39, 42, 45, 48, 51, 53, 55, 58, 60, 62, 64, 66, 68, 70, 72, 73, 75, 77,
    78, 80, 82, 83, 85, 86, 88, 89, 91, 92, 93, 95, 96, 97, 99, 100, 101, 102, 104, 105, 106, 107,
    109, 110, 111, 112, 113, 114, 115, 116, 117, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128,
];

// Optical Q8 transmittance LUT for 2x2 block pawn count k in 0..=4: round(218 / (1 + 0.65 * k))
const TRANS_LUT: [i32; 5] = [218, 132, 95, 74, 60];

// Fixed-point Q8 reciprocal LUT for 2 / (2 + def) where def in 0..=4
const INV_DEF_Q8: [i32; 5] = [256, 171, 128, 102, 85];

const fn build_block_4x4() -> [u64; 16] {
    let mut out = [0u64; 16];
    let mut br = 0;
    while br < 4 {
        let mut bf = 0;
        while bf < 4 {
            let mut m = 0u64;
            let mut dr = 0;
            while dr < 2 {
                let mut df = 0;
                while df < 2 {
                    m |= 1u64 << ((br * 2 + dr) * 8 + (bf * 2 + df));
                    df += 1;
                }
                dr += 1;
            }
            out[br * 4 + bf] = m;
            bf += 1;
        }
        br += 1;
    }
    out
}

/// Precomputed 4x4 Mirror-PU Kaleidoscope rays: `(target_cell_idx, wall_bounce_shift)`.
const fn build_mirror_pu_rays() -> [[[(u8, u8); 3]; 8]; 16] {
    let dirs: [(i32, i32); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];
    let mut out = [[[(0u8, 0u8); 3]; 8]; 16];
    let mut r: i32 = 0;
    while r < 4 {
        let mut f: i32 = 0;
        while f < 4 {
            let idx0 = (r * 4 + f) as usize;
            let mut d = 0;
            while d < 8 {
                let (mut cr, mut cf) = (r, f);
                let (mut cdr, mut cdf) = dirs[d];
                let mut bounced = 0u8;
                let mut s = 0;
                while s < 3 {
                    let (mut nr, mut nf) = (cr + cdr, cf + cdf);
                    if nr < 0 || nr >= 4 || nf < 0 || nf >= 4 {
                        bounced += 1;
                        if nr < 0 {
                            cdr = -cdr;
                            nr = 0;
                        } else if nr >= 4 {
                            cdr = -cdr;
                            nr = 3;
                        }
                        if nf < 0 {
                            cdf = -cdf;
                            nf = 0;
                        } else if nf >= 4 {
                            cdf = -cdf;
                            nf = 3;
                        }
                    }
                    cr = nr;
                    cf = nf;
                    out[idx0][d][s] = ((cr * 4 + cf) as u8, bounced);
                    s += 1;
                }
                d += 1;
            }
            f += 1;
        }
        r += 1;
    }
    out
}

static BLOCK_4X4: [u64; 16] = build_block_4x4();
static MIRROR_PU_RAYS: [[[(u8, u8); 3]; 8]; 16] = build_mirror_pu_rays();

#[inline(always)]
fn popcnt(bb: u64) -> i32 {
    bb.count_ones() as i32
}

#[inline(always)]
fn bishop_1_and_2(mut bb: u64, occ: u64) -> (u64, u64) {
    let (mut a1, mut a2) = (0u64, 0u64);
    while bb != 0 {
        let sq = bb.trailing_zeros() as u8;
        bb &= bb - 1;
        let r1 = bishop_attacks(sq, occ);
        a1 |= r1;
        a2 |= bishop_attacks(sq, occ & !r1) & !r1;
    }
    (a1, a2)
}

#[inline(always)]
fn rook_1_and_2(mut bb: u64, occ: u64) -> (u64, u64) {
    let (mut a1, mut a2) = (0u64, 0u64);
    while bb != 0 {
        let sq = bb.trailing_zeros() as u8;
        bb &= bb - 1;
        let r1 = rook_attacks(sq, occ);
        a1 |= r1;
        a2 |= rook_attacks(sq, occ & !r1) & !r1;
    }
    (a1, a2)
}

#[inline(always)]
fn queen_1_and_2(mut bb: u64, occ: u64) -> (u64, u64) {
    let (mut a1, mut a2) = (0u64, 0u64);
    while bb != 0 {
        let sq = bb.trailing_zeros() as u8;
        bb &= bb - 1;
        let b1 = bishop_attacks(sq, occ);
        let r1 = rook_attacks(sq, occ);
        a1 |= b1 | r1;
        a2 |= (bishop_attacks(sq, occ & !b1) & !b1) | (rook_attacks(sq, occ & !r1) & !r1);
    }
    (a1, a2)
}

#[inline(always)]
fn sun_flare_ortho(ko: u8, occ: u64) -> (u64, u64, u64, u64) {
    let s1 = rook_attacks(ko, occ);
    let s2 = rook_attacks(ko, occ & !s1) & !s1;
    let s3 = rook_attacks(ko, occ & !(s1 | s2)) & !(s1 | s2);
    let mut billiard = 0u64;
    let mut edges = s1 & EDGE_MASK & !occ;
    let ko_file = ko % 8;
    while edges != 0 {
        let esq = edges.trailing_zeros() as u8;
        edges &= edges - 1;
        let perp_mask = if (esq % 8) == ko_file {
            0xFFu64 << ((esq / 8) * 8)
        } else {
            FILE_A << (esq % 8)
        };
        billiard |= rook_attacks(esq, occ) & perp_mask;
    }
    (s1, s2, s3, billiard)
}

#[inline(always)]
fn sun_flare_diag(ko: u8, occ: u64) -> (u64, u64, u64) {
    let s1 = bishop_attacks(ko, occ);
    let s2 = bishop_attacks(ko, occ & !s1) & !s1;
    let mut billiard = 0u64;
    let mut edges = s1 & EDGE_MASK & !occ;
    let ko_bit = 1u64 << ko;
    while edges != 0 {
        let esq = edges.trailing_zeros() as u8;
        edges &= edges - 1;
        billiard |= bishop_attacks(esq, occ) & !s1 & !ko_bit;
    }
    (s1, s2, billiard)
}

#[inline(always)]
fn sample_mirror_pu_probe(idx0: usize, emit: &[i32; 16], trans: &[i32; 16], steps: usize) -> i32 {
    let mut acc = 0i32;
    for ray in &MIRROR_PU_RAYS[idx0] {
        let mut vis = 256i32;
        for &(cidx_u8, bounced) in &ray[..steps] {
            let v_eff = vis >> bounced;
            if v_eff < 16 {
                break;
            }
            let cidx = cidx_u8 as usize;
            acc += (v_eff * emit[cidx]) >> 8;
            vis = (vis * trans[cidx]) >> 8;
        }
    }
    acc >> 3
}

/// Compact Rainbow Spectral Fingerprint across optical cascades (White minus Black).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RainbowSpectrum {
    pub king_violet: i16,
    pub king_blue: i16,
    pub king_cyan: i16,
    pub matter_blue: i16,
    pub matter_cyan: i16,
    pub interf_violet: i16,
    pub promo_red: i16,
}

/// Output packet of a single Rainbow Radiance evaluation (zero-float hot path).
#[derive(Clone, Copy, Debug)]
pub struct RainbowEvalOut {
    pub score_stm: i32,
    pub spectrum: RainbowSpectrum,
    pub stm_overloaded: bool,
    pub stm_hidden_king_xray: bool,
}

/// Pure-Integer Sun Lens-Flare + Sword BRDF + `4x4` Mirror-PU Radiance Cascade Evaluator.
#[derive(Default)]
pub struct RainbowEval;

impl RainbowEval {
    /// Run the unified pure-integer Sun/Sword/Mirror-PU Radiance Cascade (`steps` in 1..=3).
    pub fn evaluate_prism(pos: &Position, steps: usize, with_grassmann: bool) -> RainbowEvalOut {
        let n_steps = steps.clamp(1, 3);
        let occ = [pos.occupancy(Color::White), pos.occupancy(Color::Black)];
        let occ_all = occ[0] | occ[1];

        let bb = [
            [
                pos.pieces(Color::White, Piece::Pawn),
                pos.pieces(Color::White, Piece::Knight),
                pos.pieces(Color::White, Piece::Bishop),
                pos.pieces(Color::White, Piece::Rook),
                pos.pieces(Color::White, Piece::Queen),
                pos.pieces(Color::White, Piece::King),
            ],
            [
                pos.pieces(Color::Black, Piece::Pawn),
                pos.pieces(Color::Black, Piece::Knight),
                pos.pieces(Color::Black, Piece::Bishop),
                pos.pieces(Color::Black, Piece::Rook),
                pos.pieces(Color::Black, Piece::Queen),
                pos.pieces(Color::Black, Piece::King),
            ],
        ];
        let ksq = [pos.king_square(Color::White), pos.king_square(Color::Black)];

        let material = (popcnt(bb[0][0]) - popcnt(bb[1][0])) * VALUES[0]
            + (popcnt(bb[0][1]) - popcnt(bb[1][1])) * VALUES[1]
            + (popcnt(bb[0][2]) - popcnt(bb[1][2])) * VALUES[2]
            + (popcnt(bb[0][3]) - popcnt(bb[1][3])) * VALUES[3]
            + (popcnt(bb[0][4]) - popcnt(bb[1][4])) * VALUES[4];

        // ---- Cascade 0: Exact 1-hop & 2-blocker metallic X-ray sheen ----
        let mut a1 = [[0u64; 6]; 2];
        let mut a2 = [[0u64; 3]; 2];
        let mut att2 = [0u64; 2];
        let mut att_all = [0u64; 2];

        for c in 0..2 {
            let p = bb[c][0];
            a1[c][0] = if c == 0 {
                ((p & !FILE_A) << 7) | ((p & !FILE_H) << 9)
            } else {
                ((p & !FILE_A) >> 9) | ((p & !FILE_H) >> 7)
            };

            let mut n_att = 0u64;
            let mut m = bb[c][1];
            while m != 0 {
                n_att |= KNIGHT_ATTACKS[m.trailing_zeros() as usize];
                m &= m - 1;
            }
            a1[c][1] = n_att;

            let (b1, b2) = bishop_1_and_2(bb[c][2], occ_all);
            let (r1, r2) = rook_1_and_2(bb[c][3], occ_all);
            let (q1, q2) = queen_1_and_2(bb[c][4], occ_all);
            a1[c][2] = b1;
            a1[c][3] = r1;
            a1[c][4] = q1;
            a2[c][0] = b2;
            a2[c][1] = r2;
            a2[c][2] = q2;
            a1[c][5] = KING_ATTACKS[ksq[c] as usize];

            let mut seen1 = a1[c][0];
            let mut seen2 = 0u64;
            for &x in &a1[c][1..5] {
                seen2 |= seen1 & x;
                seen1 |= x;
            }
            att2[c] = seen2;
            att_all[c] = seen1 | a1[c][5];
        }

        let pawns_all = bb[0][0] | bb[1][0];
        let mut c1_trans = [0i32; 16];
        for (bidx, &bm) in BLOCK_4X4.iter().enumerate() {
            c1_trans[bidx] = TRANS_LUT[(pawns_all & bm).count_ones() as usize];
        }

        let mut c1_emit = [[0i32; 16]; 2];
        let mut c1_matter = [[0i32; 16]; 2];
        let mut c1_def = [[0i32; 16]; 2];

        let mut sun_v = [0i32; 2];
        let mut sun_b = [0i32; 2];
        let mut sun_pu90 = [0i32; 2];
        let mut sword_cut = [0i32; 2];
        let mut sword_life = [0i32; 2];
        let mut sword_glint = [0i32; 2];
        let mut promo_wave = [0i32; 2];

        for c in 0..2 {
            let opp = c ^ 1;
            let ko = ksq[opp];
            let own_o = occ[c];

            let z_p = a1[opp][0];
            let z_m = a1[opp][1] | a1[opp][2];
            let z_r = a1[opp][3];
            let z_all = att_all[opp];

            let bl_p = a1[c][0] & !own_o;
            let bl_n = a1[c][1] & !own_o & !z_p;
            let bl_b = a1[c][2] & !own_o & !z_p;
            let bl_r = a1[c][3] & !own_o & !(z_p | z_m);
            let bl_q = a1[c][4] & !own_o & !(z_p | z_m | z_r);
            let bl_all = bl_p | bl_n | bl_b | bl_r | bl_q;

            sword_life[c] = (6 * ISQRT16[bl_p.count_ones() as usize]
                + 22 * ISQRT16[bl_n.count_ones() as usize]
                + 24 * ISQRT16[bl_b.count_ones() as usize]
                + 18 * ISQRT16[bl_r.count_ones() as usize]
                + 9 * ISQRT16[bl_q.count_ones() as usize])
                >> 4;

            let own_diag_sl = bb[c][2] | bb[c][4];
            let own_ortho_sl = bb[c][3] | bb[c][4];
            let diag_aligned = popcnt((a1[c][2] | a1[c][4]) & own_diag_sl);
            let ortho_aligned = popcnt((a1[c][3] | a1[c][4]) & own_ortho_sl);
            let xray_all = a2[c][0] | a2[c][1] | a2[c][2];
            let batt_rays = ((a2[c][0] | a2[c][2]) & (a1[c][2] | a1[c][4]))
                | ((a2[c][1] | a2[c][2]) & (a1[c][3] | a1[c][4]));
            sword_glint[c] = 16 * popcnt(att2[c] & !z_p)
                + 6 * popcnt(att2[c] & z_p)
                + 8 * (diag_aligned + ortho_aligned)
                + 2 * popcnt(batt_rays & !own_o & !z_p);

            let opp_p = bb[opp][0];
            let opp_min = bb[opp][1] | bb[opp][2];
            let opp_maj = bb[opp][3] | bb[opp][4];
            let opp_heavy = opp_min | opp_maj;
            let light_cuts = 56 * popcnt(a1[c][0] & opp_heavy)
                + 40 * popcnt((a1[c][1] | a1[c][2]) & opp_maj)
                + 40 * popcnt(a1[c][3] & bb[opp][4]);
            let undef_cuts = 18 * popcnt(att_all[c] & (opp_p & !z_all))
                + 48 * popcnt(att_all[c] & (opp_min & !z_all))
                + 72 * popcnt(att_all[c] & (opp_maj & !z_all));
            let double_cuts = 32 * popcnt(att2[c] & opp_heavy & !att2[opp]);
            let xray_sheen =
                22 * popcnt(xray_all & (opp_maj | (1u64 << ko))) + 8 * popcnt(xray_all & opp_min);
            sword_cut[c] = light_cuts + undef_cuts + double_cuts + xray_sheen;

            let (so1, so2, so3, bill_o) = if own_ortho_sl != 0 {
                sun_flare_ortho(ko, occ_all)
            } else {
                (0, 0, 0, 0)
            };
            let (sd1, sd2, bill_d) = if own_diag_sl != 0 {
                sun_flare_diag(ko, occ_all)
            } else {
                (0, 0, 0)
            };
            let k_ring = KING_ATTACKS[ko as usize];
            let k_corona = k_ring | (1u64 << ko);
            let bokeh1 = KNIGHT_ATTACKS[ko as usize];

            let k_esc = popcnt(k_ring & !att_all[c]);
            let esc_den = 10 + 4 * k_esc;

            let k_open = k_corona & !opp_p;
            let k_shld = k_corona & opp_p;
            let v_raw = 16 * popcnt(a1[c][0] & k_open)
                + 6 * popcnt(a1[c][0] & k_shld)
                + 26 * popcnt(a1[c][1] & k_open)
                + 10 * popcnt(a1[c][1] & k_shld)
                + 26 * popcnt(a1[c][2] & k_open)
                + 10 * popcnt(a1[c][2] & k_shld)
                + 32 * popcnt(a1[c][3] & k_open)
                + 12 * popcnt(a1[c][3] & k_shld)
                + 44 * popcnt(a1[c][4] & k_open)
                + 16 * popcnt(a1[c][4] & k_shld)
                + 24 * popcnt(att2[c] & k_open)
                + 10 * popcnt(att2[c] & k_shld)
                + 36 * popcnt(own_ortho_sl & so1)
                + 20 * popcnt(own_ortho_sl & so2)
                + 8 * popcnt(own_ortho_sl & so3)
                + 32 * popcnt(own_diag_sl & sd1)
                + 12 * popcnt(own_diag_sl & sd2);
            sun_v[c] = (v_raw * 16) / esc_den;

            let b_raw = 26 * popcnt(bl_r & so1)
                + 14 * popcnt(bl_r & so2)
                + 6 * popcnt(bl_r & so3)
                + 24 * popcnt(bl_b & sd1)
                + 12 * popcnt(bl_b & sd2)
                + 28 * popcnt(bl_n & bokeh1)
                + 28 * popcnt(bl_q & (so1 | sd1 | k_ring))
                + 14 * popcnt(bl_q & (so2 | sd2))
                + 10 * popcnt(bl_n & k_ring)
                + 10 * popcnt(bl_b & k_ring)
                + 12 * popcnt(bl_r & k_ring)
                + 6 * popcnt(bl_p & (k_ring | bokeh1));
            sun_b[c] = (b_raw * 16) / esc_den;

            let pu90_raw = 16 * popcnt((own_ortho_sl | bl_r | bl_q) & bill_o)
                + 14 * popcnt((own_diag_sl | bl_b | bl_q) & bill_d);
            sun_pu90[c] = (pu90_raw * 16) / esc_den;

            if bb[c][0] != 0 {
                let mut clean = bb[c][0];
                let mut damped = 0u64;
                let mut p_sum = 0i32;
                let target_rank = if c == 0 { RANK_8 } else { RANK_1 };
                for (step, &wt) in [64i32, 44, 28, 16, 8].iter().enumerate() {
                    if clean == 0 && damped == 0 {
                        break;
                    }
                    let (c_fwd, d_fwd) = if c == 0 {
                        let mut cf = clean << 8;
                        if step == 0 {
                            let dbl = (((clean & RANK_2) << 8) & !occ_all) << 8;
                            cf |= dbl & !(occ_all | z_p);
                        }
                        (cf, damped << 8)
                    } else {
                        let mut cf = clean >> 8;
                        if step == 0 {
                            let dbl = (((clean & RANK_7) >> 8) & !occ_all) >> 8;
                            cf |= dbl & !(occ_all | z_p);
                        }
                        (cf, damped >> 8)
                    };
                    let next_clean = c_fwd & !(occ_all | z_p);
                    let next_damped = (d_fwd & !occ_all) | (c_fwd & z_p & !occ_all);
                    let amp =
                        4 * popcnt(next_clean & target_rank) + popcnt(next_damped & target_rank);
                    p_sum += wt * amp;
                    clean = next_clean;
                    damped = next_damped;
                }
                promo_wave[c] = p_sum >> 2;
            }

            let att2_safe = att2[c] & !z_p;
            let minors_c = bb[c][1] | bb[c][2];
            for (bidx, &bm) in BLOCK_4X4.iter().enumerate() {
                c1_emit[c][bidx] = 4 * popcnt(bl_all & bm)
                    + 6 * popcnt(att2_safe & bm)
                    + 2 * popcnt(xray_all & bm);
                if (own_o & bm) != 0 {
                    c1_matter[c][bidx] = popcnt(bb[c][0] & bm)
                        + 3 * popcnt(minors_c & bm)
                        + 5 * popcnt(bb[c][3] & bm)
                        + 9 * popcnt(bb[c][4] & bm);
                    c1_def[c][bidx] = popcnt(att_all[c] & bm);
                }
            }
        }

        // ---- Cascade 1: On-Demand 4x4 Mirror-PU Radiance Cascade Merge ----
        let k_blk = [
            (((ksq[0] as usize) / 8) / 2) * 4 + (((ksq[0] as usize) % 8) / 2),
            (((ksq[1] as usize) / 8) / 2) * 4 + (((ksq[1] as usize) % 8) / 2),
        ];
        let mut rad_k = [0i32; 2];
        let mut rad_m = [0i32; 2];
        let m_steps = n_steps.min(2);
        for c in 0..2 {
            let opp = c ^ 1;
            let kb = k_blk[opp];
            let mut rm_acc = 0i32;
            for bidx in 0..16 {
                let m_b = c1_matter[opp][bidx];
                if bidx == kb {
                    let r = sample_mirror_pu_probe(kb, &c1_emit[c], &c1_trans, n_steps);
                    rad_k[c] = (c1_trans[kb] * r) >> 6;
                    if m_b != 0 {
                        let def_idx = (c1_def[opp][bidx] as usize).min(4);
                        rm_acc += (m_b * r * INV_DEF_Q8[def_idx]) >> 8;
                    }
                } else if m_b != 0 {
                    let r = sample_mirror_pu_probe(bidx, &c1_emit[c], &c1_trans, m_steps);
                    let def_idx = (c1_def[opp][bidx] as usize).min(4);
                    rm_acc += (m_b * r * INV_DEF_Q8[def_idx]) >> 8;
                }
            }
            rad_m[c] = rm_acc >> 1;
        }

        let side_pot = |c: usize| -> i32 {
            let k_tot = (16 * sun_v[c] + 22 * sun_b[c] + 11 * sun_pu90[c] + 20 * rad_k[c]) >> 4;
            let m_tot = (14 * sword_cut[c] + 6 * rad_m[c]) >> 4;
            let g_tot = (9 * sword_glint[c] + 26 * sword_life[c]) >> 4;
            let km = ((k_tot.max(0) as u64) * (m_tot.max(0) as u64)).isqrt() as i32;
            let kg = ((k_tot.max(0) as u64) * (g_tot.max(0) as u64)).isqrt() as i32;
            18 * k_tot + 6 * m_tot + 5 * g_tot + 42 * promo_wave[c] + 10 * km + 6 * kg
        };

        let rainbow_cp = ((side_pot(0) - side_pot(1)) * 16) / 1000;

        let mut grassmann_cp = 0i32;
        let mut stm_overloaded = false;
        if with_grassmann {
            let ov_w = ((occ[0] & att_all[1]).count_ones() >= 2)
                .then(|| chess_grassmann_overload(pos, Color::White, att_all[1]));
            if let Some(ov) = ov_w
                && ov.pure_overload
            {
                let mult = if pos.side_to_move() == Color::Black {
                    30
                } else {
                    10
                };
                grassmann_cp -= (ov.max_dropped_weight * mult) / 100;
            }
            let ov_b = ((occ[1] & att_all[0]).count_ones() >= 2)
                .then(|| chess_grassmann_overload(pos, Color::Black, att_all[0]));
            if let Some(ov) = ov_b
                && ov.pure_overload
            {
                let mult = if pos.side_to_move() == Color::White {
                    30
                } else {
                    10
                };
                grassmann_cp += (ov.max_dropped_weight * mult) / 100;
            }
            stm_overloaded = if pos.side_to_move() == Color::White {
                ov_w.is_some_and(|o| o.pure_overload)
            } else {
                ov_b.is_some_and(|o| o.pure_overload)
            };
        }

        let total_white = material + rainbow_cp + grassmann_cp;
        let score_stm = if pos.side_to_move() == Color::White {
            total_white + 12
        } else {
            -total_white + 12
        };

        let mover = pos.side_to_move().index();
        let opp_k = ksq[mover ^ 1];
        let stm_hidden_king_xray =
            (((a2[mover][0] | a2[mover][1] | a2[mover][2]) >> opp_k) & 1) != 0;

        let clamp_i16 = |x: i32| x.clamp(-30_000, 30_000) as i16;
        RainbowEvalOut {
            score_stm,
            spectrum: RainbowSpectrum {
                king_violet: clamp_i16(sun_v[0] - sun_v[1]),
                king_blue: clamp_i16((sun_b[0] + sun_pu90[0]) - (sun_b[1] + sun_pu90[1])),
                king_cyan: clamp_i16(rad_k[0] - rad_k[1]),
                matter_blue: clamp_i16(sword_cut[0] - sword_cut[1]),
                matter_cyan: clamp_i16(rad_m[0] - rad_m[1]),
                interf_violet: clamp_i16(sword_glint[0] - sword_glint[1]),
                promo_red: clamp_i16(promo_wave[0] - promo_wave[1]),
            },
            stm_overloaded,
            stm_hidden_king_xray,
        }
    }
}

impl Evaluator for RainbowEval {
    fn name(&self) -> &'static str {
        "rainbow"
    }

    fn evaluate(&mut self, position: &Position) -> i32 {
        Self::evaluate_prism(position, 3, true).score_stm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_pu_and_billiard_geometry_are_exact() {
        let (target_south, bounced_south) = MIRROR_PU_RAYS[0][1][0];
        assert_eq!((target_south, bounced_south), (0, 1));

        let open_edge = Position::from_fen("7k/8/8/8/8/8/8/6K1 w - - 0 1").unwrap();
        let (_, _, _, bill_o) = sun_flare_ortho(6, open_edge.occupied());
        assert_ne!(bill_o & (1u64 << 56), 0);
        assert_ne!(bill_o & (1u64 << 63), 0);
    }

    #[test]
    fn rainbow_prism_is_strictly_color_antisymmetric() {
        let p_w = Position::from_fen(
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 2 8",
        )
        .unwrap();
        let p_b = Position::from_fen(
            "r1bq1rk1/pp1n1ppp/2pbpn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 b - - 2 8",
        )
        .unwrap();
        let ew = RainbowEval::evaluate_prism(&p_w, 3, true);
        let eb = RainbowEval::evaluate_prism(&p_b, 3, true);
        assert_eq!(ew.score_stm, eb.score_stm);
        assert_eq!(ew.spectrum.king_violet, -eb.spectrum.king_violet);
        assert_eq!(ew.spectrum.king_blue, -eb.spectrum.king_blue);
        assert_eq!(ew.spectrum.king_cyan, -eb.spectrum.king_cyan);
        assert_eq!(ew.spectrum.matter_blue, -eb.spectrum.matter_blue);
        assert_eq!(ew.spectrum.matter_cyan, -eb.spectrum.matter_cyan);
        assert_eq!(ew.spectrum.interf_violet, -eb.spectrum.interf_violet);
        assert_eq!(ew.spectrum.promo_red, -eb.spectrum.promo_red);
    }

    #[test]
    fn zero_feature_rainbow_solves_open_game_and_passed_pawn_statically() {
        let eval_after = |base: &Position, uci: &str| {
            let mut p = *base;
            let mv = p.parse_uci_move(uci).unwrap();
            p.make_move(mv);
            RainbowEval::evaluate_prism(&p, 3, true)
        };

        let p0 =
            Position::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
                .unwrap();
        let bc4 = -eval_after(&p0, "f1c4").score_stm;
        let nc3 = -eval_after(&p0, "b1c3").score_stm;
        let qe2 = -eval_after(&p0, "d1e2").score_stm;
        assert!(bc4 > nc3 && nc3 > qe2, "{bc4} > {nc3} > {qe2}");

        let p12 =
            Position::from_fen("rnb1kbnr/ppp1q1pp/5p2/3p4/3P4/3B1N2/PPP2PPP/RNBQ1K1R b kq - 3 6")
                .unwrap();
        assert!(-eval_after(&p12, "b8c6").score_stm > -eval_after(&p12, "b7b6").score_stm);

        let p23 =
            Position::from_fen("r1bqr1k1/ppp4p/2nbpppB/3n4/3P4/2P3P1/PP2QP1P/RN2KBNR w KQ - 3 12")
                .unwrap();
        assert!(-eval_after(&p23, "f1g2").score_stm > -eval_after(&p23, "e2b5").score_stm);

        let p_end = Position::from_fen("8/6pk/8/P7/8/8/6PP/6K1 w - - 0 1").unwrap();
        assert!(-eval_after(&p_end, "a5a6").score_stm > -eval_after(&p_end, "g2g3").score_stm);
        assert!(
            RainbowEval::evaluate_prism(&p_end, 3, false)
                .spectrum
                .promo_red
                > 15
        );
    }
}
