//! Sound zero-commutator CDCL mate & capture refutation clauses for sibling pruning/ordering.

use super::grassmann::{BETWEEN, LINE_THROUGH};
use crate::core::{
    Color, KING_ATTACKS, KNIGHT_ATTACKS, Move, PAWN_ATTACKS, Piece, Position, bishop_attacks,
    rook_attacks,
};

#[inline]
pub(super) fn is_ep_move(p: &Position, mv: Move) -> bool {
    p.piece_at(mv.from)
        .is_some_and(|(_, piece)| piece == Piece::Pawn)
        && (mv.from % 8 != mv.to % 8)
        && p.piece_at(mv.to).is_none()
}

#[inline]
fn is_castling_move(p: &Position, mv: Move) -> bool {
    p.piece_at(mv.from)
        .is_some_and(|(_, piece)| piece == Piece::King)
        && (mv.from as i8 - mv.to as i8).abs() == 2
}

#[inline]
fn same_on_mask(a: &Position, b: &Position, mut mask: u64) -> bool {
    while mask != 0 {
        let sq = mask.trailing_zeros() as u8;
        mask &= mask - 1;
        if a.piece_at(sq) != b.piece_at(sq) {
            return false;
        }
    }
    true
}

#[inline]
fn piece_can_reach(p: &Position, color: Color, piece: Piece, from: u8, to: u8) -> bool {
    let occ = p.occupied();
    let att = match piece {
        Piece::Pawn => PAWN_ATTACKS[color.index()][from as usize],
        Piece::Knight => KNIGHT_ATTACKS[from as usize],
        Piece::Bishop => bishop_attacks(from, occ),
        Piece::Rook => rook_attacks(from, occ),
        Piece::Queen => bishop_attacks(from, occ) | rook_attacks(from, occ),
        Piece::King => KING_ATTACKS[from as usize],
    };
    (att >> to) & 1 != 0
}

#[derive(Clone, Copy)]
pub(super) struct MateClause {
    pub(super) r: Move,
    static_mask: u64,
    threat_target_mask: u64,
    w0: Position,
    w1: Position,
    my_color: Color,
}

#[derive(Clone, Copy)]
pub(super) struct CaptureClause {
    pub(super) r: Move,
    mask: u64,
    to_sq: u8,
    w0: Position,
}

pub(super) fn build_mate_clause(
    parent: &Position,
    m0: Move,
    w0: &Position,
    r: Move,
) -> Option<MateClause> {
    if is_castling_move(parent, m0)
        || is_ep_move(parent, m0)
        || is_castling_move(w0, r)
        || is_ep_move(w0, r)
    {
        return None;
    }
    let my_color = parent.side_to_move();
    let enemy = my_color.opposite();
    let mut w1 = *w0;
    w1.make_move(r);
    if !w1.is_in_check(my_color) || w1.has_legal_move() {
        return None;
    }

    let my_king = w1.king_square(my_color);
    let e_king = w0.king_square(enemy);
    let mut static_mask = (1u64 << r.from)
        | (1u64 << r.to)
        | BETWEEN[r.from as usize][r.to as usize]
        | (1u64 << e_king)
        | LINE_THROUGH[e_king as usize][r.from as usize]
        | (1u64 << my_king);

    let checkers = w1.attackers_to(my_king, enemy);
    let mut chk_tmp = checkers;
    while chk_tmp != 0 {
        let csq = chk_tmp.trailing_zeros() as u8;
        chk_tmp &= chk_tmp - 1;
        static_mask |= (1u64 << csq) | BETWEEN[csq as usize][my_king as usize];
    }

    let mut king_adj = KING_ATTACKS[my_king as usize];
    while king_adj != 0 {
        let sq = king_adj.trailing_zeros() as u8;
        king_adj &= king_adj - 1;
        static_mask |= 1u64 << sq;
        if let Some((col, _)) = w1.piece_at(sq)
            && col == my_color
        {
            continue;
        }
        let mut att = w1.attackers_to(sq, enemy);
        if att != 0 {
            let a = att.trailing_zeros() as u8;
            static_mask |= (1u64 << a) | BETWEEN[a as usize][sq as usize];
            let k_line = LINE_THROUGH[my_king as usize][sq as usize];
            while att != 0 {
                let x = att.trailing_zeros() as u8;
                att &= att - 1;
                if (k_line >> x) & 1 != 0 {
                    static_mask |= (1u64 << x) | BETWEEN[x as usize][sq as usize];
                    break;
                }
            }
        }
    }

    let threat_target_mask = if checkers.count_ones() == 1 {
        let csq = checkers.trailing_zeros() as u8;
        (1u64 << csq) | BETWEEN[csq as usize][my_king as usize]
    } else {
        0
    };

    Some(MateClause {
        r,
        static_mask,
        threat_target_mask,
        w0: *w0,
        w1,
        my_color,
    })
}

pub(super) fn mate_clause_matches(
    parent: &Position,
    cl: &MateClause,
    mk: Move,
    wk: &Position,
) -> bool {
    if is_castling_move(parent, mk)
        || is_ep_move(parent, mk)
        || ((1u64 << mk.to) & cl.static_mask) != 0
        || !same_on_mask(wk, &cl.w0, cl.static_mask)
    {
        return false;
    }
    if cl.threat_target_mask != 0 {
        let mut w1k = *wk;
        w1k.make_move(cl.r);
        let Some((col, moved_piece)) = w1k.piece_at(mk.to) else {
            return false;
        };
        if col != cl.my_color {
            return false;
        }
        let mut t = cl.threat_target_mask;
        while t != 0 {
            let tsq = t.trailing_zeros() as u8;
            t &= t - 1;
            if piece_can_reach(&w1k, cl.my_color, moved_piece, mk.to, tsq) {
                return false;
            }
            if moved_piece == Piece::Pawn && cl.w1.piece_at(tsq).is_none() {
                let df = (mk.to % 8) as i8 - (tsq % 8) as i8;
                let dr = (tsq / 8) as i8 - (mk.to / 8) as i8;
                if df == 0 {
                    if cl.my_color == Color::White
                        && (dr == 1
                            || (mk.to / 8 == 1 && dr == 2 && w1k.piece_at(mk.to + 8).is_none()))
                    {
                        return false;
                    }
                    if cl.my_color == Color::Black
                        && (dr == -1
                            || (mk.to / 8 == 6 && dr == -2 && w1k.piece_at(mk.to - 8).is_none()))
                    {
                        return false;
                    }
                }
            }
        }
        let mut occ_my = w1k.occupancy(cl.my_color) & !(1u64 << w1k.king_square(cl.my_color));
        while occ_my != 0 {
            let sq = occ_my.trailing_zeros() as u8;
            occ_my &= occ_my - 1;
            if sq == mk.to {
                continue;
            }
            let Some((_, piece)) = w1k.piece_at(sq) else {
                continue;
            };
            if matches!(piece, Piece::Bishop | Piece::Rook | Piece::Queen)
                && (LINE_THROUGH[sq as usize][mk.from as usize] & cl.threat_target_mask) != 0
            {
                let mut t2 = cl.threat_target_mask;
                while t2 != 0 {
                    let tsq = t2.trailing_zeros() as u8;
                    t2 &= t2 - 1;
                    if piece_can_reach(&w1k, cl.my_color, piece, sq, tsq) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

pub(super) fn build_capture_clause(
    parent: &Position,
    m0: Move,
    w0: &Position,
    r: Move,
) -> Option<CaptureClause> {
    if is_castling_move(parent, m0)
        || is_ep_move(parent, m0)
        || is_castling_move(w0, r)
        || is_ep_move(w0, r)
    {
        return None;
    }
    w0.piece_at(r.to)?;
    let enemy = w0.side_to_move();
    let e_king = w0.king_square(enemy);
    let mut mask = (1u64 << r.from)
        | (1u64 << r.to)
        | BETWEEN[r.from as usize][r.to as usize]
        | (1u64 << e_king)
        | LINE_THROUGH[e_king as usize][r.from as usize];
    for c in [Color::White, Color::Black] {
        let mut atts = w0.attackers_to(r.to, c);
        while atts != 0 {
            let a = atts.trailing_zeros() as u8;
            atts &= atts - 1;
            mask |= (1u64 << a) | BETWEEN[a as usize][r.to as usize];
        }
    }
    Some(CaptureClause {
        r,
        mask,
        to_sq: r.to,
        w0: *w0,
    })
}

pub(super) fn capture_clause_matches(
    parent: &Position,
    cl: &CaptureClause,
    mk: Move,
    wk: &Position,
) -> bool {
    if is_castling_move(parent, mk)
        || is_ep_move(parent, mk)
        || ((1u64 << mk.to) & cl.mask) != 0
        || !same_on_mask(wk, &cl.w0, cl.mask)
    {
        return false;
    }
    let Some((_, moved_piece)) = wk.piece_at(mk.to) else {
        return false;
    };
    !piece_can_reach(wk, parent.side_to_move(), moved_piece, mk.to, cl.to_sq)
}
