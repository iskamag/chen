use chen::{
    BackendKind, Evaluator, Position, RainbowEval, RainbowSearch, SearchBackend, SearchConfig,
    SearchLimits, rainbow::matroid_grassmann_solve,
};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

fn subset_dp_max_weight(targets: &[(u8, i32, u64)], d_len: usize) -> i32 {
    let mut dp = vec![-1i32; 1usize << d_len];
    dp[0] = 0;
    for &(_, w, mask) in targets {
        let mut next = dp.clone();
        for (used, &val) in dp.iter().enumerate() {
            if val < 0 {
                continue;
            }
            for d in 0..d_len {
                if ((mask >> d) & 1 != 0) && (used & (1 << d) == 0) {
                    let nm = used | (1 << d);
                    if val + w > next[nm] {
                        next[nm] = val + w;
                    }
                }
            }
        }
        dp = next;
    }
    dp.into_iter().max().unwrap_or(0)
}

#[test]
fn matroid_grassmann_matches_subset_dp_on_seeded_weighted_graphs() {
    let mut seed = 0x5157_2026_1207u64;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let weights_pool = [100, 320, 330, 500, 900];
    let def_ids = [0u8, 1, 2, 3, 4, 5, 6, 7];
    for _ in 0..256 {
        let t_len = (next_u64() % 7 + 2) as usize;
        let d_len = (next_u64() % 7 + 2) as usize;
        let d_mask_all = (1u64 << d_len) - 1;
        let mut targets = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let w = weights_pool[(next_u64() % 5) as usize];
            let edges = next_u64() & next_u64() & d_mask_all;
            targets.push((t as u8, w, edges));
        }
        let got = matroid_grassmann_solve(&targets, &def_ids[..d_len]);
        assert_eq!(got.defended_weight, subset_dp_max_weight(&targets, d_len));
    }
}

#[test]
fn rainbow_eval_and_all_backends_run_cleanly_via_api_and_uci() {
    let mut ev = RainbowEval;
    let start = Position::startpos();
    assert_eq!(
        ev.evaluate(&start),
        RainbowEval::evaluate_prism(&start, 3, true).score_stm
    );

    let fen = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 b kq - 0 5";
    for kind in [
        BackendKind::Rainbow,
        BackendKind::Hybrid,
        BackendKind::Serious,
    ] {
        let mut p = Position::from_fen(fen).unwrap();
        let mut engine = kind
            .create(
                None,
                SearchConfig {
                    pvs: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let res = engine
            .search(
                &mut p,
                SearchLimits {
                    depth: 3,
                    nodes: None,
                    time: None,
                },
                &[],
                &mut |_| {},
            )
            .unwrap();
        assert!(p.legal_moves().contains(&res.best_move.unwrap()));
    }

    let mut direct = RainbowSearch::new(SearchConfig {
        pvs: true,
        ..Default::default()
    });
    let mut p = Position::from_fen(fen).unwrap();
    let res = direct
        .search(
            &mut p,
            SearchLimits {
                depth: 3,
                ..Default::default()
            },
            &[],
            &mut |_| {},
        )
        .unwrap();
    assert!(p.legal_moves().contains(&res.best_move.unwrap()));

    // UCI default is Rainbow and emits spectral telemetry.
    let mut child = Command::new(env!("CARGO_BIN_EXE_chen"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    writeln!(stdin, "uci").unwrap();
    writeln!(stdin, "isready").unwrap();
    writeln!(
        stdin,
        "position fen R7/1N3p1k/2p1b1p1/4P2P/1P2Q3/5Pr1/5q2/7K w - - 0 37"
    )
    .unwrap();
    writeln!(stdin, "go depth 3").unwrap();
    stdin.flush().unwrap();

    let mut out = Vec::new();
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 {
        let trimmed = line.trim().to_string();
        let done = trimmed.starts_with("bestmove ");
        out.push(trimmed);
        line.clear();
        if done {
            break;
        }
    }
    writeln!(stdin, "quit").unwrap();
    stdin.flush().unwrap();
    assert!(child.wait().unwrap().success());
    assert!(out.iter().any(|l| l.contains("default rainbow")));
    assert!(out.iter().any(|l| l.starts_with("info string rainbow ")));
    assert!(out.iter().any(|l| l.contains("spectrum kingV ")));
    assert!(out.iter().any(|l| l.starts_with("bestmove ")));
}
