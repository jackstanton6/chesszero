//! Helpers shared by the unit tests of several modules.

/// The six standard perft positions (Chess Programming Wiki, "Perft Results").
pub const PERFT_FENS: [&str; 6] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
];

/// The colour-flipped mirror of a FEN: ranks reversed, piece colours swapped, side to
/// move swapped, castling rights and the en-passant square mirrored. The resulting
/// position is the same game with the colours exchanged.
pub fn mirror_fen(fen: &str) -> String {
    let fields: Vec<&str> = fen.split_whitespace().collect();
    let swap_case = |s: &str| -> String {
        s.chars()
            .map(|c| {
                if c.is_ascii_uppercase() {
                    c.to_ascii_lowercase()
                } else {
                    c.to_ascii_uppercase()
                }
            })
            .collect()
    };
    let board: Vec<String> = fields[0].split('/').rev().map(swap_case).collect();
    let side = if fields[1] == "w" { "b" } else { "w" };
    let castling = if fields[2] == "-" {
        "-".to_string()
    } else {
        // Keep the canonical KQkq order after swapping case.
        let swapped = swap_case(fields[2]);
        let mut chars: Vec<char> = swapped.chars().collect();
        chars.sort_by_key(|c| "KQkq".find(*c).unwrap_or(4));
        chars.into_iter().collect()
    };
    let ep = match fields[3] {
        "-" => "-".to_string(),
        sq => {
            let file = &sq[..1];
            let rank = if &sq[1..] == "3" { "6" } else { "3" };
            format!("{file}{rank}")
        }
    };
    format!(
        "{} {} {} {} {} {}",
        board.join("/"),
        side,
        castling,
        ep,
        fields[4],
        fields[5]
    )
}

#[test]
fn mirror_fen_is_an_involution() {
    for fen in PERFT_FENS {
        assert_eq!(mirror_fen(&mirror_fen(fen)), fen);
    }
}
