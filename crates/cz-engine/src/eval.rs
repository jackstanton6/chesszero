//! Turning the network's win/draw/loss estimate into a familiar "+1.23" number.
//!
//! ChessZero has no centipawn evaluation of its own: it predicts W/D/L probabilities.
//! Humans are used to centipawns, so we convert using the **Lichess logistic model**,
//! which maps centipawns to "winning chances" (https://lichess.org/page/accuracy):
//!
//! ```text
//! E   = expected score = W + D/2           (0..1)
//! Q   = 2E - 1 = W - L                     (-1..1)
//! cp  = ln((1 + Q) / (1 - Q)) / 0.00368208 ~= 271.6 * ln(E / (1 - E))
//! ```
//!
//! So +100 cp ~= 59% expected score and +300 cp ~= 75%. These are *display* conventions,
//! not a claim that ChessZero's +1.00 equals Stockfish's +1.00. Python has the same
//! formula in `chesszero.eval.wdl` and both are tested against the same vectors.

/// Lichess logistic constant.
const K: f64 = 0.003_682_08;
/// Clamp |cp| for display (a "won" position shows +20.00, not infinity).
pub const MAX_CP: i32 = 2_000;

/// Expected-score difference `Q = W - L` (in -1..1) to centipawns.
pub fn q_to_centipawns(q: f32) -> i32 {
    let q = (q as f64).clamp(-0.999_999, 0.999_999);
    let cp = ((1.0 + q) / (1.0 - q)).ln() / K;
    (cp.round() as i32).clamp(-MAX_CP, MAX_CP)
}

/// Inverse of [`q_to_centipawns`] (used by tests and the eval-bar height).
pub fn centipawns_to_q(cp: i32) -> f32 {
    (2.0 / (1.0 + (-K * cp as f64).exp()) - 1.0) as f32
}

/// "+1.23" / "-0.40" / "0.00", from White's point of view.
pub fn format_eval(cp_white: i32) -> String {
    if cp_white == 0 {
        return "0.00".to_string();
    }
    format!("{:+.2}", cp_white as f64 / 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shared test vectors; keep in sync with python/tests/test_wdl.py.
    const VECTORS: &[(f32, i32)] = &[(0.0, 0), (0.2, 110), (0.5, 298), (-0.5, -298)];

    #[test]
    fn known_values() {
        for &(q, cp) in VECTORS {
            assert_eq!(q_to_centipawns(q), cp, "q = {q}");
        }
    }

    #[test]
    fn round_trip() {
        for cp in [-800, -150, 0, 35, 400] {
            assert!((q_to_centipawns(centipawns_to_q(cp)) - cp).abs() <= 1);
        }
    }

    #[test]
    fn clamped_and_formatted() {
        assert_eq!(q_to_centipawns(1.0), MAX_CP);
        assert_eq!(format_eval(123), "+1.23");
        assert_eq!(format_eval(-40), "-0.40");
        assert_eq!(format_eval(0), "0.00");
    }
}
