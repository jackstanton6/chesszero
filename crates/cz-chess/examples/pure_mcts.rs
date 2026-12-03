//! Pure MCTS (random-rollout evaluation) against a uniformly random mover: the Phase 1
//! sanity check that search + rules + game-end detection work together on real chess.
//!
//! ```text
//! cargo run --release -p cz-chess --example pure_mcts -- [games] [rollouts] [rollout_plies]
//! ```
//!
//! Defaults: 100 games, 1000 rollouts per move, rollouts cut off (as draws) after 100
//! plies. MCTS plays white in even games and black in odd ones. Games run in parallel,
//! one per CPU thread. Each game is capped at 600 plies (scored as a draw).
//!
//! Why this is a *weak* player even though it beats random: a random playout from a
//! chess position almost always ends in a draw (by the cut-off, the fifty-move rule or
//! insufficient material), so most rollouts return the same value and the search
//! learns little. A value network replaces exactly this part in AlphaZero.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cozy_chess::Color;
use cz_chess::{Outcome, Position};
use cz_mcts::{RolloutEvaluator, Search, SearchConfig};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const MAX_GAME_PLIES: usize = 600;

#[derive(Debug)]
struct GameResult {
    /// 1.0 win, 0.5 draw, 0.0 loss, from MCTS's point of view.
    score: f32,
    plies: usize,
    outcome: Option<Outcome>,
}

fn play_game(game_no: usize, rollouts: u32, rollout_plies: usize) -> GameResult {
    let mcts_colour = if game_no % 2 == 0 {
        Color::White
    } else {
        Color::Black
    };
    let mut rng = StdRng::seed_from_u64(game_no as u64);
    let mut evaluator = RolloutEvaluator {
        rng: StdRng::seed_from_u64(1_000_000 + game_no as u64),
        max_plies: rollout_plies,
    };
    let mut pos = Position::startpos();
    while pos.outcome().is_none() && pos.ply() < MAX_GAME_PLIES {
        let mv = if pos.side_to_move() == mcts_colour {
            let mut search = Search::new(pos.clone(), SearchConfig::default());
            search.run(&mut evaluator, rollouts);
            search
                .root_visits()
                .into_iter()
                .max_by_key(|&(_, visits)| visits)
                .expect("game not over, so there are moves")
                .0
        } else {
            let moves = pos.legal_moves();
            moves[rng.random_range(0..moves.len())]
        };
        pos.play(mv).expect("legal");
    }
    let outcome = pos.outcome();
    let score = match outcome {
        Some(Outcome::Decisive { winner }) if winner == mcts_colour => 1.0,
        Some(Outcome::Decisive { .. }) => 0.0,
        _ => 0.5,
    };
    GameResult {
        score,
        plies: pos.ply(),
        outcome,
    }
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("arguments are numbers"))
        .collect();
    let games = args.first().copied().unwrap_or(100);
    let rollouts = args.get(1).copied().unwrap_or(1000) as u32;
    let rollout_plies = args.get(2).copied().unwrap_or(100);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!(
        "pure MCTS ({rollouts} rollouts/move, rollouts cut at {rollout_plies} plies) \
         vs random: {games} games on {threads} threads"
    );

    let start = Instant::now();
    let next = AtomicUsize::new(0);
    let mut results: Vec<(usize, GameResult)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let g = next.fetch_add(1, Ordering::Relaxed);
                        if g >= games {
                            break mine;
                        }
                        let r = play_game(g, rollouts, rollout_plies);
                        println!(
                            "game {g:3}: score {:.1} after {:3} plies ({:?})",
                            r.score, r.plies, r.outcome
                        );
                        mine.push((g, r));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("worker panicked"))
            .collect()
    });
    results.sort_by_key(|(g, _)| *g);

    let total: f32 = results.iter().map(|(_, r)| r.score).sum();
    let wins = results.iter().filter(|(_, r)| r.score == 1.0).count();
    let losses = results.iter().filter(|(_, r)| r.score == 0.0).count();
    let draws = results.len() - wins - losses;
    println!(
        "\nMCTS: +{wins} ={draws} -{losses}  score {:.1}%  ({:.0} s)",
        100.0 * total / games as f32,
        start.elapsed().as_secs_f32()
    );
}
