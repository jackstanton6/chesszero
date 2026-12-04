//! Many concurrent self-play games with batched evaluation.
//!
//! Life of one game slot:
//!
//! 1. **New game:** play `random_opening_min_plies..=random_opening_plies` uniformly
//!    random moves (opening diversity without a book), then start the first search.
//! 2. **Start a search:** toss the playout-cap coin. With probability `p_full` this move
//!    gets a *full* search (`sims_full` simulations, Dirichlet noise at the root, recorded
//!    as a training sample); otherwise a *fast* one (`sims_fast`, no noise, not recorded).
//! 3. **Simulate:** each `prepare_batch` takes one leaf from the tree; `apply_batch` expands
//!    it with the network's priors and backs its value up. A terminal leaf (mate, draw
//!    rule) is scored exactly inside `prepare_batch` and costs no network call.
//! 4. **Finish the move** when the budget is spent: record a sample (full searches only),
//!    check resignation, choose a move by temperature, play it.
//! 5. **Game over** (mate, draw rule, `max_plies`, resignation): fill in every sample's
//!    result from its own side-to-move view, emit a [`GameRecord`], start a new game in
//!    the same slot (or leave the slot idle once `max_games` games have started).
//!
//! The same manager plays **matches** between two networks: no noise, temperature 0,
//! `paired_openings`, a `max_games` cap. [`SelfPlayManager::batch_roots`] says, for each
//! position in the batch, which game it belongs to and who is to move at that game's
//! root, i.e. whose network must evaluate it.

use std::collections::HashMap;

use cozy_chess::{Color, Move};
use cz_chess::encode::flags;
use cz_chess::policy_map::{legal_move_priors_for, policy_index, softmax_in_place};
use cz_chess::{DrawReason, EncodedPosition, NUM_PLANES, Outcome, POLICY_SIZE, Position};
use cz_mcts::{Evaluation, LeafRequest, Search, SearchConfig, Wdl};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::{GameRecord, SelfPlayConfig, TrainingSample};

/// One game in progress. The game's current position is `search.root_position`.
struct GameSlot {
    game_index: u64,
    search: Search<Position>,
    /// Is the current move a full (recorded, noisy) search?
    full_search: bool,
    /// Simulations still to run for the current move.
    sims_left: u32,
    /// Root noise is added right after the root's first expansion (it needs children).
    noise_pending: bool,
    /// Leaves waiting for an evaluation in the current batch, with their encodings
    /// (one, or several when `target_batch` asks for more; kept apart by virtual loss).
    pending: Vec<(LeafRequest<Position>, EncodedPosition)>,
    /// Per-game random numbers (noise, move sampling), so games can run on any thread
    /// and still be reproducible from the manager's seed.
    rng: StdRng,
    moves_uci: Vec<String>,
    moves_san: Vec<String>,
    /// Samples so far. Until the game ends, `plies_left` holds the sample's ply number
    /// and `result` is 0.
    samples: Vec<TrainingSample>,
    random_opening_plies: u32,
    resign_disabled: bool,
    /// Consecutive own moves with root Q below the resign threshold, per colour.
    low_q_streak: [u8; 2],
    /// Simulations budgeted afresh (not reused) and searches started, this game.
    fresh_sims: u64,
    searches: u32,
    would_have_resigned: Option<char>,
}

/// Random openings, remembered for the second game of a pair when `paired_openings`.
#[derive(Default)]
struct Openings {
    by_pair: HashMap<u64, Vec<Move>>,
}

impl Openings {
    /// The opening for game `game_index`: a fresh random one, or the stored one for the
    /// second game of a pair. Never returns an opening that already ends the game.
    fn get(&mut self, cfg: &SelfPlayConfig, game_index: u64, rng: &mut StdRng) -> Vec<Move> {
        if cfg.paired_openings {
            if let Some(moves) = self.by_pair.remove(&(game_index / 2)) {
                return moves;
            }
        }
        let moves = loop {
            let mut pos = Position::startpos();
            let lo = cfg.random_opening_min_plies.min(cfg.random_opening_plies);
            let n = rng.random_range(lo..=cfg.random_opening_plies);
            let mut moves = Vec::new();
            for _ in 0..n {
                let legal = pos.legal_moves();
                let mv = legal[rng.random_range(0..legal.len())];
                moves.push(mv);
                pos.play(mv).expect("legal move");
                if pos.outcome().is_some() {
                    break;
                }
            }
            if pos.outcome().is_none() {
                break moves;
            }
        };
        if cfg.paired_openings {
            self.by_pair.insert(game_index / 2, moves.clone());
        }
        moves
    }
}

impl GameSlot {
    fn new_game(
        cfg: &SelfPlayConfig,
        search_cfg: &SearchConfig,
        game_index: u64,
        opening: &[Move],
        rng: &mut StdRng,
    ) -> Self {
        let mut pos = Position::startpos();
        let (mut uci, mut san) = (Vec::new(), Vec::new());
        for &mv in opening {
            uci.push(pos.to_uci(mv));
            san.push(pos.to_san(mv));
            pos.play(mv).expect("opening moves are legal");
        }
        let mut slot = Self {
            game_index,
            search: Search::new(pos, search_cfg.clone()),
            full_search: false,
            sims_left: 0,
            noise_pending: false,
            pending: Vec::new(),
            rng: StdRng::seed_from_u64(rng.random()),
            moves_uci: uci,
            moves_san: san,
            samples: Vec::new(),
            random_opening_plies: opening.len() as u32,
            resign_disabled: rng.random::<f32>() < cfg.resign_disabled_fraction,
            low_q_streak: [0; 2],
            would_have_resigned: None,
            fresh_sims: 0,
            searches: 0,
        };
        slot.start_search(cfg);
        slot
    }

    /// Toss the playout-cap coin for the move about to be searched.
    ///
    /// With tree reuse the root may already carry visits: the budget counts them, so
    /// only the difference is searched (a fast search after a full one often needs
    /// none). Full searches always run at least half their budget fresh, so the root
    /// noise added now still shapes a real share of the visits that become the target.
    fn start_search(&mut self, cfg: &SelfPlayConfig) {
        self.full_search = self.rng.random::<f32>() < cfg.p_full;
        let reused = self.search.tree.root().visits;
        self.sims_left = if self.full_search {
            cfg.sims_full.saturating_sub(reused).max(cfg.sims_full / 2)
        } else {
            cfg.sims_fast.saturating_sub(reused)
        };
        self.noise_pending = self.full_search;
        if self.noise_pending && self.search.tree.root().expanded {
            self.search.add_root_noise(&mut self.rng);
            self.noise_pending = false;
        }
        self.fresh_sims += u64::from(self.sims_left);
        self.searches += 1;
    }

    /// Run simulations until up to `leaves` of them need the network (stored in
    /// `pending`, encoded), or the game ends: then return `(outcome, resigned)`.
    /// Finishes moves along the way. Never gathers more leaves than simulations remain,
    /// so `sims_left == 0` implies `pending` is empty.
    fn advance_to_leaf(
        &mut self,
        cfg: &SelfPlayConfig,
        scfg: &SearchConfig,
        leaves: usize,
    ) -> Option<(Outcome, bool)> {
        loop {
            if self.sims_left == 0 {
                if let Some(end) = self.finish_move(cfg, scfg) {
                    return Some(end);
                }
                continue;
            }
            while self.pending.len() < leaves && (self.pending.len() as u32) < self.sims_left {
                match self.search.select_leaf() {
                    Some(leaf) => {
                        // Collision: an unexpanded leaf already in this batch. Evaluating
                        // it twice would double-count one evaluation; stop gathering.
                        if self.pending.iter().any(|(l, _)| l.node == leaf.node) {
                            self.search.cancel(&leaf);
                            break;
                        }
                        let enc = EncodedPosition::from_position(&leaf.position);
                        self.pending.push((leaf, enc));
                    }
                    // Terminal leaf: already backed up with its exact result.
                    None => self.sims_left -= 1,
                }
            }
            if !self.pending.is_empty() {
                return None;
            }
            // Every simulation was terminal and the budget is spent: finish the move.
        }
    }

    /// The current move's budget is spent: record a sample, maybe resign, choose and play
    /// a move. Returns `(outcome, resigned)` if that ended the game.
    fn finish_move(
        &mut self,
        cfg: &SelfPlayConfig,
        scfg: &SearchConfig,
    ) -> Option<(Outcome, bool)> {
        let pos = self.search.root_position.clone();
        let us = pos.side_to_move();

        // Root statistics are stored from the view of the player who moved *into* the
        // root (the opponent); flip them to the side to move.
        let root = self.search.tree.root();
        let v = root.visits.max(1) as f32;
        let root_wdl = [
            root.wdl_sum[2] / v,
            root.wdl_sum[1] / v,
            root.wdl_sum[0] / v,
        ];

        if cfg.resign_enabled {
            let streak = &mut self.low_q_streak[us as usize];
            *streak = if root_wdl[0] - root_wdl[2] < cfg.resign_threshold {
                streak.saturating_add(1)
            } else {
                0
            };
            if *streak >= 2 {
                if !self.resign_disabled {
                    return Some((Outcome::Decisive { winner: !us }, true));
                }
                self.would_have_resigned
                    .get_or_insert(if us == Color::White { 'w' } else { 'b' });
            }
        }

        if self.full_search {
            let policy = self.search.root_policy_target();
            self.samples.push(TrainingSample {
                position: EncodedPosition::from_position(&pos),
                policy: policy
                    .iter()
                    .map(|&(mv, p)| (policy_index(&pos, mv) as u16, p))
                    .collect(),
                result: 0,
                root_wdl,
                plies_left: self.moves_uci.len() as u16, // ply number for now
            });
        }

        let ply = self.moves_uci.len() as u32;
        let temperature = if ply < cfg.temperature_plies && cfg.temperature_plies > 0 {
            let frac = ply as f32 / cfg.temperature_plies as f32;
            (cfg.temperature + frac * (cfg.temperature_end - cfg.temperature)).max(0.0)
        } else {
            0.0
        };
        let q_cutoff = if ply >= 6 {
            cfg.temperature_q_cutoff
        } else {
            0.0
        };
        let mv = self
            .search
            .choose_move_with_q_cutoff(temperature, q_cutoff, &mut self.rng);
        self.moves_uci.push(pos.to_uci(mv));
        self.moves_san.push(pos.to_san(mv));
        let mut next = pos;
        next.play(mv).expect("search only plays legal moves");
        let outcome = next.outcome().or_else(|| {
            (self.moves_uci.len() as u32 >= cfg.max_plies)
                .then_some(Outcome::Draw(DrawReason::MaxPlies))
        });
        if outcome.is_none() {
            if cfg.tree_reuse {
                self.search.advance(mv);
            } else {
                self.search = Search::new(next, scfg.clone());
            }
            self.start_search(cfg);
        }
        outcome.map(|o| (o, false))
    }

    /// Turn the finished game into a record: every sample's result from its own
    /// side-to-move view, and plies until the end.
    fn into_record(self, outcome: Outcome, resigned: bool) -> GameRecord {
        let total_plies = self.moves_uci.len();
        let mut samples = self.samples;
        for s in &mut samples {
            let mover = if s.position.flags & flags::BLACK_TO_MOVE != 0 {
                Color::Black
            } else {
                Color::White
            };
            s.result = match outcome {
                Outcome::Decisive { winner } if winner == mover => 1,
                Outcome::Decisive { .. } => -1,
                Outcome::Draw(_) => 0,
            };
            s.plies_left = (total_plies - s.plies_left as usize) as u16;
        }
        GameRecord {
            game_index: self.game_index,
            moves_uci: self.moves_uci,
            moves_san: self.moves_san,
            outcome,
            resigned,
            resign_disabled: self.resign_disabled,
            would_have_resigned: self.would_have_resigned,
            random_opening_plies: self.random_opening_plies,
            fresh_sims: self.fresh_sims,
            searches: self.searches,
            samples,
        }
    }
}

/// Owns `concurrent_games` games and drives them in lock-step batches.
pub struct SelfPlayManager {
    config: SelfPlayConfig,
    search_config: SearchConfig,
    /// `None` = idle (the `max_games` cap was reached).
    slots: Vec<Option<GameSlot>>,
    /// Slot index of each position in the current batch, in batch order.
    batch: Vec<usize>,
    finished: Vec<GameRecord>,
    games_started: u64,
    openings: Openings,
    rng: StdRng,
}

impl SelfPlayManager {
    /// Floats per position in `prepare_batch` output.
    pub const PLANES_PER_POSITION: usize = NUM_PLANES * 64;

    /// Panics if a simulation budget is below 2: one simulation only expands the root,
    /// which leaves no visit counts to choose a move or build a policy target from.
    pub fn new(config: SelfPlayConfig, search_config: SearchConfig, seed: u64) -> Self {
        assert!(
            config.sims_full >= 2 && config.sims_fast >= 2,
            "sims_full and sims_fast must be at least 2"
        );
        let mut m = Self {
            slots: Vec::new(),
            batch: Vec::new(),
            finished: Vec::new(),
            games_started: 0,
            openings: Openings::default(),
            rng: StdRng::seed_from_u64(seed),
            config,
            search_config,
        };
        m.slots = (0..m.config.concurrent_games)
            .map(|_| m.start_game())
            .collect();
        m
    }

    /// A new game, or `None` once `max_games` games have been started.
    fn start_game(&mut self) -> Option<GameSlot> {
        if self.config.max_games > 0 && self.games_started >= self.config.max_games {
            return None;
        }
        let index = self.games_started;
        self.games_started += 1;
        let opening = self.openings.get(&self.config, index, &mut self.rng);
        Some(GameSlot::new_game(
            &self.config,
            &self.search_config,
            index,
            &opening,
            &mut self.rng,
        ))
    }

    pub fn config(&self) -> &SelfPlayConfig {
        &self.config
    }

    /// Change resignation settings between generations (it switches on at a given
    /// generation and its threshold adapts). Applies from the next move of every game.
    ///
    /// Live games forget their low-value streaks: a streak counted under the old
    /// threshold (or the old network) must not combine with one move under the new
    /// settings into a resignation neither setting would have made.
    pub fn set_resign(&mut self, enabled: bool, threshold: f32) {
        self.config.resign_enabled = enabled;
        self.config.resign_threshold = threshold;
        for slot in self.slots.iter_mut().flatten() {
            slot.low_q_streak = [0; 2];
        }
    }

    /// Collect leaves from every active game (one each, or more with `target_batch`) and
    /// append their compact encodings to `out`
    /// (cleared first). Returns `n`; 0 means every game has finished (only possible with
    /// `max_games`).
    ///
    /// Moves whose budget is spent are finished first (which may end games and start new
    /// ones), so every active slot contributes at least one leaf. The per-game work runs
    /// on all cores (rayon); starting new games is sequential so game numbering and
    /// paired openings stay deterministic.
    pub fn prepare_batch(&mut self, out: &mut Vec<EncodedPosition>) -> usize {
        assert!(
            self.batch.is_empty(),
            "prepare_batch called twice without apply_batch"
        );
        let leaves = self.leaves_per_game();
        let (cfg, scfg) = (&self.config, &self.search_config);
        let ended: Vec<Option<(Outcome, bool)>> = self
            .slots
            .par_iter_mut()
            .map(|s| {
                s.as_mut()
                    .and_then(|slot| slot.advance_to_leaf(cfg, scfg, leaves))
            })
            .collect();

        for (i, end) in ended.into_iter().enumerate() {
            let Some((outcome, resigned)) = end else {
                continue;
            };
            let done = self.slots[i].take().expect("ended slot was active");
            self.finished.push(done.into_record(outcome, resigned));
            // Start a replacement (a brand-new game always yields a leaf at once, but
            // loop anyway rather than assume it).
            while let Some(mut slot) = self.start_game() {
                match slot.advance_to_leaf(&self.config, &self.search_config, leaves) {
                    None => {
                        self.slots[i] = Some(slot);
                        break;
                    }
                    Some((o, r)) => self.finished.push(slot.into_record(o, r)),
                }
            }
        }

        out.clear();
        for (i, slot) in self.slots.iter().enumerate() {
            for (_, enc) in slot.iter().flat_map(|s| &s.pending) {
                out.push(*enc);
                self.batch.push(i);
            }
        }
        self.batch.len()
    }

    /// Leaves each game contributes to the next batch: 1, or more when `target_batch`
    /// asks for bigger batches than the active games alone provide.
    fn leaves_per_game(&self) -> usize {
        let cap = self.search_config.max_leaves_per_tree.max(1) as usize;
        let active = self.active_games();
        if self.config.target_batch == 0 || active == 0 {
            return 1;
        }
        self.config.target_batch.div_ceil(active).clamp(1, cap)
    }

    /// [`SelfPlayManager::prepare_batch`] expanded to network input planes
    /// (`n * NUM_PLANES * 64` floats, plane-major per position). Tests and Rust-side
    /// backends use this; Python takes the compact form and expands it on the GPU.
    pub fn prepare_batch_planes(&mut self, planes: &mut Vec<f32>) -> usize {
        let mut enc = Vec::new();
        let n = self.prepare_batch(&mut enc);
        planes.clear();
        planes.resize(n * Self::PLANES_PER_POSITION, 0.0);
        for (e, out) in enc
            .iter()
            .zip(planes.chunks_exact_mut(Self::PLANES_PER_POSITION))
        {
            e.write_planes(out);
        }
        n
    }

    /// For each position of the current batch, in order: `(game_index, white_to_move)`
    /// at that game's *root*. In a match, the player to move at the root owns the whole
    /// search, so its network must evaluate every leaf of it (even leaves where the
    /// opponent is to move).
    pub fn batch_roots(&self) -> Vec<(u64, bool)> {
        self.batch
            .iter()
            .map(|&i| {
                let slot = self.slots[i].as_ref().expect("batched slot is active");
                (
                    slot.game_index,
                    slot.search.root_position.side_to_move() == Color::White,
                )
            })
            .collect()
    }

    /// Apply network outputs for the batch returned by the last `prepare_batch`, in the
    /// same order. `policy_logits` has `n * POLICY_SIZE` entries, `wdl_logits` `n * 3`.
    /// Runs on all cores.
    /// Positions in the current batch (what `apply_batch` expects results for).
    pub fn batch_len(&self) -> usize {
        self.batch.len()
    }

    pub fn apply_batch(&mut self, policy_logits: &[f32], wdl_logits: &[f32]) {
        let n = self.batch.len();
        assert_eq!(policy_logits.len(), n * POLICY_SIZE, "policy batch size");
        assert_eq!(wdl_logits.len(), n * 3, "wdl batch size");
        // A slot's leaves are contiguous in the batch: remember where each slot starts.
        let mut first_of_slot = vec![usize::MAX; self.slots.len()];
        for (k, &i) in self.batch.iter().enumerate().rev() {
            first_of_slot[i] = k;
        }
        let temp = self.config.policy_softmax_temp;
        self.slots
            .par_iter_mut()
            .zip(first_of_slot)
            .filter(|(_, first)| *first != usize::MAX)
            .for_each(|(slot, first)| {
                let slot = slot.as_mut().expect("batched slot is active");
                for (j, (leaf, _)) in std::mem::take(&mut slot.pending).into_iter().enumerate() {
                    let k = first + j;
                    let moves = leaf.position.legal_moves();
                    let priors = legal_move_priors_for(
                        &leaf.position,
                        &moves,
                        &policy_logits[k * POLICY_SIZE..(k + 1) * POLICY_SIZE],
                        temp,
                    );
                    let mut w = [
                        wdl_logits[k * 3],
                        wdl_logits[k * 3 + 1],
                        wdl_logits[k * 3 + 2],
                    ];
                    softmax_in_place(&mut w);
                    let eval = Evaluation {
                        priors,
                        wdl: Wdl {
                            win: w[0],
                            draw: w[1],
                            loss: w[2],
                        },
                    };
                    slot.search.apply_with_moves(&leaf, &moves, &eval);
                    slot.sims_left -= 1;
                    if slot.noise_pending && slot.search.tree.root().expanded {
                        slot.search.add_root_noise(&mut slot.rng);
                        slot.noise_pending = false;
                    }
                }
            });
        self.batch.clear();
    }

    /// Take all games finished since the last call.
    pub fn drain_finished(&mut self) -> Vec<GameRecord> {
        std::mem::take(&mut self.finished)
    }

    /// Number of game slots (constant).
    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    /// Slots with a game in progress.
    pub fn active_games(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manager_starts_with_configured_slots_and_no_finished_games() {
        let cfg = SelfPlayConfig {
            concurrent_games: 8,
            ..Default::default()
        };
        let mut m = SelfPlayManager::new(cfg, SearchConfig::default(), 42);
        assert_eq!(m.num_slots(), 8);
        assert!(m.drain_finished().is_empty());
    }

    #[test]
    fn phase4_set_resign_resets_live_streaks() {
        let mut m = SelfPlayManager::new(small_config(), SearchConfig::default(), 1);
        for slot in m.slots.iter_mut().flatten() {
            slot.low_q_streak = [1, 1];
        }
        m.set_resign(true, -0.95);
        assert!(m.slots.iter().flatten().all(|s| s.low_q_streak == [0, 0]));
    }

    fn small_config() -> SelfPlayConfig {
        SelfPlayConfig {
            concurrent_games: 4,
            sims_full: 16,
            sims_fast: 4,
            p_full: 0.5,
            max_plies: 60,
            ..Default::default()
        }
    }

    /// Drive `m` with a constant network output until `games` games have finished
    /// (or every game has, when the manager has a `max_games` cap).
    fn play(m: &mut SelfPlayManager, wdl: [f32; 3], games: usize) -> Vec<GameRecord> {
        let mut planes = Vec::new();
        let mut done = Vec::new();
        for _ in 0..100_000 {
            let n = m.prepare_batch_planes(&mut planes);
            assert!(n >= m.active_games(), "at least one leaf per active game");
            assert_eq!(planes.len(), n * SelfPlayManager::PLANES_PER_POSITION);
            let wdl: Vec<f32> = (0..n).flat_map(|_| wdl).collect();
            m.apply_batch(&vec![0.0; n * POLICY_SIZE], &wdl);
            done.extend(m.drain_finished());
            if done.len() >= games || n == 0 {
                return done;
            }
        }
        panic!("games did not finish");
    }

    #[test]
    fn phase2_games_are_legal_and_samples_are_consistent() {
        let mut m = SelfPlayManager::new(small_config(), SearchConfig::default(), 1);
        let games = play(&mut m, [0.0, 0.0, 0.0], 12);
        let mut total_samples = 0;
        for g in &games {
            assert_eq!(g.moves_uci.len(), g.moves_san.len());
            // Replay: every move legal, and the recorded outcome is the real one.
            let mut pos = Position::startpos();
            let mut encodings = Vec::new();
            for uci in &g.moves_uci {
                encodings.push(EncodedPosition::from_position(&pos));
                let mv = pos.parse_uci(uci).expect("legal move");
                pos.play(mv).unwrap();
            }
            match g.outcome {
                Outcome::Draw(DrawReason::MaxPlies) => assert_eq!(g.moves_uci.len(), 60),
                o => assert_eq!(pos.outcome(), Some(o)),
            }
            assert!(!g.resigned);
            for s in &g.samples {
                total_samples += 1;
                let ply = g.moves_uci.len() - s.plies_left as usize;
                assert_eq!(s.position, encodings[ply], "sample matches its position");
                let sum: f32 = s.policy.iter().map(|&(_, p)| p).sum();
                assert!((sum - 1.0).abs() < 1e-4);
                assert!(s.policy.iter().all(|&(i, _)| (i as usize) < POLICY_SIZE));
                assert!((s.root_wdl.iter().sum::<f32>() - 1.0).abs() < 1e-4);
                let mover_is_white = ply % 2 == 0;
                let expected = match g.outcome {
                    Outcome::Decisive { winner } => {
                        if (winner == Color::White) == mover_is_white {
                            1
                        } else {
                            -1
                        }
                    }
                    Outcome::Draw(_) => 0,
                };
                assert_eq!(s.result, expected);
            }
        }
        assert!(total_samples > 0, "p_full = 0.5 must record some samples");
    }

    #[test]
    fn phase2_same_seed_same_games() {
        let a = play(
            &mut SelfPlayManager::new(small_config(), SearchConfig::default(), 9),
            [0.2, 0.5, 0.3],
            3,
        );
        let b = play(
            &mut SelfPlayManager::new(small_config(), SearchConfig::default(), 9),
            [0.2, 0.5, 0.3],
            3,
        );
        assert_eq!(a, b);
    }

    fn resign_config(disabled_fraction: f32) -> SelfPlayConfig {
        SelfPlayConfig {
            concurrent_games: 2,
            sims_full: 8,
            sims_fast: 8,
            random_opening_plies: 0,
            max_plies: 20,
            resign_enabled: true,
            resign_threshold: -0.3,
            resign_disabled_fraction: disabled_fraction,
            ..Default::default()
        }
    }

    // A network that says "the side to move is winning" everywhere makes every move
    // look losing for the mover (each child is good for the *opponent*), so the side
    // that first sees two low root values in a row resigns. Which side that is depends
    // on the noise (a deeper visit can lift one root value over the threshold and reset
    // that side's streak), but it happens within the first few moves.
    const STM_WINS: [f32; 3] = [10.0, -10.0, -10.0];

    #[test]
    fn phase2_hopeless_side_resigns_after_two_low_moves() {
        let mut m = SelfPlayManager::new(resign_config(0.0), SearchConfig::default(), 3);
        for g in play(&mut m, STM_WINS, 4) {
            assert!(g.resigned);
            let plies = g.moves_uci.len();
            assert!((2..=8).contains(&plies), "resigned after {plies} plies");
            // The side to move after `plies` plies resigned; the other side wins.
            let resigner = if plies % 2 == 0 {
                Color::White
            } else {
                Color::Black
            };
            assert_eq!(g.outcome, Outcome::Decisive { winner: !resigner });
        }
    }

    #[test]
    fn phase2_resign_disabled_games_play_on_and_record_it() {
        let mut m = SelfPlayManager::new(resign_config(1.0), SearchConfig::default(), 3);
        for g in play(&mut m, STM_WINS, 2) {
            assert!(!g.resigned && g.resign_disabled);
            assert!(g.moves_uci.len() > 3, "the game went on");
            assert!(g.would_have_resigned.is_some());
        }
    }

    fn pcr_config(tree_reuse: bool) -> SelfPlayConfig {
        SelfPlayConfig {
            concurrent_games: 8,
            sims_full: 32,
            sims_fast: 8,
            p_full: 0.25,
            max_plies: 60,
            tree_reuse,
            ..Default::default()
        }
    }

    #[test]
    fn phase3_pcr_records_only_full_searches_at_rate_p_full() {
        // Without reuse every search spends exactly its budget, so the simulation count
        // pins down how many searches were full: those, and only those, are samples.
        let mut m = SelfPlayManager::new(pcr_config(false), SearchConfig::default(), 11);
        let games = play(&mut m, [0.0; 3], 40);
        let (mut full, mut searches) = (0u64, 0u64);
        for g in &games {
            let n_full = g.samples.len() as u64;
            let n_fast = u64::from(g.searches) - n_full;
            assert_eq!(
                g.fresh_sims,
                n_full * 32 + n_fast * 8,
                "samples == full searches"
            );
            full += n_full;
            searches += u64::from(g.searches);
        }
        let rate = full as f64 / searches as f64;
        assert!(
            (rate - 0.25).abs() < 0.04,
            "full-search rate {rate:.3}, searches {searches}"
        );
    }

    #[test]
    fn phase3_tree_reuse_saves_simulations_but_keeps_full_searches_fresh() {
        let fresh_per_search = |reuse: bool| {
            let mut m = SelfPlayManager::new(pcr_config(reuse), SearchConfig::default(), 11);
            let games = play(&mut m, [0.0; 3], 40);
            let sims: u64 = games.iter().map(|g| g.fresh_sims).sum();
            let searches: u64 = games.iter().map(|g| u64::from(g.searches)).sum();
            for g in &games {
                // Even with reuse, a full search runs >= half its budget fresh, and the
                // policy targets (root visits, reused ones included) still sum to 1.
                assert!(g.fresh_sims >= g.samples.len() as u64 * 16);
                for s in &g.samples {
                    let sum: f32 = s.policy.iter().map(|&(_, p)| p).sum();
                    assert!((sum - 1.0).abs() < 1e-4);
                }
            }
            sims as f64 / searches as f64
        };
        let (without, with) = (fresh_per_search(false), fresh_per_search(true));
        // Expected without reuse: 0.25 * 32 + 0.75 * 8 = 14 simulations per search.
        assert!((without - 14.0).abs() < 1.5, "{without}");
        assert!(
            with < 0.9 * without,
            "reuse should save >10%: {with} vs {without}"
        );
    }

    fn match_config() -> SelfPlayConfig {
        SelfPlayConfig {
            concurrent_games: 3,
            sims_full: 8,
            sims_fast: 8,
            p_full: 1.0,
            temperature_plies: 0,
            random_opening_min_plies: 6,
            random_opening_plies: 6,
            paired_openings: true,
            max_games: 6,
            max_plies: 30,
            ..Default::default()
        }
    }

    #[test]
    fn phase2_match_mode_pairs_openings_and_stops_at_max_games() {
        let mut m = SelfPlayManager::new(match_config(), SearchConfig::default(), 5);
        let mut games = play(&mut m, [0.0; 3], usize::MAX);
        assert_eq!(m.active_games(), 0);
        games.sort_by_key(|g| g.game_index);
        assert_eq!(
            games.iter().map(|g| g.game_index).collect::<Vec<_>>(),
            (0..6).collect::<Vec<_>>()
        );
        for pair in games.chunks(2) {
            assert_eq!(pair[0].moves_uci[..6], pair[1].moves_uci[..6]);
            assert_eq!(pair[0].random_opening_plies, 6);
        }
        assert_ne!(games[0].moves_uci[..6], games[2].moves_uci[..6]);
    }

    #[test]
    fn phase2_target_batch_takes_several_leaves_per_game_and_stays_correct() {
        let cfg = SelfPlayConfig {
            target_batch: 24,
            ..match_config()
        };
        let search = SearchConfig {
            max_leaves_per_tree: 8,
            ..Default::default()
        };
        let mut m = SelfPlayManager::new(cfg, search, 5);
        let mut planes = Vec::new();
        m.prepare_batch_planes(&mut planes);
        // First batch: each root is unexpanded, so a second pick collides at once.
        assert_eq!(m.batch_roots().len(), 3);
        m.apply_batch(&vec![0.0; 3 * POLICY_SIZE], &[0.0; 9]);
        let n = m.prepare_batch_planes(&mut planes);
        assert!(n > 3, "expanded roots yield several leaves each, got {n}");
        assert!(n <= 3 * 8);
        let roots = m.batch_roots();
        assert_eq!(roots.len(), n);
        m.apply_batch(&vec![0.0; n * POLICY_SIZE], &vec![0.0; n * 3]);
        // Play the match out: every game finishes, legally (the replay check lives in
        // phase2_games_are_legal_and_samples_are_consistent; here: counts and pairing).
        let games = play(&mut m, [0.0; 3], usize::MAX);
        assert_eq!(games.len(), 6);
        assert_eq!(m.active_games(), 0);
    }

    #[test]
    fn phase2_batch_roots_report_the_root_side_to_move() {
        let mut m = SelfPlayManager::new(match_config(), SearchConfig::default(), 5);
        let mut planes = Vec::new();
        m.prepare_batch_planes(&mut planes);
        let roots = m.batch_roots();
        assert_eq!(roots.len(), 3);
        // Six random plies: white to move at every root.
        assert!(roots.iter().all(|&(_, white)| white));
        assert_eq!(roots.iter().map(|r| r.0).collect::<Vec<_>>(), vec![0, 1, 2]);
    }
}
