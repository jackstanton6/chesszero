//! One search tree for one game, with a batching-friendly API.
//!
//! A classic MCTS loop runs `select -> evaluate -> backup` one simulation at a time. To
//! keep a GPU busy we split it in two halves so that *many* searches (one per game) can
//! hand their leaves to one batched network call:
//!
//! ```text
//! loop {
//!     for each game: search.select_leaf()      -> LeafRequest (position to evaluate)
//!     evaluator.evaluate(all requested positions)   // ONE batched call
//!     for each game: search.apply(leaf, evaluation) // expand + backup
//! }
//! ```
//!
//! Spec of every step (PUCT formula, FPU, noise, temperature, reuse): docs/ARCHITECTURE.md.

use crate::config::SearchConfig;
use crate::evaluator::{Evaluation, Evaluator};
use crate::game::{Game, Wdl};
use crate::tree::{Node, NodeId, Tree};

/// A leaf that needs a network evaluation.
#[derive(Debug, Clone)]
pub struct LeafRequest<G: Game> {
    /// Leaf node id in the tree.
    pub node: NodeId,
    /// The game state at that node (what the evaluator sees).
    pub position: G,
}

/// Search state for one game.
pub struct Search<G: Game> {
    pub config: SearchConfig,
    /// Position at the root.
    pub root_position: G,
    pub tree: Tree<G::Move>,
}

impl<G: Game> Search<G> {
    pub fn new(root_position: G, config: SearchConfig) -> Self {
        Self {
            config,
            root_position,
            tree: Tree::new(),
        }
    }

    /// Walk from the root by PUCT to a leaf.
    ///
    /// * If the leaf is terminal, back up its exact result immediately and return `None`.
    /// * Otherwise add virtual loss along the path and return the leaf for evaluation.
    ///
    /// The leaf's position is rebuilt by replaying moves from `root_position`; the tree
    /// stores no positions, which keeps nodes small (chess boards are ~100 bytes).
    pub fn select_leaf(&mut self) -> Option<LeafRequest<G>> {
        let mut node: NodeId = 0;
        let mut position = self.root_position.clone();
        while self.tree.nodes[node as usize].expanded {
            node = self.select_child(node);
            let mv = self.tree.nodes[node as usize]
                .mv
                .expect("non-root node has a move");
            position.play(mv);
        }

        // An unexpanded node is either a terminal position (scored exactly) or a leaf
        // the network has not seen yet.
        let terminal = position.terminal();
        self.tree.nodes[node as usize].terminal = terminal.is_some();
        if let Some(wdl) = terminal {
            self.backup(node, wdl, false);
            return None;
        }

        let vl = self.config.virtual_loss;
        let mut id = Some(node);
        while let Some(i) = id {
            let n = &mut self.tree.nodes[i as usize];
            n.in_flight += vl;
            id = n.parent;
        }
        Some(LeafRequest { node, position })
    }

    /// The child of `parent` with the highest PUCT score (ties go to the earlier child).
    ///
    /// Statistics include virtual loss: each in-flight visit counts as a completed visit
    /// that was lost, which steers parallel selections in one tree apart.
    ///
    /// A child whose move wins on the spot (`wins_now`) is always selected: it is the
    /// best move by proof, so every simulation spent elsewhere is wasted. Backing up its
    /// exact win also makes the move *before* it look lost for the opponent, which is
    /// how "don't allow a mate in one" emerges one level up without a full solver.
    fn select_child(&self, parent: NodeId) -> NodeId {
        if let Some(win) = self.winning_child(parent) {
            return win;
        }
        let p = &self.tree.nodes[parent as usize];
        let parent_n = p.visits + p.in_flight;
        let explore = self.config.cpuct(parent_n) * (parent_n.max(1) as f32).sqrt();
        // Parent stats are from the view of the player who moved *into* the parent,
        // i.e. the opponent of the player choosing now: flip the sign.
        let reduction = if parent == 0 {
            self.config.root_fpu_reduction
        } else {
            self.config.fpu_reduction
        };
        let fpu = -p.q().unwrap_or(0.0) - reduction;

        let mut best = (f32::NEG_INFINITY, p.first_child);
        for child in self.tree.children(parent) {
            let c = &self.tree.nodes[child as usize];
            let n = c.visits + c.in_flight;
            let q = if n == 0 {
                fpu
            } else {
                (c.wdl_sum[0] - c.wdl_sum[2] - c.in_flight as f32) / n as f32
            };
            let score = q + explore * c.prior / (1 + n) as f32;
            if score > best.0 {
                best = (score, child);
            }
        }
        best.1
    }

    /// Add `wdl` (from the side-to-move's view at `leaf`) to every node from `leaf` up
    /// to the root, flipping perspective at each level. Optionally remove the virtual
    /// loss that `select_leaf` added on the way down.
    fn backup(&mut self, leaf: NodeId, wdl: Wdl, remove_virtual_loss: bool) {
        // The leaf's statistics belong to the player who moved into it: the opponent of
        // the leaf's side to move. So the first value stored is already flipped.
        let mut value = wdl.flip();
        let vl = if remove_virtual_loss {
            self.config.virtual_loss
        } else {
            0
        };
        let mut id = Some(leaf);
        while let Some(i) = id {
            let n = &mut self.tree.nodes[i as usize];
            n.visits += 1;
            n.wdl_sum[0] += value.win;
            n.wdl_sum[1] += value.draw;
            n.wdl_sum[2] += value.loss;
            n.in_flight = n.in_flight.saturating_sub(vl);
            value = value.flip();
            id = n.parent;
        }
    }

    /// Expand `leaf` with the evaluator's priors and back its value up to the root,
    /// removing the virtual loss added by `select_leaf`.
    ///
    /// If two in-flight requests reached the same leaf, the second one only backs up
    /// its value; the children already exist.
    pub fn apply(&mut self, leaf: &LeafRequest<G>, eval: &Evaluation) {
        let moves = if self.tree.nodes[leaf.node as usize].expanded {
            Vec::new()
        } else {
            leaf.position.legal_moves()
        };
        self.apply_with_moves(leaf, &moves, eval);
    }

    /// [`Search::apply`] with the leaf's legal moves already generated (callers that
    /// needed them for the priors anyway save a second move generation). `moves` must
    /// be `leaf.position.legal_moves()`; it is ignored if the leaf is already expanded.
    pub fn apply_with_moves(
        &mut self,
        leaf: &LeafRequest<G>,
        moves: &[G::Move],
        eval: &Evaluation,
    ) {
        let node = leaf.node;
        if !self.tree.nodes[node as usize].expanded {
            assert_eq!(
                moves.len(),
                eval.priors.len(),
                "evaluator must return one prior per legal move"
            );
            let first = self.tree.nodes.len() as NodeId;
            let position = &leaf.position;
            self.tree
                .nodes
                .extend(moves.iter().zip(&eval.priors).map(|(&mv, &prior)| {
                    let mut child = Node::new(Some(mv), Some(node), prior);
                    child.wins_now = position.is_winning_move(mv);
                    child
                }));
            let n = &mut self.tree.nodes[node as usize];
            n.first_child = first;
            n.num_children = u16::try_from(moves.len()).expect("at most 65535 legal moves");
            n.expanded = true;
        }
        self.backup(node, eval.wdl, true);
    }

    /// Undo `select_leaf` for a leaf that will not be evaluated (e.g. a collision: the
    /// same unexpanded leaf was selected twice for one batch). Removes its virtual loss.
    pub fn cancel(&mut self, leaf: &LeafRequest<G>) {
        let vl = self.config.virtual_loss;
        let mut id = Some(leaf.node);
        while let Some(i) = id {
            let n = &mut self.tree.nodes[i as usize];
            n.in_flight = n.in_flight.saturating_sub(vl);
            id = n.parent;
        }
    }

    /// Mix Dirichlet noise into the root priors (self-play exploration).
    ///
    /// A Dirichlet(alpha) sample is a vector of independent `Gamma(alpha, 1)` draws,
    /// normalised to sum to 1. With alpha = 0.3 (< 1) most of the mass lands on a few
    /// random moves, so each search is pushed to look hard at a different couple of
    /// moves the network currently dismisses.
    ///
    /// Call after the root is expanded (it needs children). Does nothing otherwise.
    pub fn add_root_noise(&mut self, rng: &mut impl rand::Rng) {
        use rand_distr::{Distribution, Gamma};
        let children = self.tree.children(0);
        if children.is_empty() {
            return;
        }
        let gamma = Gamma::new(self.config.dirichlet_alpha, 1.0).expect("dirichlet_alpha > 0");
        let noise: Vec<f32> = children.clone().map(|_| gamma.sample(rng)).collect();
        let sum: f32 = noise.iter().sum();
        if sum <= 0.0 || !sum.is_finite() {
            return; // every draw underflowed to 0: vanishingly rare, keep the priors
        }
        let eps = self.config.dirichlet_epsilon;
        for (child, eta) in children.zip(noise) {
            let p = &mut self.tree.nodes[child as usize].prior;
            *p = (1.0 - eps) * *p + eps * eta / sum;
        }
    }

    /// Convenience driver for tests and the app: run `n` simulations with an evaluator,
    /// one leaf at a time.
    pub fn run(&mut self, evaluator: &mut impl Evaluator<G>, n: u32) {
        for _ in 0..n {
            if let Some(leaf) = self.select_leaf() {
                let eval = evaluator
                    .evaluate(std::slice::from_ref(&leaf.position))
                    .pop()
                    .expect("evaluator returned no result");
                self.apply(&leaf, &eval);
            }
        }
    }

    /// `(move, visits)` for every root child: the improved policy used as training target.
    pub fn root_visits(&self) -> Vec<(G::Move, u32)> {
        self.tree
            .children(0)
            .map(|c| {
                let n = &self.tree.nodes[c as usize];
                (n.mv.expect("child has a move"), n.visits)
            })
            .collect()
    }

    /// Choose the move to play. `temperature == 0` -> most visits (ties: higher prior);
    /// otherwise sample with probability proportional to `visits^(1/temperature)`.
    ///
    /// A move that wins on the spot is always played, whatever the visits or temperature.
    ///
    /// Panics if the root has no children (search not run, or a terminal root).
    pub fn choose_move(&self, temperature: f32, rng: &mut impl rand::Rng) -> G::Move {
        if let Some(win) = self.winning_child(0) {
            return self.tree.nodes[win as usize].mv.expect("child has a move");
        }
        let children: Vec<&Node<G::Move>> = self
            .tree
            .children(0)
            .map(|c| &self.tree.nodes[c as usize])
            .collect();
        assert!(!children.is_empty(), "choose_move needs an expanded root");
        let best = || {
            children
                .iter()
                .max_by(|a, b| {
                    a.visits
                        .cmp(&b.visits)
                        .then(a.prior.total_cmp(&b.prior))
                        // max_by keeps the last of equals; reverse so the first wins
                        .then(std::cmp::Ordering::Greater)
                })
                .expect("non-empty")
                .mv
                .expect("child has a move")
        };
        if temperature <= 0.0 {
            return best();
        }
        // visits^(1/T), computed relative to the max in log space so it cannot overflow
        // even at small T.
        let max = children.iter().map(|c| c.visits).max().unwrap_or(0);
        if max == 0 {
            return best();
        }
        let inv_t = 1.0 / temperature as f64;
        let weights: Vec<f64> = children
            .iter()
            .map(|c| (c.visits as f64 / max as f64).powf(inv_t))
            .collect();
        let total: f64 = weights.iter().sum();
        let mut x = rng.random::<f64>() * total;
        for (c, w) in children.iter().zip(&weights) {
            if x < *w {
                return c.mv.expect("child has a move");
            }
            x -= w;
        }
        best() // floating-point leftovers
    }

    /// The first child of `parent` whose move wins on the spot, if any.
    fn winning_child(&self, parent: NodeId) -> Option<NodeId> {
        self.tree
            .children(parent)
            .find(|&c| self.tree.nodes[c as usize].wins_now)
    }

    /// Tree reuse: play `mv` at the root and make its child the new root, keeping the
    /// subtree (its visits are search work already paid for).
    ///
    /// The subtree is copied breadth-first into a fresh arena, which keeps every node's
    /// children contiguous and drops the rest of the old tree; simpler and safer than
    /// compacting in place. Statistics keep their perspective: a node's stats belong to
    /// the player who moved into it, and the new root was entered by the player who
    /// just played `mv`, exactly as the root convention requires. If `mv` was never
    /// expanded the new tree is a bare root. Call only with no leaves in flight.
    pub fn advance(&mut self, mv: G::Move) {
        self.root_position.play(mv);
        let old = std::mem::take(&mut self.tree);
        let child = old
            .children(0)
            .find(|&c| old.nodes[c as usize].mv == Some(mv));
        let Some(child) = child else {
            return; // self.tree is already a fresh one-node tree (Default)
        };
        let mut root = old.nodes[child as usize].clone();
        root.mv = None;
        root.parent = None;
        root.wins_now = false;
        debug_assert_eq!(root.in_flight, 0, "advance with leaves in flight");
        self.tree.nodes[0] = root;
        let mut queue = std::collections::VecDeque::from([(child, 0 as NodeId)]);
        while let Some((old_id, new_id)) = queue.pop_front() {
            let first = self.tree.nodes.len() as NodeId;
            for (j, old_child) in old.children(old_id).enumerate() {
                let mut node = old.nodes[old_child as usize].clone();
                node.parent = Some(new_id);
                self.tree.nodes.push(node);
                queue.push_back((old_child, first + j as NodeId));
            }
            self.tree.nodes[new_id as usize].first_child = first;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A game with three moves at the root and no end: enough to watch selection.
    #[derive(Clone, Debug)]
    struct Endless;

    impl Game for Endless {
        type Move = u8;
        fn legal_moves(&self) -> Vec<u8> {
            vec![0, 1, 2]
        }
        fn play(&mut self, _: u8) {}
        fn terminal(&self) -> Option<Wdl> {
            None
        }
    }

    fn uniform() -> Evaluation {
        Evaluation {
            priors: vec![1.0 / 3.0; 3],
            wdl: Wdl::DRAW,
        }
    }

    #[test]
    fn virtual_loss_spreads_in_flight_leaves() {
        let mut search = Search::new(Endless, SearchConfig::default());
        let root = search.select_leaf().unwrap();
        search.apply(&root, &uniform());

        // Three selections before any result comes back must pick three different
        // children, because each pending one looks like a loss.
        let leaves: Vec<_> = (0..3).map(|_| search.select_leaf().unwrap()).collect();
        let mut ids: Vec<_> = leaves.iter().map(|l| l.node).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 3);
        assert_eq!(search.tree.root().in_flight, 3);

        for leaf in &leaves {
            search.apply(leaf, &uniform());
        }
        assert!(search.tree.nodes.iter().all(|n| n.in_flight == 0));
        assert_eq!(search.tree.root().visits, 4);
    }

    fn expanded_root() -> Search<Endless> {
        let mut search = Search::new(Endless, SearchConfig::default());
        let root = search.select_leaf().unwrap();
        search.apply(&root, &uniform());
        search
    }

    fn rng() -> rand::rngs::StdRng {
        rand::SeedableRng::seed_from_u64(7)
    }

    #[test]
    fn phase2_root_noise_keeps_a_distribution_and_changes_it() {
        let mut search = expanded_root();
        search.add_root_noise(&mut rng());
        let priors: Vec<f32> = search
            .tree
            .children(0)
            .map(|c| search.tree.nodes[c as usize].prior)
            .collect();
        assert!((priors.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(
            priors.iter().all(|&p| p >= 0.75 / 3.0 - 1e-6),
            "eps = 0.25 caps the change"
        );
        assert!(priors.iter().any(|&p| (p - 1.0 / 3.0).abs() > 1e-3));
    }

    #[test]
    fn phase2_root_noise_before_expansion_is_a_no_op() {
        let mut search = Search::new(Endless, SearchConfig::default());
        search.add_root_noise(&mut rng());
        assert_eq!(search.tree.nodes.len(), 1);
    }

    /// Root with visit counts (10, 30, 0) for moves (0, 1, 2).
    fn visited_root() -> Search<Endless> {
        let mut search = expanded_root();
        for (child, visits) in search.tree.children(0).zip([10, 30, 0]) {
            search.tree.nodes[child as usize].visits = visits;
        }
        search
    }

    #[test]
    fn phase2_zero_temperature_plays_the_most_visited_move() {
        let search = visited_root();
        for _ in 0..10 {
            assert_eq!(search.choose_move(0.0, &mut rng()), 1);
        }
    }

    #[test]
    fn phase2_temperature_one_samples_proportionally_to_visits() {
        let search = visited_root();
        let mut r = rng();
        let mut counts = [0u32; 3];
        for _ in 0..4000 {
            counts[search.choose_move(1.0, &mut r) as usize] += 1;
        }
        assert_eq!(counts[2], 0, "unvisited moves are never sampled");
        let frac = counts[1] as f32 / 4000.0;
        assert!((frac - 0.75).abs() < 0.03, "{counts:?}");
    }

    #[test]
    fn phase2_ties_break_towards_the_higher_prior() {
        let mut search = expanded_root();
        let ids: Vec<_> = search.tree.children(0).collect();
        for &c in &ids {
            search.tree.nodes[c as usize].visits = 5;
        }
        search.tree.nodes[ids[2] as usize].prior = 0.9;
        assert_eq!(search.choose_move(0.0, &mut rng()), 2);
    }

    #[test]
    fn phase2_cancel_removes_virtual_loss() {
        let mut search = expanded_root();
        let a = search.select_leaf().unwrap();
        assert_eq!(search.tree.root().in_flight, 1);
        search.cancel(&a);
        assert!(search.tree.nodes.iter().all(|n| n.in_flight == 0));
        assert_eq!(search.tree.root().visits, 1, "no visit was added");
    }

    /// A game whose moves are recorded, so `advance` can be checked against a replay.
    #[derive(Clone, Debug)]
    struct Path(Vec<u8>);

    impl Game for Path {
        type Move = u8;
        fn legal_moves(&self) -> Vec<u8> {
            if self.0.len() < 6 {
                vec![0, 1, 2]
            } else {
                vec![]
            }
        }
        fn play(&mut self, mv: u8) {
            self.0.push(mv);
        }
        fn terminal(&self) -> Option<Wdl> {
            (self.0.len() >= 6).then_some(Wdl::DRAW)
        }
    }

    /// Visits of every node reachable from `id`, depth first, children in order.
    fn shape<G: Game>(s: &Search<G>, id: NodeId, out: &mut Vec<(u32, u16)>) {
        let n = &s.tree.nodes[id as usize];
        out.push((n.visits, n.num_children));
        for c in s.tree.children(id) {
            shape(s, c, out);
        }
    }

    #[test]
    fn phase3_advance_keeps_exactly_the_chosen_subtree() {
        let mut search = Search::new(Path(vec![]), SearchConfig::default());
        search.run(&mut crate::UniformEvaluator, 200);
        let child = search.tree.children(0).nth(1).unwrap();
        let mut expected = Vec::new();
        shape(&search, child, &mut expected);
        let child_wdl = search.tree.nodes[child as usize].wdl_sum;

        search.advance(1);
        assert_eq!(search.root_position.0, vec![1]);
        let mut got = Vec::new();
        shape(&search, 0, &mut got);
        assert_eq!(got, expected, "same subtree, same visits");
        assert_eq!(search.tree.nodes.len(), expected.len(), "nothing else kept");
        assert_eq!(search.tree.root().wdl_sum, child_wdl);
        assert!(search.tree.root().parent.is_none() && search.tree.root().mv.is_none());
        // Parent links are consistent, and the reused tree keeps searching correctly.
        for id in 1..search.tree.nodes.len() as NodeId {
            let p = search.tree.nodes[id as usize].parent.unwrap();
            assert!(search.tree.children(p).any(|c| c == id));
        }
        let before = search.tree.root().visits;
        search.run(&mut crate::UniformEvaluator, 50);
        assert_eq!(search.tree.root().visits, before + 50);
    }

    #[test]
    fn phase3_advance_to_an_unvisited_move_gives_a_fresh_root() {
        let mut search = Search::new(Path(vec![]), SearchConfig::default());
        search.advance(2);
        assert_eq!(search.tree.nodes.len(), 1);
        assert_eq!(search.tree.root().visits, 0);
        assert_eq!(search.root_position.0, vec![2]);
    }

    #[test]
    fn applying_the_same_leaf_twice_expands_once() {
        let mut search = Search::new(Endless, SearchConfig::default());
        let a = search.select_leaf().unwrap();
        let b = search.select_leaf().unwrap();
        assert_eq!(a.node, b.node, "nothing expanded yet, both reach the root");
        search.apply(&a, &uniform());
        search.apply(&b, &uniform());
        assert_eq!(search.tree.nodes.len(), 4);
        assert_eq!(search.tree.root().visits, 2);
    }
}
