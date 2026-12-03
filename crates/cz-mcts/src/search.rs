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
    fn select_child(&self, parent: NodeId) -> NodeId {
        let p = &self.tree.nodes[parent as usize];
        let parent_n = p.visits + p.in_flight;
        let explore = self.config.cpuct(parent_n) * (parent_n.max(1) as f32).sqrt();
        // Parent stats are from the view of the player who moved *into* the parent,
        // i.e. the opponent of the player choosing now: flip the sign.
        let fpu = -p.q().unwrap_or(0.0) - self.config.fpu_reduction;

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
        let node = leaf.node;
        if !self.tree.nodes[node as usize].expanded {
            let moves = leaf.position.legal_moves();
            assert_eq!(
                moves.len(),
                eval.priors.len(),
                "evaluator must return one prior per legal move"
            );
            let first = self.tree.nodes.len() as NodeId;
            self.tree.nodes.extend(
                moves
                    .iter()
                    .zip(&eval.priors)
                    .map(|(&mv, &prior)| Node::new(Some(mv), Some(node), prior)),
            );
            let n = &mut self.tree.nodes[node as usize];
            n.first_child = first;
            n.num_children = u16::try_from(moves.len()).expect("at most 65535 legal moves");
            n.expanded = true;
        }
        self.backup(node, eval.wdl, true);
    }

    /// Mix Dirichlet noise into the root priors (self-play exploration).
    ///
    /// TODO(phase2): sample `Gamma(alpha, 1)` per child (`rand_distr::Gamma`) and
    /// normalise (that *is* a Dirichlet sample), then `P' = (1 - eps) * P + eps * noise`.
    pub fn add_root_noise(&mut self, rng: &mut impl rand::Rng) {
        todo!("phase2: Dirichlet noise")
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
    /// TODO(phase2)
    pub fn choose_move(&self, temperature: f32, rng: &mut impl rand::Rng) -> G::Move {
        todo!("phase2: temperature-based move choice")
    }

    /// Tree reuse: make the child reached by `mv` the new root and keep its subtree.
    ///
    /// TODO(phase3): copy the subtree into a fresh arena (simplest correct approach) and
    /// update `root_position`. Until implemented, callers may just build a new `Search`.
    pub fn advance(&mut self, mv: G::Move) {
        todo!("phase3: tree reuse")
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
