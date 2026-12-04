//! Arena-allocated search tree.
//!
//! Nodes live in one `Vec<Node>` and refer to each other by `u32` index. This avoids
//! `Rc<RefCell<...>>` and makes the tree cache-friendly and cheap to discard.
//!
//! Convention: a node's statistics (`visits`, `wdl_sum`) are from the point of view of
//! the player **who made the move leading to this node** (the parent's side to move).
//! That way the parent can compare children directly: higher Q = better for me.

/// Index of a node inside [`Tree::nodes`].
pub type NodeId = u32;

/// Proven game-theoretic outcome of a node, from the perspective of the player who
/// moved *into* the node (matching [`Node::wdl_sum`]). Propagated upward by the MCTS
/// solver: a node is a proven loss if any child is a proven win, and a proven win if
/// every child is a proven loss.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Proven {
    #[default]
    Unknown,
    Win,
    Loss,
}

/// One edge+node of the tree (AlphaZero stores statistics on edges; with one node per
/// edge they are the same thing).
#[derive(Debug, Clone)]
pub struct Node<M> {
    /// Move that led here (`None` for the root).
    pub mv: Option<M>,
    pub parent: Option<NodeId>,
    /// Prior probability from the network (after root noise, if any).
    pub prior: f32,
    /// Completed visits.
    pub visits: u32,
    /// Pending (virtual-loss) visits; see `SearchConfig::virtual_loss`.
    pub in_flight: u32,
    /// Sum of backed-up [win, draw, loss], from the perspective described in the module docs.
    pub wdl_sum: [f32; 3],
    /// Children occupy `first_child .. first_child + num_children` (contiguous).
    pub first_child: NodeId,
    pub num_children: u16,
    /// `true` once the network has evaluated this node and its children exist.
    pub expanded: bool,
    /// Set if the position is terminal (no network call needed).
    pub terminal: bool,
    /// The move into this node wins on the spot (e.g. checkmate): a proven win for the
    /// parent's side to move. Set when the parent is expanded.
    pub wins_now: bool,
    /// Certainty-propagated outcome (mate-in-N solver), from the mover-into-node view.
    pub proven: Proven,
}

impl<M> Node<M> {
    pub fn new(mv: Option<M>, parent: Option<NodeId>, prior: f32) -> Self {
        Self {
            mv,
            parent,
            prior,
            visits: 0,
            in_flight: 0,
            wdl_sum: [0.0; 3],
            first_child: 0,
            num_children: 0,
            expanded: false,
            terminal: false,
            wins_now: false,
            proven: Proven::Unknown,
        }
    }

    /// Mean expected score `W - L` in [-1, 1]; `None` if unvisited.
    pub fn q(&self) -> Option<f32> {
        (self.visits > 0).then(|| (self.wdl_sum[0] - self.wdl_sum[2]) / self.visits as f32)
    }
}

/// The whole tree. `nodes[0]` is the root.
#[derive(Debug, Clone)]
pub struct Tree<M> {
    pub nodes: Vec<Node<M>>,
}

impl<M> Tree<M> {
    pub fn new() -> Self {
        Self {
            nodes: vec![Node::new(None, None, 1.0)],
        }
    }

    pub fn root(&self) -> &Node<M> {
        &self.nodes[0]
    }

    /// Child ids of `id`.
    pub fn children(&self, id: NodeId) -> std::ops::Range<NodeId> {
        let n = &self.nodes[id as usize];
        n.first_child..n.first_child + n.num_children as NodeId
    }
}

impl<M> Default for Tree<M> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_tree_has_one_unvisited_root() {
        let t: Tree<u8> = Tree::new();
        assert_eq!(t.nodes.len(), 1);
        assert_eq!(t.root().q(), None);
        assert_eq!(t.children(0).len(), 0);
    }
}
