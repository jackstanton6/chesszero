# Glossary

Plain-language definitions of the terms used throughout ChessZero, in alphabetical order.

**AlphaZero**: DeepMind's 2017–2018 algorithm that learned chess, shogi and Go from self-play
alone, using a neural network to guide Monte Carlo Tree Search. ChessZero follows its recipe.

**Batch**: a group of positions evaluated by the network in one call. GPUs are fast only on
batches; that is why self-play runs hundreds of games at once.

**Bitboard**: a 64-bit integer with one bit per square, e.g. "all white knights". Fast to
combine with bit operations. Our training data stores 12 bitboards per position.

**Centipawn (cp)**: one hundredth of a pawn, the traditional unit of engine evaluation.
ChessZero predicts win/draw/loss instead and *converts* to centipawns for display:
`cp = ln((1+Q)/(1−Q)) / 0.00368208`, where `Q = W − L`.

**Checkpoint**: the saved state of a network after a generation: weights (`model.safetensors`),
architecture (`config.json`) and metadata (`meta.json`).

**Dirichlet noise**: random noise mixed into the search's starting move probabilities during
self-play, so it sometimes explores moves the network currently dislikes.

**Elo**: a rating scale where a 400-point gap means the stronger side is expected to score
about 91%. A 55% score ≈ +35 Elo. Elo is always *relative* to some pool and anchor.

**Encoding (board)**: how a position becomes numbers for the network: 22 planes of 8×8, seen
from the side to move's point of view.

**FEN / PGN / UCI**: FEN is a one-line text description of a position. PGN is the standard
text format for whole games. UCI is the text protocol engines speak, and also the move notation
`e2e4`, `e7e8q`.

**FPU (first-play urgency)**: the value the search assumes for a move it has not tried yet.
We use "parent's value minus 0.3" inside the tree, and "parent's value" (reduction 0) at the
root during self-play, so small searches spread their visits instead of piling them onto the
first move tried (see ARCHITECTURE §9).

**Gating**: a match between the newly trained network and the current best. The new one is
promoted only if it scores well enough (55%). The alternative is "always use the latest".

**Generation**: one turn of the loop: self-play games → training → a new candidate network.
Generation 0 is the random network.

**Gumbel AlphaZero**: a 2022 variant of the search that still improves the policy reliably
when only a few simulations are used. An optional experiment here.

**MCTS (Monte Carlo Tree Search)**: a search that builds a tree of moves gradually, running many
"simulations". Each walks down the tree, evaluates a new position, and updates the statistics
on the way back.

**Moves-left head**: an optional extra network output predicting how many plies the game will
last. It helps the engine prefer faster wins.

**Multi-PV**: showing several best lines ("principal variations") instead of only one.

**ONNX**: an open file format for neural networks. We export to ONNX so the Rust app can run
the network with ONNX Runtime, without Python.

**Perft**: "performance test": counting all legal move sequences to a given depth. The counts
for standard positions are known, so perft is *the* correctness test for move generators.

**Playout cap randomisation (PCR)**: from KataGo. Most moves get a cheap search; a random
quarter get a full search and become training data. More training value per GPU-hour.

**Ply**: one move by one side. A "move" in chess notation is two plies.

**Policy**: the network's probability distribution over moves: "how promising each move looks".
The search's visit counts form an improved policy that the network is trained to imitate.

**Proven win (mate in one)**: a move the search knows wins on the spot, because it delivers
checkmate. Every newly expanded position checks its moves for this; such a move is always
selected and always played, whatever its prior or visit count. A small step towards Leela's
"certainty propagation", which proves wins and losses deeper in the tree.

**PUCT**: the rule MCTS uses to decide which move to explore next. It balances the average
result so far (*exploitation*) against the network's prior and how rarely the move has been
tried (*exploration*):
`score = Q + c · P · √N / (1 + n)`.

**Replay buffer / window**: the recent self-play positions the network trains on. Old data
falls out of the window because it was produced by weaker networks.

**Resignation (with false-positive check)**: ending a self-play game when the search is sure
it's lost, which saves time. In 10% of games resignation is disabled to measure how often it
would have been wrong.

**safetensors**: a simple, safe file format for network weights. Unlike Python pickles,
loading it cannot run code. It is the Hugging Face standard.

**Self-play**: the network (with search) playing games against itself to produce training data.

**Simulation (playout)**: one walk down the MCTS tree plus one network evaluation and one
backup. "400 sims" means 400 of these per move.

**Tabula rasa / "pure zero"**: learning from nothing: random initial weights, no human games,
no engine evaluations, no opening books or endgame tables.

**Temperature**: controls randomness when choosing a move from visit counts. τ = 1 samples in
proportion to visits (diverse); τ → 0 always plays the most-visited move (strongest).

**Transformer**: a neural network built from attention layers. Here each of the 64 squares is
a token, and attention lets every square look at every other.

**Value**: the network's estimate of the game outcome from the current position.

**Virtual loss**: a temporary penalty applied to a node while its evaluation is pending, so
that parallel simulations in the same tree spread out instead of all choosing the same path.

**WDL (win/draw/loss)**: a value head with three outputs, the probabilities of win, draw and
loss for the side to move. It distinguishes "dead drawn" from "wildly unclear", which a single
number cannot.
