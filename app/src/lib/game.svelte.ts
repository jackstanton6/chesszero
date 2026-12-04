// A game being played or studied: start position, moves, and which ply is shown.
// chess.js handles the UI's rules (legal targets, SAN, PGN); engine moves come from
// Rust and are replayed here, so the two rule engines are checked against each other.
import { Chess, type Move } from "chess.js";
import type { Wdl } from "./api";

export const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

export interface Ply {
  uci: string;
  san: string;
  /** Position after this move. */
  fen: string;
  /** Evaluation of the position after this move, White's view (filled in by analysis). */
  cp?: number;
  wdl?: Wdl;
}

export type MoveInput = string | { from: string; to: string; promotion?: string };

export class Game {
  startFen = $state(START_FEN);
  plies = $state<Ply[]>([]);
  /** Number of plies applied in the position shown (0 = start). */
  cursor = $state(0);
  headers = $state<Record<string, string>>({});
  /** Evaluation of the start position, White's view. */
  startCp = $state<number | undefined>(undefined);

  fen = $derived(this.cursor === 0 ? this.startFen : this.plies[this.cursor - 1].fen);
  movesUci = $derived(this.plies.slice(0, this.cursor).map((p) => p.uci));
  atEnd = $derived(this.cursor === this.plies.length);
  lastMove = $derived(
    this.cursor === 0
      ? null
      : {
          from: this.plies[this.cursor - 1].uci.slice(0, 2),
          to: this.plies[this.cursor - 1].uci.slice(2, 4),
        },
  );

  /** chess.js at the shown position, with the history (needed for repetition). */
  chess(): Chess {
    const c = new Chess(this.startFen);
    for (const p of this.plies.slice(0, this.cursor)) c.move(p.uci);
    return c;
  }

  turn(): "w" | "b" {
    return this.fen.split(" ")[1] === "b" ? "b" : "w";
  }

  legalFrom(square: string): Move[] {
    return this.chess().moves({ square: square as never, verbose: true });
  }

  /** Play a move (SAN, UCI or from/to) at the cursor. Moves after the cursor are
   * discarded unless this is the same move. Returns the SAN, or null if illegal. */
  play(input: MoveInput): string | null {
    const c = this.chess();
    let move: Move;
    try {
      move = c.move(typeof input === "string" ? uciOrSan(input) : input);
    } catch {
      return null;
    }
    const next = this.plies[this.cursor];
    if (next && next.uci === move.lan) {
      this.cursor += 1;
      return move.san;
    }
    this.plies = [
      ...this.plies.slice(0, this.cursor),
      { uci: move.lan, san: move.san, fen: c.fen() },
    ];
    this.cursor += 1;
    return move.san;
  }

  goto(n: number) {
    this.cursor = Math.max(0, Math.min(this.plies.length, n));
  }

  reset(fen = START_FEN) {
    new Chess(fen); // throws on an invalid FEN before anything changes
    this.startFen = fen;
    this.plies = [];
    this.cursor = 0;
    this.headers = {};
    this.startCp = undefined;
  }

  /** Take back moves after the cursor: the shown position becomes the game's end. */
  truncate() {
    this.plies = this.plies.slice(0, this.cursor);
  }

  loadPgn(pgn: string) {
    const c = new Chess();
    c.loadPgn(pgn);
    const headers = c.getHeaders();
    const history = c.history({ verbose: true });
    const start = history.length > 0 ? history[0].before : c.fen();
    const replay = new Chess(start);
    const plies: Ply[] = history.map((m) => {
      replay.move(m.lan);
      return { uci: m.lan, san: m.san, fen: replay.fen() };
    });
    this.startFen = start;
    this.plies = plies;
    this.cursor = plies.length;
    this.headers = headers;
    this.startCp = undefined;
  }

  pgn(): string {
    const c = new Chess(this.startFen);
    for (const [k, v] of Object.entries(this.headers)) c.setHeader(k, v);
    if (this.startFen !== START_FEN) {
      c.setHeader("SetUp", "1");
      c.setHeader("FEN", this.startFen);
    }
    for (const p of this.plies) c.move(p.uci);
    const result = outcome(c)?.result;
    if (result) c.setHeader("Result", result);
    return c.pgn();
  }

  /** The game result at the shown position, if it is over. */
  outcome(): { result: string; reason: string } | null {
    return outcome(this.chess());
  }
}

function uciOrSan(text: string): MoveInput {
  const t = text.trim();
  const m = /^([a-h][1-8])([a-h][1-8])([qrbn])?$/i.exec(t);
  return m
    ? { from: m[1].toLowerCase(), to: m[2].toLowerCase(), promotion: m[3]?.toLowerCase() }
    : t;
}

export function outcome(c: Chess): { result: string; reason: string } | null {
  if (c.isCheckmate()) return { result: c.turn() === "w" ? "0-1" : "1-0", reason: "checkmate" };
  if (c.isStalemate()) return { result: "1/2-1/2", reason: "stalemate" };
  if (c.isInsufficientMaterial()) return { result: "1/2-1/2", reason: "insufficient material" };
  if (c.isThreefoldRepetition()) return { result: "1/2-1/2", reason: "threefold repetition" };
  if (c.isDrawByFiftyMoves()) return { result: "1/2-1/2", reason: "fifty-move rule" };
  return null;
}

/** UCI moves from `fen` as SAN (for showing principal variations). Stops at the first
 * move chess.js rejects (which would mean the two rule engines disagree). */
export function uciLineToSan(fen: string, moves: string[], max = 12): string[] {
  const c = new Chess(fen);
  const out: string[] = [];
  for (const uci of moves.slice(0, max)) {
    try {
      out.push(c.move(uciOrSan(uci)).san);
    } catch {
      break;
    }
  }
  return out;
}

/** "1. e4 e5 2. Nf3" numbering for a SAN list starting at `fen`. */
export function numbered(fen: string, sans: string[]): string {
  const parts = fen.split(" ");
  let black = parts[1] === "b";
  let n = Number(parts[5] ?? 1);
  const out: string[] = [];
  sans.forEach((san, i) => {
    if (!black) out.push(`${n}.`);
    else if (i === 0) out.push(`${n}…`);
    out.push(san);
    if (black) n += 1;
    black = !black;
  });
  return out.join(" ");
}
