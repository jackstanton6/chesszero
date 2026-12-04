// Typed wrappers for the Tauri commands and events (docs/ARCHITECTURE.md §5).
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

export type Wdl = [number, number, number];
export type SearchLimit = { nodes: number } | { time_ms: number } | "infinite";
export type DeviceChoice = "auto" | "gpu" | "cpu";
export type Slot = "a" | "b";

export interface PvLine {
  moves: string[];
  visits: number;
  wdl_white: Wdl;
  cp_white: number;
}

export interface AnalysisInfo {
  lines: PvLine[];
  nodes: number;
  nodes_per_sec: number;
  depth: number;
  seldepth: number;
  time_ms: number;
  raw_policy: [string, number][];
}

export interface CheckpointInfo {
  generation: number;
  dir: string;
  arch: string;
  elo: number | null;
  games_total: number | null;
  gating: { opponent: number; score: number; promoted: boolean } | null;
  has_fp16: boolean;
  error: string | null;
}

export interface LoadedEngine {
  generation: number;
  device: string;
  gpu: boolean;
  batch_size: number;
}

export interface Settings {
  models_dir: string;
  device: DeviceChoice;
}

export interface MatchRequest {
  gen_a: number;
  gen_b: number;
  limit: SearchLimit;
  games: number;
  delay_ms: number;
  opening_plies?: number;
}

export interface MatchSummary {
  games: number;
  a_wins: number;
  b_wins: number;
  draws: number;
  pgn: string;
  stopped: boolean;
}

export interface MatchMoveEvent {
  game: number;
  ply: number;
  uci: string;
  san: string;
  white: number;
  black: number;
  cp_white: number | null;
  wdl_white: Wdl | null;
  nodes: number;
  nodes_per_sec: number;
}

export interface MatchEndEvent {
  game: number;
  white: number;
  black: number;
  result: string;
  termination: string;
  pgn: string;
}

export interface ProgressEntry {
  generation: number;
  elo: number;
  ci95?: number;
  games_seen?: number;
  sample_game_pgn?: string;
}

/** A generation's rating from games against Stockfish at known UCI_Elo levels. */
export interface AnchoredEntry {
  generation: number;
  elo: number;
  ci95: number;
  games: number;
  nodes: number;
}

export interface Progress {
  anchor?: string;
  updated?: string;
  /** Self-play Elo: relative to the run's first net, inflated. */
  entries: ProgressEntry[];
  anchored_scale?: string;
  anchored?: AnchoredEntry[];
}

export const api = {
  getSettings: () => invoke<Settings>("get_settings"),
  setSettings: (settings: Settings) => invoke<Settings>("set_settings", { settings }),
  listCheckpoints: () => invoke<CheckpointInfo[]>("list_checkpoints"),
  getProgress: () => invoke<Progress | null>("get_progress"),
  engineStatus: () => invoke<[LoadedEngine | null, LoadedEngine | null]>("engine_status"),
  loadEngine: (slot: Slot, generation: number, device?: DeviceChoice) =>
    invoke<LoadedEngine>("load_engine", { slot, generation, device }),
  startAnalysis: (slot: Slot, fen: string, moves: string[], limit: SearchLimit, multipv: number) =>
    invoke<AnalysisInfo>("start_analysis", { slot, fen, moves, limit, multipv }),
  stopAnalysis: (slot: Slot) => invoke<void>("stop_analysis", { slot }),
  engineMove: (slot: Slot, fen: string, moves: string[], limit: SearchLimit) =>
    invoke<{ uci: string | null; info: AnalysisInfo }>("engine_move", { slot, fen, moves, limit }),
  rawPolicy: (slot: Slot, fen: string, moves: string[]) =>
    invoke<{ policy: [string, number][]; wdl_white: Wdl }>("raw_policy", { slot, fen, moves }),
  startMatch: (request: MatchRequest) => invoke<MatchSummary>("start_match", { request }),
  stopMatch: () => invoke<void>("stop_match"),
};

export function onAnalysisInfo(cb: (slot: Slot, info: AnalysisInfo) => void): Promise<UnlistenFn> {
  return listen<{ slot: Slot; info: AnalysisInfo }>("analysis-info", (e) =>
    cb(e.payload.slot, e.payload.info),
  );
}

export function onMatchMove(cb: (e: MatchMoveEvent) => void): Promise<UnlistenFn> {
  return listen<MatchMoveEvent>("match-move", (e) => cb(e.payload));
}

export function onMatchEnd(cb: (e: MatchEndEvent) => void): Promise<UnlistenFn> {
  return listen<MatchEndEvent>("match-end", (e) => cb(e.payload));
}

/** Tauri rejects with the Rust error string; turn anything into a message. */
export function errorText(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e);
}

/** "+1.23" from White's view; a proven result shows as "+M"/"−M" (forced mate). */
export function formatCp(cp: number, wdl?: Wdl): string {
  if (wdl && wdl[0] === 1) return "+M";
  if (wdl && wdl[2] === 1) return "−M";
  if (cp === 0) return "0.00";
  return (cp > 0 ? "+" : "−") + (Math.abs(cp) / 100).toFixed(2);
}

/** White's expected score W + D/2 (0..1): the eval bar's height. */
export function expectedScore(wdl: Wdl): number {
  return wdl[0] + wdl[1] / 2;
}

export function pct(x: number): string {
  return `${Math.round(x * 100)}%`;
}

export function limitLabel(limit: SearchLimit): string {
  if (limit === "infinite") return "infinite";
  return "nodes" in limit ? `${limit.nodes} nodes` : `${limit.time_ms} ms`;
}
