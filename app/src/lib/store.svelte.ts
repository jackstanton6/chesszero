// App-wide state: settings, the generations on disk, what each engine slot runs.
import { api, errorText, type CheckpointInfo, type LoadedEngine, type Settings } from "./api";
import { Game } from "./game.svelte";

class AppStore {
  /** The games on the Play and Analyse pages (kept while switching pages). */
  playGame = new Game();
  analysisGame = new Game();
  settings = $state<Settings | null>(null);
  checkpoints = $state<CheckpointInfo[]>([]);
  checkpointsError = $state<string | null>(null);
  engines = $state<[LoadedEngine | null, LoadedEngine | null]>([null, null]);
  /** A PGN handed to the Analyse page ("open in Analyse"). */
  pendingPgn = $state<string | null>(null);

  usable = $derived(this.checkpoints.filter((c) => !c.error));
  latest = $derived(this.usable.length ? this.usable[this.usable.length - 1].generation : null);

  async refresh() {
    try {
      this.settings = await api.getSettings();
      this.checkpoints = await api.listCheckpoints();
      this.checkpointsError = null;
    } catch (e) {
      this.checkpoints = [];
      this.checkpointsError = errorText(e);
    }
    this.engines = await api.engineStatus();
  }

  async load(slot: "a" | "b", generation: number): Promise<LoadedEngine> {
    const loaded = await api.loadEngine(slot, generation);
    this.engines = await api.engineStatus();
    return loaded;
  }
}

export const store = new AppStore();
