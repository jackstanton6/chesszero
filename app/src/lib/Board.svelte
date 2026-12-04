<script lang="ts">
  // cm-chessboard wrapper: drag & drop or click-click moves with legal-target dots,
  // last-move highlight, and arrows (search line vs raw policy). Promotions made on the
  // board become a queen; type "e7e8n" in the move box for anything else.
  import { onMount } from "svelte";
  import { Chessboard, BORDER_TYPE, COLOR, INPUT_EVENT_TYPE } from "cm-chessboard/src/Chessboard.js";
  import { Markers, MARKER_TYPE } from "cm-chessboard/src/extensions/markers/Markers.js";
  import { Arrows } from "cm-chessboard/src/extensions/arrows/Arrows.js";
  import "cm-chessboard/assets/chessboard.css";
  import "cm-chessboard/assets/extensions/markers/markers.css";
  import "cm-chessboard/assets/extensions/arrows/arrows.css";
  import type { Move } from "chess.js";

  export interface BoardArrow {
    from: string;
    to: string;
    /** "search": the engine's line; "policy-1".."policy-3": raw policy, strongest first. */
    kind: "search" | "policy-1" | "policy-2" | "policy-3";
  }

  interface Props {
    fen: string;
    orientation?: "w" | "b";
    /** Which side may be moved by hand (null: nobody). */
    movable?: "w" | "b" | "both" | null;
    legalFrom?: (square: string) => Move[];
    onmove?: (uci: string) => boolean;
    arrows?: BoardArrow[];
    lastMove?: { from: string; to: string } | null;
    label?: string;
  }

  let {
    fen,
    orientation = "w",
    movable = null,
    legalFrom = () => [],
    onmove = () => false,
    arrows = [],
    lastMove = null,
    label = "Chess board",
  }: Props = $props();

  const LAST_MOVE = { class: "marker-last-move", slice: "markerSquare" };
  let el: HTMLDivElement;
  // cm-chessboard has no type declarations; keep its object untyped here only.
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let board: any = $state(null);

  onMount(() => {
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    board = new Chessboard(el, {
      position: fen,
      orientation: orientation === "w" ? COLOR.white : COLOR.black,
      assetsUrl: "/cm-chessboard/",
      style: {
        borderType: BORDER_TYPE.none,
        animationDuration: reduced ? 0 : 150,
        pieces: { file: "pieces/standard.svg" },
      },
      extensions: [{ class: Markers, props: { autoMarkers: null } }, { class: Arrows }],
    });
    return () => board?.destroy();
  });

  $effect(() => {
    board?.setPosition(fen, true);
  });

  $effect(() => {
    board?.setOrientation(orientation === "w" ? COLOR.white : COLOR.black);
  });

  $effect(() => {
    if (!board) return;
    board.removeMarkers(LAST_MOVE);
    if (lastMove) {
      board.addMarker(LAST_MOVE, lastMove.from);
      board.addMarker(LAST_MOVE, lastMove.to);
    }
  });

  $effect(() => {
    if (!board) return;
    board.removeArrows();
    for (const a of arrows) board.addArrow({ class: `arrow-${a.kind}` }, a.from, a.to);
  });

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  function handler(event: any): boolean | void {
    switch (event.type) {
      case INPUT_EVENT_TYPE.moveInputStarted: {
        const moves = legalFrom(event.squareFrom);
        if (moves.length === 0) return false;
        event.chessboard.addLegalMovesMarkers(moves);
        return true;
      }
      case INPUT_EVENT_TYPE.validateMoveInput: {
        event.chessboard.removeLegalMovesMarkers();
        const move = legalFrom(event.squareFrom).find((m) => m.to === event.squareTo);
        if (!move) return false;
        return onmove(event.squareFrom + event.squareTo + (move.promotion ? "q" : ""));
      }
      case INPUT_EVENT_TYPE.moveInputCanceled:
        event.chessboard.removeLegalMovesMarkers();
    }
  }

  $effect(() => {
    if (!board) return;
    board.disableMoveInput();
    if (movable) {
      const color = movable === "both" ? undefined : movable === "w" ? COLOR.white : COLOR.black;
      board.enableMoveInput(handler, color);
    }
  });
</script>

<div class="board" bind:this={el} role="img" aria-label="{label}: {fen}"></div>

<style>
  .board {
    width: var(--board-size);
    aspect-ratio: 1;
  }
  .board :global(.cm-chessboard.default .board .square.white) {
    fill: var(--square-light);
  }
  .board :global(.cm-chessboard.default .board .square.black) {
    fill: var(--square-dark);
  }
  .board :global(.marker-last-move) {
    fill: var(--accent);
    opacity: 0.25;
  }
  .board :global(.arrow-search .arrow-head) {
    fill: var(--arrow-search);
  }
  .board :global(.arrow-search .arrow-line) {
    stroke: var(--arrow-search);
    stroke-linecap: round;
    opacity: 0.75;
  }
  .board :global([class*="arrow-policy"] .arrow-head) {
    fill: var(--arrow-policy);
  }
  .board :global([class*="arrow-policy"] .arrow-line) {
    stroke: var(--arrow-policy);
    stroke-linecap: round;
  }
  .board :global(.arrow-policy-1) {
    opacity: 0.8;
  }
  .board :global(.arrow-policy-2) {
    opacity: 0.5;
  }
  .board :global(.arrow-policy-3) {
    opacity: 0.3;
  }
</style>
