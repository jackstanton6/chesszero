// cm-chessboard ships plain ES modules without type declarations. Only the names
// Board.svelte uses are declared; the board object itself stays untyped there.
declare module "cm-chessboard/src/Chessboard.js" {
  export const Chessboard: new (el: HTMLElement, props: object) => unknown;
  export const BORDER_TYPE: Record<"none" | "thin" | "frame", string>;
  export const COLOR: { white: string; black: string };
  export const INPUT_EVENT_TYPE: Record<
    "moveInputStarted" | "movingOverSquare" | "validateMoveInput" | "moveInputCanceled" | "moveInputFinished",
    string
  >;
}

declare module "cm-chessboard/src/extensions/markers/Markers.js" {
  export const Markers: unknown;
  export const MARKER_TYPE: Record<string, { class: string; slice: string }>;
}

declare module "cm-chessboard/src/extensions/arrows/Arrows.js" {
  export const Arrows: unknown;
}
