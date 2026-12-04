# ChessZero app: design

One page of rules so every screen draws from the same tokens. The values live once,
as CSS custom properties on `:root` in [`src/app.css`](src/app.css); components use
`var(--…)` only.

## Principles

- **The board and the numbers are the interface.** No decoration: no gradients, shadows,
  icons or badges. Hierarchy comes from size, weight and space.
- **Native first.** Plain `<button>`, `<select>`, `<input>`, `<table>`, `<details>`;
  system fonts; the platform's light/dark setting (`prefers-color-scheme`).
- **Always White's point of view** for every evaluation (bar, graph, lines), as in
  docs/ARCHITECTURE.md §14.
- **Accessible by default:** body text ≥ 4.5:1 contrast in both themes, a visible focus
  ring on everything focusable, 32 px minimum targets, every move enterable from the
  keyboard (UCI or SAN), and no motion when `prefers-reduced-motion` is set.

## Tokens

| Token | Light | Dark | Use |
|---|---|---|---|
| `--bg` | `#f6f5f2` | `#1c1c1e` | window background |
| `--surface` | `#ffffff` | `#262628` | panels |
| `--border` | `#d9d6cf` | `#3a3a3d` | panel and table rules |
| `--text` | `#1f1f1f` | `#ececec` | body text (≥ 12:1) |
| `--text-muted` | `#5c5a55` | `#a3a3a8` | labels, secondary numbers (≥ 6:1) |
| `--accent` | `#2f5fb3` | `#8fb4ff` | focus ring, selected state, primary button |
| `--accent-text` | `#ffffff` | `#10213f` | text on `--accent` |
| `--danger` | `#a8322d` | `#ff8a80` | errors |
| `--square-light` / `--square-dark` | `#ecdcb8` / `#b38b62` | same | board |
| `--eval-white` / `--eval-black` | `#f2f2f2` / `#2a2a2a` | same | eval bar and graph fill |
| `--arrow-search` / `--arrow-policy` | `#2f5fb3` / `#c0392b` | same | search line vs raw policy |
| `--series` | `#2f5fb3` | `#6f9cf0` | chart line (passes the dataviz palette checks on both surfaces; the dark accent is too light for a mark) |
| `--grid` | `#e6e3dc` | `#333336` | recessive chart grid |

Type: the system UI font for text, `ui-monospace` for numbers and moves (tabular
figures keep columns steady while values change).

| Token | Size | Use |
|---|---|---|
| `--text-sm` | 0.8125rem | labels, table cells |
| `--text-md` | 0.9375rem | body |
| `--text-lg` | 1.125rem | panel headings |
| `--text-xl` | 1.5rem | the eval number |

Spacing is a 4 px scale: `--space-1` 4 px, `--space-2` 8 px, `--space-3` 12 px,
`--space-4` 16 px, `--space-6` 24 px. One radius, `--radius` 6 px.

## Layout

A top navigation bar (Play · Analyse · Engine match · Progress · Settings) with the
device in use on the right. Board pages: eval bar | board | side panel, the side panel
holding the controls, thinking lines and move list; the eval graph sits under the board.
Below 900 px wide the side panel moves under the board.

## Pieces

cm-chessboard's `standard` sprite (Cburnett pieces, CC BY-SA 3.0, credited in
app/README.md). Not `staunty`: it is CC BY-NC-SA, incompatible with an MIT release.
