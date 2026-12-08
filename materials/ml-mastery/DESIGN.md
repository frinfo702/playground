---
name: ML from the Metal
description: An interactive ML course drawn as one metro line; chapters are stations, graded blocks are stops.
colors:
  line-orange: "#dd5a0d"
  signage-ground: "#f5f2ea"
  panel-white: "#fffdf8"
  ink: "#171614"
  mute: "#6a675e"
  rule: "#e2ddd2"
  code-wash: "#ede9df"
  cleared-green: "#226a3f"
  wrong-red: "#b0392b"
  syntax-keyword: "#1f5a8a"
  syntax-string: "#2a6b3c"
  syntax-number: "#8a5410"
  syntax-function: "#0c6a61"
  night-line-orange: "#ff9046"
  night-ground: "#111210"
  night-panel: "#191a17"
  night-ink: "#ece9e1"
  night-mute: "#a8a49b"
  night-rule: "#2c2d29"
  night-code-wash: "#1c1d1a"
  night-chip: "#30322d"
  night-cleared-green: "#7ad498"
  night-wrong-red: "#ff8f7c"
  night-syntax-keyword: "#8fb8e8"
  night-syntax-string: "#8ad9a4"
  night-syntax-number: "#edc47c"
  night-syntax-function: "#6ad8cc"
typography:
  display:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "56px"
    fontWeight: 700
    lineHeight: 1.03
    letterSpacing: "-0.035em"
  headline:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "30px"
    fontWeight: 700
    lineHeight: 1.14
    letterSpacing: "-0.028em"
  title:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "20px"
    fontWeight: 600
    lineHeight: 1.3
  stop-title:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "19px"
    fontWeight: 700
    letterSpacing: "-0.018em"
  lede:
    fontFamily: "Newsreader, Source Serif 4, Georgia, serif"
    fontSize: "20.5px"
    fontWeight: 400
    lineHeight: 1.58
  body:
    fontFamily: "Newsreader, Source Serif 4, Georgia, serif"
    fontSize: "18px"
    fontWeight: 400
    lineHeight: 1.72
  nav:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "14.5px"
    fontWeight: 500
    lineHeight: 1.28
  label:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "10.5px"
    fontWeight: 700
    letterSpacing: "0.145em"
  code:
    fontFamily: "JetBrains Mono, ui-monospace, SF Mono, Menlo, monospace"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.7
rounded:
  xs: "3px"
  sm: "5px"
  md: "9px"
  lg: "10px"
  card: "14px"
  slab: "16px"
  station: "18px"
  full: "50%"
spacing:
  xs: "8px"
  sm: "12px"
  md: "16px"
  lg: "24px"
  stop: "38px"
  page: "56px"
  section: "62px"
  head: "70px"
  head-bottom: "46px"
  pager: "88px"
components:
  button-primary:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.signage-ground}"
    rounded: "{rounded.md}"
    padding: "0 16px"
    height: "40px"
  button-primary-night:
    backgroundColor: "{colors.night-chip}"
    textColor: "{colors.night-ink}"
    rounded: "{rounded.md}"
    padding: "0 16px"
    height: "40px"
  button-secondary:
    backgroundColor: "{colors.panel-white}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    padding: "0 16px"
    height: "40px"
  button-ghost:
    textColor: "{colors.mute}"
    padding: "0 8px"
    height: "40px"
  answer-option:
    backgroundColor: "{colors.panel-white}"
    textColor: "{colors.ink}"
    rounded: "{rounded.lg}"
    padding: "13px 16px 13px 52px"
    height: "50px"
  kind-tag:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.signage-ground}"
    typography: "{typography.label}"
    rounded: "{rounded.sm}"
    padding: "0 8px"
    height: "22px"
  station-badge:
    backgroundColor: "{colors.panel-white}"
    textColor: "{colors.ink}"
    rounded: "{rounded.station}"
    size: "80px"
  exercise-card:
    backgroundColor: "{colors.panel-white}"
    rounded: "{rounded.card}"
    padding: "20px 24px 24px"
  next-station-slab:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.signage-ground}"
    rounded: "{rounded.slab}"
    padding: "16px 20px 16px 16px"
  next-station-slab-night:
    backgroundColor: "{colors.night-panel}"
    textColor: "{colors.night-ink}"
    rounded: "{rounded.slab}"
    padding: "16px 20px 16px 16px"
  text-field:
    backgroundColor: "{colors.panel-white}"
    textColor: "{colors.ink}"
    rounded: "{rounded.lg}"
    padding: "15px 17px"
---

# Design System: ML from the Metal

## Overview

**Creative North Star: "The Metro Line"**

The whole course is one metro line. Thirteen chapters are stations on a vertical line diagram in the left rail, and every graded block in a chapter is a stop on a second line that runs down the margin of the reading column. The learner always sees where they stand, which stops are cleared, and what the next station is.

The line is drawn, not decorated: it leaves the station badge, runs through every stop, and ends in a terminus ring above the pager. It is solid up to the station you are standing on and faint beyond it. Each section heading is a tick on the line. A cleared stop carries a tick inside its dot. This is the whole visual idea; everything else is quiet enough to let it read.

The surface is warm paper (ivory by day, near-black charcoal at night), near-black ink, and one committed line colour at full saturation. The frame is a signage grotesk; the reading column is a warm book serif; mono is reserved for code and what code emits. Light and dark are both first-class. Dark mode is not an inversion: heavy surfaces become panel-coloured slabs with ink text.

The world refuses the editorial-serif-on-graph-paper lab notebook and the dashboard of grey cards. The build ships no rasters; every mark is CSS or inline SVG.

**Key Characteristics:**
- One line colour, used only for the line, its stations and badges, the section ticks that sit on the line, and the focus ring and caret.
- Signage grotesk (Archivo) for every frame element; reading serif (Newsreader); mono (JetBrains Mono) only for code and machine output.
- Stops as marks: hollow, filled, ringed, bar; a cleared code stop is ticked inside.
- Warm paper ground with white-warm panels, hairlines, and exactly one ambient shadow on graded work.
- The route fills to the station you are standing on.
- The next decision only: the pager shows the next station and its stop count.

## Colors

A warm neutral palette carrying one saturated orange line, plus a green/red pair for verdicts and a four-colour syntax set.

### Primary
- **Line Orange** (line-orange; night-line-orange at night): the line in the rail, the margin route, the curved mobile branch, the station badge border, the pager chip, the h2 ticks, and the brand mark. It also draws the keyboard focus ring and the text caret.
- It is a vermilion orange on warm paper: #dd5a0d by day, #ff9046 at night.

### Secondary
- **Cleared Green** (cleared-green / night-cleared-green): the "Cleared" badge, passing verdicts, the correct answer option (a green letter tile, a 7% wash and a green-tinted border), and the debrief wash.
- **Wrong Red** (wrong-red / night-wrong-red): failing verdicts and the chosen wrong option (a red X tile, a 6% wash and a tinted border). Also the hover colour of "Reset progress".

### Tertiary: syntax
- **Keyword Blue**, **String Green**, **Number Ochre**, **Function Teal**: CodeMirror highlighting only. Comments are mute italic.

### Neutral
- **Signage Ground** (signage-ground / night-ground): page background, and the background of plots.
- **Panel White** (panel-white / night-panel): cards, answer options, text fields, editors, the inside of station badges and hollow stop dots.
- **Ink** (ink / night-ink): text, stop dots and their fill, the kind tag, the light-mode primary button, the next-station slab.
- **Mute** (mute / night-mute): ledes, notes, counts, link underlines, comments, the experiment tag outline, secondary text.
- **Rule** (rule / night-rule): 1px dividers, card and field borders, plot gridlines, scrollbar.
- **Code Wash** (code-wash / night-code-wash): code blocks, inline code, the editor, hint and explanation boxes.
- **Night Chip** (night-chip): the kind tag and primary button fill in dark mode, so neither becomes an inverted light slab.

### Plot series
Plots use the Tokyo Metro line colours in this order: Tozai #009bbf, Chiyoda #00a051, Marunouchi #e60012, Fukutoshin #9c5e31, Namboku #00ada9, Yurakucho #c1a470, Hibiya #9caeb7, Ginza #f39700. Ginza comes last because it is the course's own line. Heatmaps ramp Tozai blue by opacity and mark NaN cells in Marunouchi red.

### Named Rules
**The One Line Rule.** Line Orange is reserved for the line, its stations, the station badge, the h2 ticks that sit on the line, and the focus ring and caret. It never fills text, buttons, links, or washes inside the reading column.

**The Panel Slab Rule.** In dark mode, heavy surfaces (primary button, kind tag, next-station slab) become panel- or chip-coloured slabs with ink text. Never invert to a light slab at night.

**The Ink Link Rule.** Links are ink with a 1px mute underline offset 0.18em, thickening to 2px on hover. Links are never orange or blue.

## Typography

**Display Font:** Archivo (with Helvetica Neue, Arial)
**Body Font:** Newsreader with optical sizing (with Source Serif 4, Iowan Old Style, Georgia)
**Label/Mono Font:** JetBrains Mono (with ui-monospace, SF Mono, Menlo)

**Character:** Transit signage over a book. Archivo names and frames things with a hard, plain voice; Newsreader carries the argument with a little warmth and a real italic. The pairing keeps the frame modern and the reading human.

### Hierarchy
- **Display** (Archivo 700, 56px, 1.03, -0.035em; 36px under 1020px, 32px under 560px): the chapter title beside the station badge, balanced.
- **Headline** (Archivo 700, 30px, 1.14, -0.028em; 26px under 1020px): section heads in prose, 62px above.
- **Title** (Archivo 600, 20px, 1.3): sub-sections in prose.
- **Stop title** (Archivo 700, 19px, 1.25, -0.018em): exercise and experiment titles, marked up as h2.
- **Lede** (Newsreader 400, 20.5px, 1.58, mute; 18px under 1020px, 17px under 560px): the chapter tagline, max 31em.
- **Body** (Newsreader 400, 18px, 1.72): prose, max 66ch. Cards and prompts step down to 16px/1.62. Strong is weight 650.
- **Nav** (Archivo 500, 14.5px, 1.28): line-diagram station names. Station codes ("M 00") and counts are 11px, tabular figures.
- **Label** (Archivo 700, 10.5px, 0.145em, uppercase): the chapter kicker and table heads. Kind tags are 10px at 0.13em. Table heads use 10.5px uppercase.
- **Code** (JetBrains Mono 13px, 1.7): code blocks, the editor, verdicts. Inline code is 0.855em, on a 4% ink wash, no visible box.

### Named Rules
**The Signage Frame Rule.** Every frame element (nav, headings, tags, buttons, badges, pager, table chapter names) is Archivo. The serif appears only in reading text, ledes, descriptions, and text fields.

**The Machine Mono Rule.** Mono is for code and what code emits: editor, code blocks, verdicts, plot axis labels. Never for headings or labels.

**The Measure Rule.** Reading prose never exceeds 66 characters. Cards are wider than the measure, so a card reads as an instrument, not as another paragraph.

## Layout

A two-column shell: a 312px sticky line-diagram rail with a 1px rule on its right, and a main area padded 56px. The article is max 790px, centred, with a 64px left gutter where the route runs. Reading text is held to 66ch.

The route is one 4px line at the gutter, its centre 22px from the article edge. It starts under the station badge and runs to the pager. Stops sit on it at each block: 16px dots, and an 18×5px bar for experiments. Blocks are spaced 38px apart. Section headings put a 12×3px tick on the line at the h2 baseline. The pager sits 88px below the last block, and its terminal ring (20px, 4px ink border) ends the line exactly at its centre.

The chapter head is asymmetric: an 80px station badge (18px radius, 6px orange border, panel fill) with "M" over the number, a 26px gap, then a kicker, the display title, and the lede. The head sits 18px to the left of the article edge so the badge's centre lands on the line. The line leaves the badge bottom, draws down the head once on arrival, and continues into the route.

Under 1020px the rail becomes a sticky top bar. The line turns horizontal: 64px-wide station slots, codes only, scrolling sideways with the current station centred. The track stays fixed while stations scroll, and fades at both edges. The article gutter narrows to 38px, the route thins to 4px, and the station badge (58px) sits in the flow above the title. **The route starts with a curved branch:** a 4px orange elbow with a 14px radius leaves the badge's left side and turns down into the margin line. Under 560px the gutter is 34px and the title drops to 32px.

Section rhythm: 70px top padding on the chapter head, 46px below the lede; 62px above headlines; 36px above titles.

## Elevation & Depth

Mostly flat and tonal. Panels sit on the ground with a 1px rule border and a hair of warmth. There is one resting shadow: graded exercise cards carry a faint two-layer ambient lift. The next-station slab gains a soft drop shadow and a 2px lift on hover.

### Shadow Vocabulary
- **Exercise lift** (`0 1px 2px rgb(23 22 20 / .03), 0 14px 34px -30px rgb(23 22 20 / .55)`): graded exercise cards only. Focus-within deepens it.
- **Slab hover** (`0 2px 4px rgb(23 22 20 / .10), 0 22px 44px -24px rgb(23 22 20 / .70)`): the next-station slab.
- **Station knockout** (`0 0 0 3px var(--bg)` in the rail, `0 0 0 4px var(--bg)` on the route): stop and station dots punch a clean hole in the line.

### Named Rules
**The Graded Lift Rule.** Only graded work lifts. Experiments drop the shadow and the fill, and use a dashed rule border on a transparent ground.

## Shapes

Gently rounded rectangles, sized up with the element: inline code and pre 3–10px, kind tag and keycap 5px, nav rows 8px, buttons 9px, options, fields, editor, pre and plots 10px, the next slab 16px, cards 14px, the station badge 18px, the pager chip 11px. Stops and the brand mark are circles. Station badges are rounded squares with a thick orange border (6px desktop, 5px mobile and chip) holding "M" over a two-digit number. The line has 4px rounded ends only at the terminus; at the badge it is flush.

## Components

### Buttons
- **Shape:** gently rounded (9px), 40px tall, Archivo 600 14px.
- **Primary:** an ink slab with ground text in light mode; night-chip with ink text in dark mode. Used for Run / Run & check, with a play glyph and a real keycap for the shortcut.
- **Hover / Focus:** primary mixes 13% ground into its fill and lifts 1px; secondary's border goes to ink. Press returns to 0 and scales to 0.98. Focus is the 2px orange ring.
- **Secondary:** panel fill, rule border, ink text (Stop).
- **Ghost:** mute text with no border and no underline at rest (Reset code, Show hint, solution gate); ink on hover. Disabled is 60% opacity and not underlined.
- **Keycap:** a 22×20px 5px-radius chip inside the primary, drawn in currentColor at 30% border and 8% fill; 10.5px Archivo 600.

### Chips
- **Kind tag:** an ink chip with ground text, Archivo 700 10px uppercase, 22px tall. Experiments use a hollow 1px mute outline and mute text instead.
- **Cleared badge:** green uppercase Archivo 700 10.5px with an SVG tick, right-aligned in the tag row, shown only when the stop is cleared.
- **Table chapter number:** Archivo 600 11px tabular mute; table chapter names are Archivo 600 14.5px.

### Cards / Containers
- **Exercise card:** panel fill, 1px rule border, 14px radius, padding 20px 24px 24px, exercise lift. The tag row carries a 1px rule under it, so the card opens like a sign plate.
- **Experiment card:** the same frame with a dashed border, transparent and flat.
- **Predict / Explain:** no frame. The kind tag floats into the question text.
- **Hint / Why / Debrief:** code-wash or verdict-wash boxes, 10px radius, padding 14px 18px, with a bold Archivo 700 11px uppercase lead-in ("Hint 1.", "Correct.", "Debrief."). Debrief uses the green wash and border.

### Inputs / Fields
- **Answer options:** full-width panel rows, 1px rule border, 10px radius, min 50px, with a 24px letter tile (A, B, C, D) at the left. Hover fills the tile with ink. When locked, the correct option turns its tile into a green check and the chosen wrong option into a red ×. Other options fade.
- **Text field:** a serif 17px textarea, panel fill, rule border, 10px radius, 132px minimum. Focus deepens the border; focus-visible keeps the orange ring.
- **Editor:** CodeMirror on code-wash, a 1px rule frame with 10px radius, page-token colours so it follows the theme.

### Navigation
- **Line diagram:** a vertical 4px orange line, solid to the active station and 20% orange beyond it. Each row: stop dot, "M nn" code, station name, cleared/total count. Pending dots are hollow 15px with a 2px mute border; cleared ones fill with ink; the current station is a 22px ring with a 4px ink border and a bold name. Rows are min 48px with a code-wash hover. Mobile: horizontal, codes only, fixed track with fading edges.

### Station Badge (signature)
An 80px rounded square (18px radius, 6px orange border, panel fill) with "M" (9.5px, mute, tracked) over the number (29px, tabular, -0.035em), centred on the margin line at the chapter head. Mobile: 58px. The same form at 50px is the next-station chip, and as a 30px circle with a 4px border it is the brand mark.

### Next Station Pager (signature)
The previous link is a quiet mute text link with an arrow. The next station is a 14px-radius slab (ink in light mode, panel in dark mode) holding the 50px chip, "Next station · N stops" in 10px tracked uppercase at 62% opacity, the station name (20px 700) and an arrow that nudges 4px on hover. The slab lifts 2px. At the terminus, the line ends in a 20px ring and the only footer text is "End of the line".

## Do's and Don'ts

### Do:
- **Do** keep Line Orange on the line, stations, station badges, the h2 ticks that sit on the line, and the focus ring and caret.
- **Do** mark stop state with form (hollow, filled, ringed, tick, bar), and use green/red only to reinforce a verdict.
- **Do** use Archivo for every frame element and Newsreader for reading text held to 66ch.
- **Do** make links ink with a 1px mute underline (offset 0.18em), 2px on hover.
- **Do** use panel-coloured slabs (night-chip, night-panel) for heavy surfaces in dark mode.
- **Do** start the mobile route with the curved orange branch from the station badge.
- **Do** keep the measure: prose 66ch, card copy 16px/1.62.
- **Do** draw icons as inline SVG strokes (2.2px, round caps), and keep the code editor on page tokens.
- **Do** use the line as the progress bar: solid to where you stand, faint beyond.

### Don't:
- **Don't** tint Line Orange into the reading column: no orange text, buttons, links or washes.
- **Don't** invert ink to make dark-mode slabs or buttons.
- **Don't** use mono for headings or labels, or a serif for frame elements.
- **Don't** add shadows beyond the exercise lift and the slab hover.
- **Don't** animate anything on scroll; the entrance and the line draw happen once, on arrival.
- **Don't** show more than the next decision in the pager.
