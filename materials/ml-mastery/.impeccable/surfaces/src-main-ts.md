---
version: 1
slug: "src-main-ts"
primary_target: "src/main.ts"
related_targets: ["src/style.css"]
---

# Course reader (all chapter pages)

Scope: the whole app shell (nav, chapter page, blocks, pager). Mode: Read. Build path: code-led.
Audience: one learner (the author), long sessions, light and dark both first-class.
Task: read a chapter, answer predicts, run exercises, see where you are in the course and what is next.

## Direction contract

THESIS: The course is one metro line. Thirteen chapters are stations, every graded block is a stop on a line that runs down the margin of the reading column. Refuses the editorial-serif-on-graph-paper lab notebook.

OWN-WORLD: White signage ground (deep charcoal at night), near-black ink, one committed line colour (Ginza-style orange) used only for the line and its stations. Signage grotesk (Barlow) for every frame element; calm serif body; mono only for code. Station numbering badge: rounded square, thick line-colour border, "M" over the number.

STORY: The learner sees where they stand on the line, reads, stops at each block, sees each stop fill when cleared, and is told the next station and how many stops it has.

FIRST VIEWPORT: Left: line diagram nav, vertical 6px line, station dots (hollow pending, filled cleared, badge for current), counts at right. Main: large station badge, chapter title in grotesk, tagline, reading column (~68ch) with the margin line starting under the badge.

FORM: Metro line diagram and station numbering, candidate 5 of 7 (assigned). seed:2c1813f4ec78f60f. Raises: from cutting bench, state is a mark not a hue (filled, ringed, hollow, tick for non-stop experiments); from airport wayfinding, the pager shows only the next decision with its stop count; from pop sleeve, the line colour committed at full saturation across the frame, never tinted into the column.

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
