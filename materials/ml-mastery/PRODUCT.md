# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

One learner: the author, studying ML from first principles to become an ML engineer/researcher. Used for long, focused sessions, at night and during the day; the page follows the OS light/dark setting and both themes must be first-class.

## Product Purpose

"ML from the Metal": an interactive course of 13 chapters, from the chain rule to a GPT trained in the browser. Success means the learner can derive gradients, read a loss curve, and write a small GPT from an empty file.

## Positioning

Built around one loop, repeated hundreds of times: **predict, build, break, explain**. Every code cell runs real Python + NumPy in the browser (Pyodide) and exercises are checked by hidden tests; nothing is read passively.

## Operating Context

Chapters are markdown with `:::predict`, `:::reflect`, `:::code` blocks (`src/lessons/*.md`). Code cells use CodeMirror; plots are SVG drawn from Python-emitted specs. Progress lives in localStorage. Vite + TypeScript, no framework.

## Capabilities and Constraints

- Block types: prose, Predict (multiple choice, locks after answering), Explain (free text, reference answer unlocks after 40 chars), Exercise (tests, hints, solution unlocks after 3 fails, debrief), Experiment (run only).
- Content and behaviour are fixed; this is a presentation-layer project.

## Brand Commitments

Name: "ML from the Metal". Voice: direct, second person, no hype.

## Evidence on Hand

The 13 lesson files are the only content. No testimonials, users or metrics exist; none may be invented.

## Product Principles

- The work (predicting, running code) outweighs the reading.
- Being wrong is the point; failure states are informative, not alarming.
- Long-session comfort over first-glance impact.
