# ML from the Metal

An interactive course for aspiring ML engineers and researchers. 13 chapters, from the chain rule to a GPT
you train in the browser, built around one loop: **predict, build, break, explain**.

```sh
npm install
npm run dev        # open the URL it prints
```

Code cells run real Python + NumPy in the browser (Pyodide, in a web worker). The interpreter is fetched
from a CDN on the first run, so that one needs a network connection. Progress is saved in localStorage.

## Layout

| Path | What |
|---|---|
| `src/lessons/*.md` | the course: markdown plus `:::predict`, `:::reflect`, `:::code`, `:::lib` blocks |
| `src/parse.ts` | parser for that format |
| `src/main.ts`, `src/style.css` | the site (sidebar, cards, editors, progress) |
| `src/pyworker.ts`, `src/runner.ts` | the Python worker and its client |
| `src/py/nanograd.py` | the ~200 line autograd engine used from chapter 5 on |
| `src/py/lab.py`, `src/plots.ts` | plotting: Python emits a spec, TypeScript draws SVG |
| `public/names.txt` | the dataset (32k first names, from karpathy/makemore) |

## Checking the course itself

```sh
npm run check            # needs uv; runs every cell with native Python
npm run check 09         # one chapter
```

For every exercise it asserts that the reference solution passes the tests and the starter code does not,
and that every experiment cell runs. Run it after editing a lesson.

## Lesson format

```
:::code id=unique-id title="Shown in the card header"
Prompt (markdown).
--- setup
hidden python run first;  `#use: other-id` inlines a :::lib body or another exercise's solution
--- starter
what the learner sees
--- tests
asserts; the message of a failed assert is shown to the learner
--- solution
--- hint
(repeatable)
--- debrief
shown after passing
:::
```
