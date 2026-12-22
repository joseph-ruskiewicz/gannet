# Building the Gannet guide

Run the build from the repository root with Python 3.9+ and Rust 1.88+.
It uses the standard libraries and the checked-in example catalog. No Cargo
dependencies or application server are required.

```sh
python3 book/build.py
python3 book/check.py
python3 -m http.server 8000 --directory book/book
```

Open <http://localhost:8000/>. GitHub Pages publishes the same `book/book`
directory. Edit HTML fragments in `book/src` and the ordered groups and labels
in `book/chapters.json`. Keep heading IDs stable for shared links. Each
interactive chapter starts with an H1 and a paragraph with class `intro`.
Record changes in the Unreleased section of `book/src/changelog.html`.

The builder uses `page.html` for the guide and `explorer.html` for charts.
It generates the chapter outline, search index, printable guide and HTML
downloads. Press Ctrl or Command + K to search. The left and right arrows
move between chapters when focus is outside an interactive control.

## Topcoat Blocks

The [Topcoat Blocks libraries](https://github.com/joseph-ruskiewicz/topcoat-blocks/tree/f935083/libraries)
supply the MIT-licensed assets and component markup. The static guide adapts
the Sidebar, Breadcrumb Trail and Markdown Reader to link directly to HTML
pages. Mobile navigation moves the same chapter links into a modal Side Drawer.

Foundations supplies the menubar, chapter items, typography, collapsible
sections, scroll areas, empty state and toast. Grid sorts and filters the
chart tables and reference tables of ten or more rows locally. The native
Select switches to compact Search Select for ten or more examples. Load
`navigation.js` before Command and `guide.js` before Tabs. The Tabs script
binds only tab buttons, leaving Copy buttons independent.

The build compiles `book/code.rs` to run the lexer from Prompt's
`components/code_block.rs` at build time. Update the section beginning with
the documentation for `pub fn highlight` in `components/topcoat_prompt/highlight.rs`
when syncing upstream. The static Copy button reads plain text from the
currently displayed block. If clipboard access fails it selects the code.

## Resuming the guide

Opening the guide root or `index.html` resumes the last chapter in this browser.
Only chapters listed in the sidebar can be restored. A link with a query string
or section anchor opens its destination directly. The logo and User guide
breadcrumb link to `introduction.html` so readers can always start over.

## Example and dataset choices

Each chapter remembers the last example the reader picked by label. An
explicit `?example=` link takes priority without replacing that preference.
If a saved example disappears, the chapter opens its first example. The
Datasets chapter has only the shared dataset picker.

Each page loads its chapter catalog. Examples with live calculations also load a shared WebAssembly bundle on demand. Choosing a different dataset
loads a local script under `data/` for that chapter and dataset. Scripts contain
the source values, computed outputs, SVG templates and highlighted programs.
They work over both HTTP and local file URLs. Repeat selections reuse the
loaded data. Selecting a dataset saves it in local storage. An incompatible
example opens on its default. Explicitly selecting an incompatible dataset
shows the reason and a compatible alternative. Shared links
can override the saved dataset for the current chapter without changing it.
The selector retains the chosen CO₂ or electricity demand window where
available and falls back to the other window for the same series.

`choices()` in `examples.py` lists compatible inputs. The regular series
include national tourism totals and both CO₂ windows. STL and the dataset
catalog use the full electricity series. Other examples use its first 14
days to keep the interactive charts and slider downloads small.
`adapt_programs()` adjusts the four code samples together before computing
the outputs. Keep the dates and units in `theme/guide.js` aligned with them.

Each regular series has either a runnable recipe or an explanation from
`limitation()`. Keep those explanations separate from valid empty results
such as period detection without a qualifying peak. Annual examples label
assumed cycles as exploratory. Elapsed-time LOESS measures calendar gaps
in days on regular series. The causality examples use measured predictors. Rebuild `catch22.json` whenever the catch22 input list changes.

## Graphs

The build compiles `book/graphs.rs` in a temporary directory. It uses the
[Topcoat Graph geometry helpers](https://github.com/joseph-ruskiewicz/topcoat-blocks/tree/f935083/libraries/topcoat-graph/helpers)
in `book/components/topcoat_graph` to generate responsive SVG lines, bars,
ticks and grid lines. Comparison pairs share a value scale. Each chapter
reuses identical graphs across examples.

`theme/guide.js` supplies the category labels, tooltips and data tables.
Focus a plot and press Left, Right, Home or End to inspect its values.

Wrap an inline code sample in `<div data-example="section-id">` on its own
line and close it with `</div>` on its own line. The builder uses the sample
for print and browsers without JavaScript. Use
`<pre><code class="language-rust" data-include="arrow_loess.rs"></code></pre>`
to include a file from `examples/`. The interactive version uses the matching
entry in `inline_examples.py`.

## Updating the examples

Edit `book/examples.py` for chart recipes and `book/inline_examples.py`
for reference sections. Each inline key is a heading anchor. Use a suffix
such as `-2` for the next example under the same heading. Each recipe supplies the Rust and Python calls,
plus Polars expressions. `book/polars_examples.py` builds multi-step queries
and handles nonstandard output shapes. Use native expressions for each
calculation. In Rust, `polars_compat::analysis` also supports composing
several kernels in one group-wise operation. Static charts use precomputed
outputs of the Python examples. The browser never executes the displayed code.

Name each Rust dependency explicitly. Add new recipe symbols to
`book/rust_imports.py` and run `python book/examples.py --check-rust`
to catch missing or unused imports. For interactive choices, verify that
switching models also changes the imports.

From the repository root, use Node 22 or later and a Python 3.12 virtual environment.

```sh
python -m pip install './gannet-py[polars,arrow,pandas,plot]' scikit-learn
python book/examples.py
python book/transform_controls.py
python book/build.py
python book/verify_topcoat.py /tmp/topcoat-results.csv
```

The generator runs the Python chart variants and checks chapter and
public API coverage. Include both `book/theme/examples.js` and
`book/variants.json` with recipe changes. Run `python book/check.py`
to check the built chapters, inline anchors and tabs without the bindings.

The verifier runs the chart and inline programs, every supported dataset at
its default settings, and the precomputed transform and smoothing settings.
It also runs standalone code blocks. Node supplies the interactive programs
from the shipped browser templates. The Rust programs compile in batches
with separate imports. Python runs each program in a fresh namespace.
The four tabs must agree on shape, missing values and numeric results after
accounting for table metadata. Relative tolerance is 1e-8 (1e-7 for inverse
transforms) and absolute tolerance is 1e-9.

## Before a release

Check the **Guide examples** workflow on the exact commit before running
`cargo publish`. The workflow runs on relevant pull requests and pushes to
main, on Rust version tags and on manual dispatch. It builds a Python wheel,
unpacks the Cargo package and runs the guide against both. The Python release
workflow uses its Linux x86-64 wheel for the same check and requires success
before publishing to PyPI. Download `guide-example-results` for the CSV.

To check a local Cargo package, extract the .crate archive and pass
`--crate /path/to/extracted/gannet-VERSION` to `book/verify_topcoat.py`.
The default uses the current checkout. The optional CSV path records the
four-tab comparisons.

## Interactive calculations

The 21 chapters listed by `book/lab/catalog.py` use a browser worker.
The control definitions and Rust and Python calls live in `book/lab/recipes.py`.
The builder generates all four code templates. The Polars tabs use native
expressions where available and pass column values to the library when
a call needs options or outputs the expression omits.

The worker runs compiled Gannet functions locally. It receives only the
example identifier, dataset identifier, numeric settings and code to
highlight. Links save changed settings in `param.*` query parameters.
Switching examples cancels pending work. The original static example
remains available if the worker cannot load.

After changing a recipe, dataset source or Rust implementation, run these
commands from the project root. The standard guide build uses the checked-in
`book/theme/lab-engine.js` and needs no WebAssembly toolchain.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
python3 book/lab/compile.py
python3 book/build.py
python3 book/check.py
node book/lab/check.cjs
```

The last check runs every supported dataset at the default settings,
compares results with the original chart catalog and exercises invalid
settings. Run it with Node 22 or later. In the Fourier example the live
chart shows the highest selected cosine so changing the harmonic count
has a visible effect. The original example shows the first sine.

## Interactive transforms, smoothing and clustering

Run `book/transform_controls.py` after changing the transform examples,
datasets or parameter choices. Commit `book/transform_outputs.json` with
those changes. The generator checks Python and Polars results for each
valid setting and records an explanation for each unsupported combination.
The builder creates a separate script for each example and dataset.
Only the selected script loads. Links store the active parameters in
the query string. Fitted examples reserve the final 12 observations.
Inverse power transforms use a relative tolerance of 1e-7 in the generator
because inversion can amplify small rounding differences.

The smoothing controls load a script for the selected method and dataset.
`smoothing_controls.py` runs both Python variants at each slider setting
during catalog generation. The static builder turns those results into
Topcoat graphs and matching code tabs. Keep the controls in sync with
the numeric arguments in the examples. The URL records the current value.

`cluster_examples.py` fits models on complete Cylinder–Bell–Funnel signals
or equal-length windows from a regular series. Windowed data have no
reference classes, so supervised examples require the simulated inputs. Row IDs are one-based in the explorer. Model labels start at zero.
The graph renderer shares a scale across the groups. For a medoid, the
checker verifies the highlighted line equals the corresponding input row.

## catch22 v1.0 plots and timings

Use the local bindings and pycatch22 1.0.2 in a Python 3.12 environment. From the repository root, run

```sh
uv venv --python 3.12 /tmp/gannet-catch22
uv pip install --python /tmp/gannet-catch22/bin/python ./gannet-py pycatch22==1.0.2 numpy==2.4.4 scipy==1.17.1
/tmp/gannet-catch22/bin/python tests/golden/check_catch22.py
/tmp/gannet-catch22/bin/python book/catch22_traces.py
/tmp/gannet-catch22/bin/python book/bench_catch22.py
python3 book/build.py
python3 book/check.py
```

Regenerate `book/catch22.json` after changing the catch22 inputs in
`book/variants.json`. The generator independently computes each plot and
checks its result against the unmasked reference value. It also checks the order, names and values
returned by the local Gannet bindings. The static build
renders the traces with Topcoat Blocks and includes each dataset's plots
in its existing script. The benchmark prints median microseconds per
call. Record the hardware and package versions when updating the table
in `book/src/catch22.html`.
