"""Build the static Gannet guide from HTML chapters and Topcoat Blocks."""

from html import escape, unescape
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from string import Template

from smoothing_controls import adjust
import transform_controls
from lab import catalog as lab

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "book"
STYLES = [
    "topcoat/" + name
    for name in (
        "foundations",
        "drawer",
        "sidebar",
        "breadcrumbs",
        "markdown",
        "command",
        "select",
        "tabs",
    )
] + ["guide"]
SCRIPTS = [
    "search",
    "navigation",
    "topcoat/command",
    "topcoat/select",
    "topcoat/grid",
    "topcoat/foundations",
    "topcoat/prompt",
    "data/{chapter}",
    "transforms",
    "lab",
    "guide",
    "topcoat/tabs",
]
LANGS = ("Rust", "Rust + Polars", "Python", "Python + Polars")
HEADING = re.compile(r'<h([1234]) id="([^"]+)">(.*?)</h\1>', re.S)
EXAMPLE = re.compile(r'<div data-example="([^"]+)">\n(.*?)\n</div>', re.S)


def script_paths(chapter):
    return [
        f"{name.format(chapter=chapter)}.js"
        if name.startswith("data/")
        else f"theme/{name}.js"
        for name in SCRIPTS
        if name != "transforms" or chapter == "transforms" or chapter in lab.CHAPTERS
        if name != "lab" or chapter in lab.CHAPTERS
    ]


def text(fragment):
    return " ".join(unescape(re.sub("<[^>]+>", " ", fragment)).split())


def read_chapter(key, snippets):
    source = (ROOT / "src" / f"{key}.html").read_text()

    # Reuse the verified Rust program for print and script-free copies.
    def fallback(match):
        tag = match[1]
        rust = escape(snippets[tag][0], quote=False)
        return f'<div data-example="{tag}">\n<pre><code class="language-rust">{rust}</code></pre>\n</div>'

    source = re.sub(r'<div data-example="([\w-]+)"></div>', fallback, source)

    def include(match):
        path = ROOT.parent / "examples" / match[1]
        return f'<code class="language-rust">{escape(path.read_text(), quote=False)}</code>'

    return re.sub(
        r'<code class="language-rust" data-include="([\w-]+\.rs)"></code>',
        include,
        source,
    )


CODE = re.compile(r'<pre><code class="language-([\w-]+)">(.*?)</code></pre>', re.S)


def code_blocks(body, highlighter):
    """Highlight an entire chapter in one pass, including alternative recipes."""
    pairs = [
        (lang, unescape(code)) for lang, code in CODE.findall(body) if lang != "text"
    ]
    result = subprocess.run(
        [highlighter],
        input="".join(f"{lang}\0{source}\0" for lang, source in pairs),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    markup = iter(result.stdout.split("\0"))

    def block(match):
        lang = match[1]
        code = next(markup) if lang != "text" else match[2]
        return f"""<div data-slot="code-block">
<div class="code-header"><span>{lang}</span>
<button class="interactive" type="button" data-slot="copy-button" aria-label="Copy code" title="Copy code"><svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"><g><rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 5V4a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h1"/></g><path d="M4 12l5 5L20 6"/></svg></button></div>
<div class="tf-scroll_area" tabindex="0" role="region" aria-label="{lang} code"><pre><code class="language-{lang}">{code}</code></pre></div>
</div>"""

    return CODE.sub(block, body)


def tabs(tag, programs, arrow=None):
    buttons = []
    panels = []
    for i, (label, program) in enumerate(zip(LANGS, programs)):
        buttons.append(
            f'<button type="button" role="tab" aria-selected="{str(i == 0).lower()}">{label}</button>'
        )
        language = "rust" if i < 2 else "python"
        extra = ""
        if i == 0 and arrow:
            extra = f'<details class="tf-collapsible"><summary>Rust + Arrow</summary><pre><code class="language-rust">{escape(arrow)}</code></pre></details>'
        panels.append(
            f'<article role="tabpanel" tabindex="0"{"" if i == 0 else " hidden"}><pre><code class="language-{language}">{escape(program)}</code></pre>{extra}</article>'
        )
    return f"""<div class="examples" data-recipe="{tag}">
<section class="tb-tabs">
<div class="tools" role="tablist" aria-label="Example language · {tag.replace('-', ' ')}">{"".join(buttons)}</div>
{"".join(panels)}
</section>
</div>"""


def standardize(row):
    mean = sum(row) / len(row)
    scale = (sum((v - mean) ** 2 for v in row) / len(row)) ** 0.5
    return [(v - mean) / scale for v in row]


def graph_templates(recipes, series, renderer):
    """Render repeated inputs once per chapter and share scales for comparisons."""
    requests = {}

    def graph(kind, *rows):
        values = "|".join(
            " ".join("NaN" if v is None else str(v) for v in row) for row in rows
        )
        return requests.setdefault(f"{kind} {values}", len(requests))

    options = []
    for i, recipe in enumerate(recipes):
        axis = recipe.get("axis")
        original = recipe.get("before", series[recipe["data"]])
        if "gap" in recipe:
            start, end = recipe["gap"]
            original = original.copy()
            original[start:end] = [None] * (end - start)
        if "clusters" in recipe:
            groups = recipe["clusters"]
            if width := groups.get("window"):
                original = [original[i:i+width] for i in range(0, len(original)-width+1, width)]
            rows = []
            sizes = []
            for j, center in enumerate(groups["centers"]):
                members = [
                    row for row, label in zip(original, groups["labels"]) if label == j
                ]
                if recipe.get("standardized"):
                    members = [standardize(row) for row in members]
                rows.extend([*members, center])
                sizes.append(str(len(members) + 1))
            ids = [graph("groups:" + ",".join(sizes), *rows)]
        elif "times" in recipe:
            ids = [graph("timed", recipe["times"], original, recipe["out"])]
        elif recipe.get("overlay"):
            ids = [graph("line", original, recipe["out"])]
        elif axis in ("compare", "holdout"):
            sample = original[:12] if axis == "compare" else original[-len(recipe["out"]):]
            ids = [graph("line", sample, recipe["out"])]
        else:
            ids = [graph("line", original)]
            if "out" in recipe:
                kind = "bar" if axis in ("year", "block", "feature", "fold") else "line"
                ids.append(graph(kind, recipe["out"]))
        refs = " ".join(map(str, ids))
        options.append(
            f'<option value="{i}" data-graphs="{refs}">{escape(recipe["label"])}</option>'
        )

    rendered = subprocess.run(
        [renderer],
        input="\n".join(requests),
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    )
    plots = iter(rendered.stdout.splitlines())
    templates = []
    for request, index in requests.items():
        count = request.count("|") + (0 if request.startswith("timed ") else 1)
        if request.startswith("groups:"):
            count = request.split(" ", 1)[0].count(",") + 1
        content = "".join(next(plots) for _ in range(count))
        templates.append(f'<template id="graph-{index}">{content}</template>')
    return "".join(options), "\n".join(templates)


def program_template(i, recipe):
    variants = "".join(
        f'<pre><code class="language-{"rust" if j < 2 else "python"}">{escape(code)}</code></pre>'
        for j, code in enumerate(recipe["code"])
    )
    return f'<template id="programs-{i}">{variants}</template>'


def chart_data(item):
    # The programs already ship as highlighted markup.
    return {k: v for k, v in item.items() if k != "code"} | {
        "usesPolars": "import polars" in item["code"][2]
    }


def write_payload(directory, filename, items, series, renderer, highlighter, **extra):
    options, graphs = graph_templates(items, series, renderer)
    programs = "".join(program_template(i, r) for i, r in enumerate(items))
    payload = dict(
        recipes=[chart_data(item) for item in items],
        values=series[items[0]["data"]],
        markup=f"<select>{options}</select>"
        + graphs
        + code_blocks(programs, highlighter),
        **extra,
    )
    (directory / f"{filename}.js").write_text(
        "document.currentScript.payload = "
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + ";\n"
    )


def feature_plots(rows, renderer):
    """Keep each dataset's teaching charts in its own lazy catalog entry."""
    requests = []
    for row in rows.values():
        values = " ".join(map(str, row["data"]))
        if "guide" in row:
            baseline = " ".join([str(row["guide"])] * len(row["data"]))
            requests.append(f"groups:2 {values}|{baseline}")
        else:
            kind = "bar" if row["bar"] else "line"
            requests.append(f"{kind} {values}")
    plots = subprocess.run(
        [renderer],
        input="\n".join(requests),
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout.splitlines()
    assert len(plots) == len(rows) == 22
    for row, svg in zip(rows.values(), plots):
        row["markup"] = svg
    return rows


def write_catalog(key, data, variants, renderer, highlighter):
    """Load the current chapter first. Other series are self-contained classic scripts
    so file:// previews don't need fetch, CORS or an application server.
    """
    directory = OUTPUT / "data"
    directory.mkdir(exist_ok=True)
    defaults = data["pages"].get(key, [])
    recipes = [chart_data(item) | {"choices": []} for item in defaults]
    by_label = {r["label"]: r for r in recipes}
    features = {}
    if key == "catch22":
        traces = json.loads((ROOT / "catch22.json").read_text())
        features = {
            name: {"features": feature_plots(rows, renderer)}
            for name, rows in traces.items()
        }
    for name, items in variants["pages"].get(key, {}).items():
        for item in items:
            by_label[item["label"]]["choices"].append(name)
        write_payload(
            directory,
            f"{key}-{name}",
            items,
            variants["series"],
            renderer,
            highlighter,
            **features.get(name, {}),
        )
    if key == "smoothing":
        sources = variants["series"] | data["series"]
        by_method = {r["label"]: i for i, r in enumerate(defaults)}
        for name, settings in variants["smoothing"].items():
            base = {r["label"]: r for r in defaults if r["data"] == name}
            base.update({r["label"]: r for r in variants["pages"][key].get(name, [])})
            for label, control in settings.items():
                item = base[label]
                results = "score" if "score" in item else "out"
                steps = [
                    adjust(item, value) | {results: output}
                    for value, output in zip(control["steps"], control["outputs"])
                ]
                filename = f"smoothing-steps-{name}-{by_method[label]}"
                write_payload(
                    directory,
                    filename,
                    steps,
                    sources,
                    renderer,
                    highlighter,
                    **{k: v for k, v in control.items() if k != "outputs"},
                )
    catalog = dict(
        recipes=recipes, series={r["data"]: data["series"][r["data"]] for r in defaults}
    )
    if key == "transforms":
        sources = variants["series"] | data["series"]
        by_method = {r["label"]: i for i, r in enumerate(defaults)}
        adjustable = set()
        for name, label, rows, extra in transform_controls.payloads(data, variants):
            i = by_method[label]
            adjustable.add(i)
            write_payload(directory, f"{key}-steps-{name}-{i}", rows, sources,
                          renderer, highlighter, **extra)
        catalog["adjustable"] = sorted(adjustable)
    if key in lab.CHAPTERS:
        catalog.update(lab.chapter(key, data, variants))
    if features:
        catalog.update(features[defaults[0]["data"]])
    (directory / f"{key}.js").write_text(
        "const guideExamples = "
        + json.dumps(catalog, ensure_ascii=False, separators=(",", ":"))
        + ";\n"
    )


def interactive(key, source, data, explorer, renderer):
    recipes = data["pages"].get(key)
    if not recipes:
        return source

    def inline(match):
        tag, fallback = match.groups()
        arrow = None
        if "<strong>Rust + Arrow</strong>" in fallback:
            arrow = next(
                r["code"][0]
                for r in data["pages"]["arrow"]
                if r["label"] == "STL trend"
            )
        group = tabs(tag, data["inline"][key][tag], arrow)
        return f"{group}\n<noscript>{fallback}</noscript>"

    options, graphs = graph_templates(recipes, data["series"], renderer)
    chart = explorer.substitute(
        options=options, graphs=graphs, tabs=tabs("chart", recipes[0]["code"])
    )
    if key == "transforms" or key in lab.CHAPTERS:
        chart = chart.replace(
            '<div id="plots">',
            '<section id="transform-controls" aria-label="Example parameters" hidden></section>\n    <div id="plots">',
        )
    if key == "smoothing":
        chart = chart.replace(
            '<div id="plots">',
            """
    <div id="adjust" class="tf-slider" hidden>
      <label for="strength"></label><output for="strength"></output>
      <input id="strength" type="range" class="tf-range" min="0" step="1">
      <div class="tf-slider-labels"><span style="left:0"></span><span style="left:100%"></span></div>
    </div>
    <div id="plots">""",
        )
    # Keep the other programs inert until their recipe is selected.
    for i, recipe in enumerate(recipes[1:], start=1):
        chart += program_template(i, recipe)
    intro, end, rest = EXAMPLE.sub(inline, source).partition("</p>")
    if not end or '<p class="intro">' not in intro:
        raise ValueError(f"{key} requires an introductory paragraph")
    if key == "catch22":
        return intro + end + rest.replace("<!-- gannet-explorer -->", chart)
    return intro + end + "\n" + chart + rest


def navigation(chapters, current):
    group = None
    links = []
    for key, item in chapters.items():
        if item["group"] != group:
            group = item["group"]
            links.append(f"<strong>{escape(group)}</strong>")
        active = ' aria-current="page"' if current == key else ""
        links.append(
            f'<a class="tf-item" href="{key}.html"{active}><span>{escape(item["label"])}</span></a>'
        )
    return "\n".join(links)


def print_chapter(key, source):
    source = source.replace('id="', f'id="{key}-').replace('href="#', f'href="#{key}-')
    source = re.sub(
        r'href="\./(\w+)\.html(#([^"]+))?"',
        lambda m: f'href="#{m[1]}' + ("-" + m[3] if m[3] else "") + '"',
        source,
    )
    return f'<section id="{key}">{source}</section>'


def build():
    with tempfile.TemporaryDirectory() as tmp:
        renderer = Path(tmp) / "graphs"
        subprocess.run(
            ["rustc", "--edition=2024", ROOT / "graphs.rs", "-o", renderer], check=True
        )
        highlighter = Path(tmp) / "code"
        subprocess.run(
            ["rustc", "--edition=2024", ROOT / "code.rs", "-o", highlighter], check=True
        )
        build_pages(renderer, highlighter)


def build_pages(renderer, highlighter):
    chapters = json.loads((ROOT / "chapters.json").read_text())
    keys = list(chapters)
    page = Template((ROOT / "page.html").read_text())
    explorer = Template((ROOT / "explorer.html").read_text())
    shutil.copytree(ROOT / "ucr", OUTPUT / "ucr", dirs_exist_ok=True)
    assets = OUTPUT / "theme"
    shutil.copytree(
        ROOT / "theme",
        assets,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".DS_Store"),
    )
    data = json.loads(
        (assets / "examples.js")
        .read_text()
        .split("const guideExamples = ", 1)[1]
        .rstrip(";\n")
    )
    variants = json.loads((ROOT / "variants.json").read_text())
    styles = "\n".join(
        f'<link rel="stylesheet" href="theme/{name}.css">' for name in STYLES
    )
    (OUTPUT / "src").mkdir(exist_ok=True)
    (OUTPUT / ".nojekyll").touch()
    index = []
    printable = []
    for i, (key, meta) in enumerate(chapters.items()):
        source = read_chapter(key, data["inline"].get(key, {}))
        (OUTPUT / "src" / f"{key}.html").write_text(
            f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{escape(meta["label"])}</title>\n'
            + source
            + "</html>\n"
        )
        printable.append(print_chapter(key, source))
        headings = list(HEADING.finditer(source))
        title = text(headings[0][3])
        outline = []
        for j, h in enumerate(headings):
            name = text(h[3])
            if j:
                outline.append(
                    f'<a href="#{h[2]}" class="level-{h[1]}">{escape(name)}</a>'
                )
            end = headings[j + 1].start() if j + 1 < len(headings) else len(source)
            keywords = text(source[h.end() : end])
            if not j:
                keywords += " " + " ".join(
                    r["label"] for r in data["pages"].get(key, [])
                )
            index.append([f"{key}.html#{h[2]}", meta["label"], name, keywords])
        pager = []
        for pos, rel in [(i - 1, "prev"), (i + 1, "next")]:
            if 0 <= pos < len(keys):
                target = keys[pos]
                label = escape(chapters[target]["label"])
                pager.append(
                    f'<a rel="{rel}" href="{target}.html">{"← " if rel=="prev" else ""}{label}{" →" if rel=="next" else ""}</a>'
                )
        write_catalog(key, data, variants, renderer, highlighter)
        html = page.substitute(
            key=key,
            title=escape(title),
            group=escape(meta["group"]),
            label=escape(meta["label"]),
            styles=styles,
            scripts="\n".join(
                f'<script defer src="{path}"></script>' for path in script_paths(key)
            ),
            sidebar=navigation(chapters, key),
            body=code_blocks(
                interactive(key, source, data, explorer, renderer), highlighter
            ),
            outline=("<strong>On this page</strong>\n" + "\n".join(outline))
            if outline
            else "",
            pager="".join(pager),
        )
        (OUTPUT / f"{key}.html").write_text(html)
    shutil.copyfile(OUTPUT / "introduction.html", OUTPUT / "index.html")
    (assets / "search.js").write_text(
        "const guideIndex = " + json.dumps(index, ensure_ascii=False) + ";\n"
    )
    (
        OUTPUT / "print.html"
    ).write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Gannet guide</title>{styles}<body class="print"><button onclick="window.print()">Print guide</button>
<main>{"".join(printable)}</main></body></html>""")
    (
        OUTPUT / "404.html"
    ).write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Page not found · Gannet</title><h1>Page not found</h1><a href="/">Open the Gannet guide</a></html>""")
    print(f"Built {len(keys)} chapters and indexed {len(index)} sections.")


if __name__ == "__main__":
    build()
