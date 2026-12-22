"""Helpers shared by the report chapters: block list, labels for figures/tables/equations, citations."""
import os
import re


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results")


class Doc:
    def __init__(self, refs):
        self.blocks, self.refs = [], refs
        self.labels = {"F": [], "T": [], "E": []}

    # ------------------------------------------------------------ blocks
    def chapter(self, t):
        self.blocks.append({"type": "chapter", "text": t})

    def h2(self, t):
        self.blocks.append({"type": "h2", "text": t})

    def h3(self, t):
        self.blocks.append({"type": "h3", "text": t})

    def p(self, *parts):
        self.blocks.append({"type": "p", "text": " ".join(parts)})

    def bullets(self, items):
        self.blocks.append({"type": "bullets", "items": list(items)})

    def numbered(self, items, instance=1):
        self.blocks.append({"type": "numbered", "items": list(items), "instance": instance})

    def eq(self, text, key):
        self.labels["E"].append(key)
        self.blocks.append({"type": "eq", "text": text})

    def fig(self, path, caption, key, width=600, short=None):
        """path relative to the repository root, e.g. results/figures/d7_overview.png"""
        self.labels["F"].append(key)
        if path.endswith(".gif"):
            caption += " [First frame of an animation; the full animation is in the online repository.]"
        self.blocks.append({"type": "fig", "path": "../../" + path, "caption": caption,
                            "width": width, "short": short or caption.split(". ")[0]})

    def table(self, rows, caption, key, widths=None):
        self.labels["T"].append(key)
        b = {"type": "table", "rows": [[str(c) for c in r] for r in rows], "caption": caption}
        if widths:
            b["widths"] = widths
        self.blocks.append(b)

    def code(self, lines):
        self.blocks.append({"type": "code", "lines": lines})

    # ------------------------------------------------------------ resolution
    def resolve(self):
        num = {k: {key: i + 1 for i, key in enumerate(v)} for k, v in self.labels.items()}
        order = []

        def cite(m):
            keys = [k.strip() for k in m.group(1).split(",")]
            nums = []
            for k in keys:
                if k not in self.refs:
                    raise KeyError(k)
                if k not in order:
                    order.append(k)
                nums.append(order.index(k) + 1)
            return "[" + ", ".join(str(n) for n in sorted(nums)) + "]"

        def sub(t):
            t = re.sub(r"\{R:([^}]+)\}", cite, t)
            t = re.sub(r"\{F:(\w+)\}", lambda m: f"Figure {num['F'][m.group(1)]}", t)
            t = re.sub(r"\{T:(\w+)\}", lambda m: f"Table {num['T'][m.group(1)]}", t)
            t = re.sub(r"\{E:(\w+)\}", lambda m: f"({num['E'][m.group(1)]})", t)
            assert "{" not in t or "{R:" not in t, t[:80]
            # a reference written as "Figure {F:x}" would read "Figure Figure 3"
            t = re.sub(r"\b(Figure|Table)s (?:Figure|Table) (\d+) and (?:Figure|Table) (\d+)", r"\1s \2 and \3", t)
            t = re.sub(r"\b(Figure|Table) (?:Figure|Table) (\d+)", r"\1 \2", t)
            return t

        for b in self.blocks:
            for fld in ("text", "caption", "short"):
                if isinstance(b.get(fld), str):
                    b[fld] = sub(b[fld])
            if b.get("items"):
                b["items"] = [sub(x) for x in b["items"]]
            if b.get("rows"):
                b["rows"] = [[sub(c) for c in r] for r in b["rows"]]
        return [self.refs[k] for k in order]


