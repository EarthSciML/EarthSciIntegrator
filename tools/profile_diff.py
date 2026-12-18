#!/usr/bin/env python3
"""Print the differences in counts between two run profiles (spec/profile.md §5).

usage: profile_diff.py <a.json> <b.json>

Each report is the JSON file a runtime writes (Rust `ESI_PROFILE_JSON`,
`profile::write_json`; Julia `profile_write_json`). Every count of every row
is compared by section, layout and path (or document and place), and field.
Times are omitted. Rows only one report has are listed. The exit status is 1 when a
count differs and 0 when none does.
"""

import json
import sys

ROW_KEYS = {
    "nodes": ("path",),
    "leaves": ("path",),
    "solves": ("path",),
    "subcycles": ("path",),
    "documents": ("document", "at"),
}


def counts(report, default_layout=""):
    """Every count of the report: {(section, row key): {field: count}}."""
    out = {}
    run = report.get("run", {})
    out[("run", "", ())] = {k: v for k, v in run.items() if k in ("runs", "macro_steps")}
    for section, keys in ROW_KEYS.items():
        for row in report.get(section, []):
            key = tuple(row[k] for k in keys)
            layout = row.get("layout", default_layout) if keys == ("path",) else ""
            fields = {}
            for field, value in row.items():
                if field in keys or field in ("seconds", "self_seconds", "kind", "layout"):
                    continue
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, list)):
                    fields[field] = value
            out[(section, layout, key)] = fields
    return out


def differences(a, b):
    """The lines describing every difference in counts between a and b."""
    nodes_a, nodes_b = (r.get("nodes", []) for r in (a, b))
    layouts_a, layouts_b = (
        {row["layout"] for row in nodes if "layout" in row} for nodes in (nodes_a, nodes_b)
    )

    # A legacy profile can use the other report's sole layout when their trees match.
    def tree(nodes):
        return [(row["path"], row.get("kind")) for row in nodes]

    same_tree = tree(nodes_a) == tree(nodes_b)
    ca = counts(a, next(iter(layouts_b)) if same_tree and len(layouts_b) == 1 else "")
    cb = counts(b, next(iter(layouts_a)) if same_tree and len(layouts_a) == 1 else "")
    show_layouts = (
        len({layout for section, layout, _ in ca.keys() | cb.keys() if section == "nodes"}) > 1
    )
    lines = []
    for key in sorted(
        set(ca) | set(cb),
        key=lambda k: (list(ROW_KEYS).index(k[0]) if k[0] in ROW_KEYS else -1, k[1:]),
    ):
        section, layout, fields = key
        name = " @ ".join(fields)
        if show_layouts and layout:
            name += f" [layout {layout[:12]}]"
        if key not in cb:
            lines.append(f"{section} {name}: only in the first report")
            continue
        if key not in ca:
            lines.append(f"{section} {name}: only in the second report")
            continue
        fa, fb = ca[key], cb[key]
        for field in sorted(set(fa) | set(fb)):
            va, vb = fa.get(field), fb.get(field)
            if va == vb:
                continue
            if isinstance(va, list) and isinstance(vb, list) and len(va) == len(vb):
                diff = [i + 1 for i in range(len(va)) if va[i] != vb[i]]
                shown = ", ".join(f"group {i}: {va[i - 1]} vs {vb[i - 1]}" for i in diff[:8])
                more = f" and {len(diff) - 8} more" if len(diff) > 8 else ""
                lines.append(
                    f"{section} {name}: {field} differs in {len(diff)} groups ({shown}{more})"
                )
            else:
                lines.append(f"{section} {name}: {field} {va} vs {vb}")
    return lines


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    with open(argv[1]) as f:
        a = json.load(f)
    with open(argv[2]) as f:
        b = json.load(f)
    print(f"first:  {argv[1]} ({a.get('runtime')})")
    print(f"second: {argv[2]} ({b.get('runtime')})")
    lines = differences(a, b)
    for line in lines:
        print(line)
    print(f"{len(lines)} differences in counts" if lines else "the counts are the same")
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
