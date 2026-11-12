"""LaTeX (booktabs) tables for manuscript exports — the twin of ``shared_word``."""

from pathlib import Path

_ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}"}


def latex_escape(text) -> str:
    """Escape LaTeX's special characters in one cell; non-ASCII is left for utf8."""
    return "".join(_ESCAPES.get(ch, ch) for ch in str(text))


def save_latex_table(frame, path, *, caption, label, note=None):
    """Write a labelled DataFrame index and columns as a booktabs ``table``.

    Callers supply display-formatted values, as for ``save_word_table``. A newline in
    a column label splits that header over two rows. The first column is left-aligned,
    the rest right-aligned. Needs ``\\usepackage{booktabs}`` in the preamble.
    """
    display = frame.reset_index()
    headers = [str(c).split("\n") for c in display.columns]
    depth = max(len(h) for h in headers)
    headers = [[""] * (depth - len(h)) + h for h in headers]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{l" + "r" * (len(display.columns) - 1) + "}",
        r"\toprule",
    ]
    for level in range(depth):
        lines.append(" & ".join(latex_escape(h[level]) for h in headers) + r" \\")
    lines.append(r"\midrule")
    for values in display.itertuples(index=False, name=None):
        lines.append(" & ".join(latex_escape(v) for v in values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(rf"\par\smallskip\footnotesize {latex_escape(note)}")
    lines.append(r"\end{table}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
