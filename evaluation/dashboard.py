from collections.abc import Iterable
from html import escape

from evaluation.metrics import mean

GOOD = 0.92
POOR = 0.85


def labels(k: int) -> dict[str, str]:
    return {
        "recall": f"Retrieval recall@{k}",
        "faithfulness": "Faithfulness",
        "correctness": "Answer correctness",
        "relevancy": "Answer relevancy",
        "precision": f"Retrieval precision@{k}",
    }


def summarize(
    rows: list[dict], metrics: Iterable[str]
) -> dict[str, tuple[float | None, int]]:
    """Return (average, number of scored questions) for each metric."""
    summary = {}
    for metric in metrics:
        scores = [row["scores"].get(metric) for row in rows]
        summary[metric] = (mean(scores), sum(score is not None for score in scores))
    return summary


def percent(score: float | None) -> str:
    return "N/A" if score is None else f"{score:.0%}"


def grade(score: float | None) -> str:
    if score is None:
        return ""
    # Grade the rounded value so the colour matches the number on screen.
    score = round(score, 2)
    return "good" if score >= GOOD else "poor" if score < POOR else ""


def render(rows: list[dict], k: int, subtitle: str) -> str:
    names = labels(k)
    cards = []
    for metric, (score, count) in summarize(rows, names).items():
        note = f"{count} of {len(rows)} questions"
        if metric == "precision":
            ceiling = mean(row.get("max_precision") for row in rows)
            note += f" | best possible {percent(ceiling)}"
        cards.append(
            f'<div><div class="label">{names[metric]}</div>'
            f'<div class="score {grade(score)}">{percent(score)}</div>'
            f'<div class="note">{note}</div></div>'
        )

    header = "".join(f"<th>{name}</th>" for name in names.values())
    body = []
    for row in rows:
        cells = "".join(
            f'<td class="{grade(row["scores"].get(metric))}">'
            f"{percent(row['scores'].get(metric))}</td>"
            for metric in names
        )
        detail = [
            ("Question", row["query"]),
            ("Expected answer", row["ground_truth"]),
            ("Pipeline answer", row.get("answer")),
            ("Expected sources", ", ".join(row["expected"]) or "none"),
            ("Retrieved sources", ", ".join(row.get("retrieved", []))),
            ("Errors", "; ".join(row["errors"])),
        ]
        details = "".join(
            f"<p><b>{title}:</b> {escape(text)}</p>" for title, text in detail if text
        )
        flag = " (!)" if row["errors"] else ""
        body.append(
            f"<tr><td><details><summary>{escape(row['id'])}{flag}</summary>"
            f"{details}</details></td>{cells}</tr>"
        )

    failed = sum(bool(row["errors"]) for row in rows)
    warning = (
        f'<p class="poor">{failed} question(s) had errors and are missing some scores.</p>'
        if failed
        else ""
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evaluation dashboard</title>
<style>
body {{ background:#000; color:#eee; font:16px -apple-system, "Segoe UI", sans-serif; margin:24px; }}
section {{ border:1px solid #333; border-radius:16px; padding:24px 32px; margin-bottom:24px; }}
h1 {{ font-size:28px; margin:0 0 4px; }}
.cards {{ display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:28px; margin-top:28px; }}
.label {{ color:#ccc; font-size:20px; }}
.score {{ font-size:46px; font-weight:700; margin:12px 0 4px; }}
.note {{ color:#777; font-size:13px; }}
.good {{ color:#00c853; }}
.poor {{ color:#ff6500; }}
table {{ width:100%; border-collapse:collapse; }}
th, td {{ text-align:left; padding:10px 8px; border-bottom:1px solid #222; vertical-align:top; }}
summary {{ cursor:pointer; }}
details p {{ max-width:520px; font-size:14px; }}
section {{ overflow-x:auto; }}
@media (max-width:600px) {{ .cards {{ grid-template-columns:1fr; }} body {{ margin:8px; }} }}
</style>
</head>
<body>
<section>
<h1>Evaluation dashboard</h1>
<div class="note">{escape(subtitle)}</div>
{warning}
<div class="cards">{"".join(cards)}</div>
<p class="note">Macro averages over scored questions; missing scores are not zero.
Retrieval uses source-document labels, not chunk-level relevance.
Questions with no documented source are excluded from retrieval averages.
Ragas answer relevancy may penalize correct abstentions.
Colours are display bands, not pass/fail criteria: green &ge;92%, orange &lt;85%.</p>
</section>
<section>
<table><tr><th>Question</th>{header}</tr>{"".join(body)}</table>
</section>
</body>
</html>
"""
