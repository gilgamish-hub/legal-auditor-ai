"""Downloadable audit report: a CSV of the clauses and a PDF that leads with findings."""

import io
from datetime import date

import pandas as pd

from src.inference.coverage import describe_basis
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

# Status palette: risk is a state, not a series. Every colour is paired with its
# own word in the table, so the level never depends on colour alone.
RISK_COLORS = {
    "High": colors.HexColor("#d03b3b"),
    "Medium": colors.HexColor("#fab219"),
    "Low": colors.HexColor("#0ca30c"),
}
INK = colors.HexColor("#0b0b0b")
MUTED = colors.HexColor("#898781")
HAIRLINE = colors.HexColor("#d8d7d2")

RISK_ORDER = ["High", "Medium", "Low"]


def results_dataframe(results):
    """One row per clause, in document order."""
    return pd.DataFrame([
        {
            "clause_no": i + 1,
            "category": r["category"],
            "risk": r["risk"],
            "confidence": round(r["confidence"], 4),
            "start": r.get("start"),
            "end": r.get("end"),
            "second_guess": r["alternatives"][1]["category"] if len(r.get("alternatives", [])) > 1 else "",
            "risk_signals": "; ".join(name for name, _, _ in r.get("risk_reasons", [])),
            "key_words": ", ".join(r.get("keywords", [])),
            "clause": r["clause"],
        }
        for i, r in enumerate(results)
    ])


def results_csv(results):
    return results_dataframe(results).to_csv(index=False).encode("utf-8")


def _styles():
    base = getSampleStyleSheet()

    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontSize=20, spaceAfter=4, textColor=INK),
        "sub": ParagraphStyle("s", parent=base["Normal"], fontSize=9, textColor=MUTED, spaceAfter=14),
        "h2": ParagraphStyle("h", parent=base["Heading2"], fontSize=12, spaceBefore=14,
                             spaceAfter=6, textColor=INK),
        "body": ParagraphStyle("b", parent=base["Normal"], fontSize=9, leading=13, alignment=TA_LEFT),
        "cell": ParagraphStyle("c", parent=base["Normal"], fontSize=8, leading=11),
        "note": ParagraphStyle("n", parent=base["Normal"], fontSize=8, leading=11, textColor=MUTED),
    }


def _table(rows, widths, align_right=()):
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")

    style = [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, 0), MUTED),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, HAIRLINE),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, HAIRLINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]
    for col in align_right:
        style.append(("ALIGN", (col, 0), (col, -1), "RIGHT"))

    table.setStyle(TableStyle(style))
    return table


def _escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_pdf(results, coverage=None, contract_type=None):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
        title="Contract audit report",
    )
    style = _styles()
    story = []

    counts = {level: sum(1 for r in results if r["risk"] == level) for level in RISK_ORDER}
    recognised = {r["category"] for r in results if r["category"] != "Other"}

    story.append(Paragraph("Contract audit report", style["title"]))
    story.append(Paragraph(
        "{} &middot; {} clauses &middot; {} clause types found &middot; generated {:%d %B %Y}".format(
            contract_type or "Contract type not identified",
            len(results), len(recognised), date.today(),
        ),
        style["sub"],
    ))

    # ---- Risk summary
    story.append(Paragraph("Risk levels", style["h2"]))
    story.append(_table(
        [["Level", "Clauses", "Share"]] + [
            [level, str(counts[level]),
             "{:.0%}".format(counts[level] / len(results)) if results else "0%"]
            for level in RISK_ORDER
        ],
        widths=[60 * mm, 25 * mm, 25 * mm], align_right=(1, 2),
    ))
    story.append(Paragraph(
        "Risk levels come from hand-written rules over the clause text and the model's "
        "confidence. They are a reading aid, not legal advice.", style["note"]))

    # ---- Coverage findings
    if coverage:
        story.append(Paragraph("Clause types usually present but not found", style["h2"]))
        story.append(Paragraph(
            "Compared with {} in CUAD. Expected-coverage score {:.0%}.".format(
                describe_basis(coverage["basis"], coverage["n_contracts"]),
                coverage["coverage_score"]),
            style["body"]))
        story.append(Spacer(1, 6))

        if coverage["missing"]:
            rows = [["Clause type", "Usually in", "Severity", "Note"]]
            for m in coverage["missing"]:
                note = ""
                if m.get("weak_detector") and m.get("detection_recall") is not None:
                    note = ("The model finds this type in only {:.0%} of contracts that "
                            "have it, so check this one by hand.").format(m["detection_recall"])
                rows.append([m["type"], "{:.0%}".format(m["base_rate"]), m["severity"],
                             Paragraph(note, style["cell"])])

            story.append(_table(rows, widths=[48 * mm, 20 * mm, 20 * mm, 76 * mm], align_right=(1,)))
        else:
            story.append(Paragraph(
                "None: every clause type that is usual here was found.", style["body"]))

        if coverage["unconfirmed"]:
            story.append(Paragraph(
                "Possibly present, below the confidence threshold", style["h2"]))
            story.append(_table(
                [["Clause type", "Usually in", "Best confidence"]] + [
                    [u["type"], "{:.0%}".format(u["base_rate"]), "{:.0%}".format(u["confidence"])]
                    for u in coverage["unconfirmed"]
                ],
                widths=[48 * mm, 25 * mm, 30 * mm], align_right=(1, 2),
            ))

        if coverage["present"]:
            story.append(Paragraph("Clause types found", style["h2"]))
            story.append(_table(
                [["Clause type", "Clauses", "Best confidence"]] + [
                    [p["type"], str(p["n_clauses"]), "{:.0%}".format(p["confidence"])]
                    for p in coverage["present"]
                ],
                widths=[48 * mm, 25 * mm, 30 * mm], align_right=(1, 2),
            ))

    # ---- Clause by clause
    story.append(PageBreak())
    story.append(Paragraph("Clause by clause", style["h2"]))

    for i, r in enumerate(results, start=1):
        colour = RISK_COLORS.get(r["risk"], MUTED)
        heading = '<b>{}. {}</b> &middot; <font color="{}">{} risk</font> &middot; <font color="#898781">confidence {:.0%}</font>'.format(
            i, _escape(r["category"]), colour.hexval().replace("0x", "#")[:7],
            r["risk"], r["confidence"],
        )

        block = [
            Paragraph(heading, style["body"]),
            Spacer(1, 2),
            Paragraph(_escape(r["clause"]), style["cell"]),
        ]

        if r.get("keywords"):
            block.append(Paragraph("Key words: " + _escape(", ".join(r["keywords"])), style["note"]))

        story.append(KeepTogether(block))
        story.append(Spacer(1, 9))

    doc.build(story)
    buffer.seek(0)
    return buffer
