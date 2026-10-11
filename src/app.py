import html
import json
import os
import sys

# Make "src" importable when the app is started with: streamlit run src/app.py
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pymupdf
import streamlit as st

from src.utils.config import MAX_DOCUMENT_CHARS, MAX_PDF_PAGES
from src.inference.coverage import (
    audit_coverage, contract_types, describe_basis, detection_recall,
    guess_contract_type, load_base_rates,
)
from src.inference.predict import (
    OTHER_LABEL, abstain_threshold, audit_document, explain_clause, load_model,
)
from src.report import build_pdf, results_csv, results_dataframe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_PATH = os.path.join(ROOT, "data", "sample_contract.txt")

RISK_ORDER = ["High", "Medium", "Low"]
AUTO_DETECT = "Detect from the document"

st.set_page_config(page_title="Legal Auditor AI", page_icon="⚖️", layout="wide")

# =============================
# Styling
# =============================
# Risk is a state, not a series, so it uses a fixed status palette and every
# colour is paired with its own word. Tints are mixed into whatever background
# the Streamlit theme supplies, so nothing is hardcoded light or dark.
st.markdown("""
<style>
  :root {
    --risk-high: #d03b3b;
    --risk-medium: #fab219;
    --risk-low: #0ca30c;
    --hairline: color-mix(in srgb, currentColor 14%, transparent);
    --muted: color-mix(in srgb, currentColor 62%, transparent);
  }

  .tile {
    border: 1px solid var(--hairline);
    border-radius: 10px;
    padding: 14px 16px;
    height: 100%;
  }
  .tile .label {
    font-size: 0.78rem;
    color: var(--muted);
    margin-bottom: 2px;
  }
  .tile .value { font-size: 1.6rem; font-weight: 600; line-height: 1.15; }
  .tile .hero { font-size: 3rem; font-weight: 600; line-height: 1; }
  .tile .foot { font-size: 0.74rem; color: var(--muted); margin-top: 4px; }

  /* Risk meter: one stacked bar, 2px surface gaps between segments */
  .meter { display: flex; gap: 2px; height: 10px; margin: 10px 0 8px; }
  .meter span { border-radius: 2px; }
  .meter span:first-child { border-radius: 4px 2px 2px 4px; }
  .meter span:last-child { border-radius: 2px 4px 4px 2px; }

  .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.78rem; color: var(--muted); }
  .legend .dot {
    display: inline-block; width: 8px; height: 8px;
    border-radius: 50%; margin-right: 5px;
  }

  /* Clause cards in the reader */
  .clause {
    border-left: 3px solid var(--hairline);
    border-radius: 0 8px 8px 0;
    padding: 9px 12px;
    margin-bottom: 2px;
    font-size: 0.9rem;
    line-height: 1.5;
  }
  .clause .meta {
    font-size: 0.72rem;
    color: var(--muted);
    margin-bottom: 3px;
    letter-spacing: 0.01em;
  }
  .clause.high   { border-left-color: var(--risk-high);   background: color-mix(in srgb, var(--risk-high) 7%, transparent); }
  .clause.medium { border-left-color: var(--risk-medium); background: color-mix(in srgb, var(--risk-medium) 8%, transparent); }
  .clause.low    { border-left-color: var(--risk-low);    background: color-mix(in srgb, var(--risk-low) 6%, transparent); }
  .clause.other  { opacity: 0.55; font-size: 0.84rem; }
  .clause.picked { box-shadow: 0 0 0 2px color-mix(in srgb, currentColor 22%, transparent); }

  .clause mark {
    background: color-mix(in srgb, var(--risk-medium) 32%, transparent);
    color: inherit;
    padding: 0 2px;
    border-radius: 3px;
  }

  /* Finding cards */
  .finding {
    border: 1px solid var(--hairline);
    border-left: 3px solid var(--hairline);
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    margin-bottom: 8px;
  }
  .finding.high   { border-left-color: var(--risk-high); }
  .finding.medium { border-left-color: var(--risk-medium); }
  .finding.low    { border-left-color: var(--risk-low); }
  .finding .name { font-weight: 600; font-size: 0.95rem; }
  .finding .why { font-size: 0.8rem; color: var(--muted); margin-top: 2px; }

  /* Horizontal bars for the model's alternatives */
  .alt { font-size: 0.8rem; margin-bottom: 7px; }
  .alt .track { height: 4px; border-radius: 2px; background: var(--hairline); margin-top: 3px; }
  .alt .fill { height: 4px; border-radius: 2px; background: currentColor; opacity: 0.55; }
  .alt.top .fill { opacity: 1; }

  .signal { font-size: 0.82rem; margin-bottom: 4px; }
  .signal .pts { color: var(--muted); font-size: 0.74rem; }

  div[data-testid="stVerticalBlockBorderWrapper"] { scroll-behavior: smooth; }
</style>
""", unsafe_allow_html=True)

RISK_HEX = {"High": "#d03b3b", "Medium": "#fab219", "Low": "#0ca30c"}


# =============================
# Cached work
# =============================
@st.cache_resource(show_spinner=False)
def warm_up():
    """Load the model once per process.

    `src.inference.predict` imports without touching torch or the weights, so the
    interface is drawn first and this is paid when there is something to classify.
    """
    load_model()
    return True


@st.cache_data(show_spinner=False)
def run_audit(text):
    """One batched pass over the document. Filters never re-run the model."""
    return audit_document(text)


@st.cache_data(show_spinner=False)
def explain(clause):
    """Key words for one clause: one model pass per word, so only on demand."""
    return explain_clause(clause)


@st.cache_data(show_spinner=False)
def read_pdf(file_bytes):
    """Text from a PDF, capped so one large upload cannot exhaust the container."""
    with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
        total_pages = pdf.page_count
        pages = [pdf[i].get_text() for i in range(min(total_pages, MAX_PDF_PAGES))]

    text = "\n".join(pages)

    return text[:MAX_DOCUMENT_CHARS], total_pages, len(text) > MAX_DOCUMENT_CHARS


@st.cache_data(show_spinner=False)
def detection_summary():
    """The measured quality of the "missing clause" finding, for the caption."""
    path = os.path.join(ROOT, "results", "coverage_detection_metrics.json")
    if not os.path.exists(path):
        return None

    with open(path, encoding="utf-8") as f:
        metrics = json.load(f)

    runs = metrics["sweep"]
    return min(runs, key=lambda r: abs(r["threshold"] - metrics["min_confidence"]))


# =============================
# Pieces
# =============================
def tile(label, value, foot="", hero=False):
    return (
        '<div class="tile">'
        f'<div class="label">{html.escape(label)}</div>'
        f'<div class="{"hero" if hero else "value"}">{value}</div>'
        f'<div class="foot">{foot}</div>'
        '</div>'
    )


def risk_meter(counts, total):
    if not total:
        return ""

    segments = "".join(
        f'<span style="flex:{counts[level]};background:{RISK_HEX[level]}"></span>'
        for level in RISK_ORDER if counts[level]
    )
    legend = "".join(
        f'<span><span class="dot" style="background:{RISK_HEX[level]}"></span>'
        f'{level} risk &nbsp;<b>{counts[level]}</b></span>'
        for level in RISK_ORDER
    )

    return f'<div class="meter">{segments}</div><div class="legend">{legend}</div>'


PUNCTUATION = ".,;:()\"'"


def highlight(text, words):
    """Wrap key words in <mark>, word by word so a tag never lands inside another."""
    wanted = {word.strip(PUNCTUATION).lower() for word in words}

    if not wanted:
        return html.escape(text)

    return " ".join(
        f"<mark>{html.escape(word)}</mark>"
        if word.strip(PUNCTUATION).lower() in wanted else html.escape(word)
        for word in text.split()
    )


def clause_card(row, index, picked, keywords=()):
    risk_class = "other" if row["category"] == OTHER_LABEL else row["risk"].lower()
    body = highlight(row["clause"], keywords) if keywords else html.escape(row["clause"])

    review = ' &middot; <b>needs review</b>' if row.get("needs_review") else ""

    if row["category"] == OTHER_LABEL:
        meta = f'{index}. Not one of the clause types &middot; {row["confidence"]:.0%}{review}'
    else:
        meta = (f'{index}. <b>{html.escape(row["category"])}</b> &middot; '
                f'{row["risk"]} risk &middot; {row["confidence"]:.0%} confidence{review}')

    return (
        f'<div class="clause {risk_class}{" picked" if picked else ""}">'
        f'<div class="meta">{meta}</div>{body}</div>'
    )


def finding_card(row, kind):
    severity = row["severity"].lower()
    rate = f'{row["base_rate"]:.0%} of {kind}'

    if "confidence" in row:
        why = (f'Possibly present: the best match reached only {row["confidence"]:.0%} '
               f'confidence, below the threshold. Appears in {rate}.')
    elif row.get("weak_detector") and row.get("detection_recall") is not None:
        why = (f'Appears in {rate}. The model finds this type in only '
               f'{row["detection_recall"]:.0%} of held-out contracts that contain it, '
               f'so this finding is the least reliable kind - check by hand.')
    else:
        why = f'Appears in {rate}, and nothing in this document matched it.'

    return (
        f'<div class="finding {severity}">'
        f'<div class="name">{html.escape(row["type"])}'
        f'<span class="why"> &nbsp;{row["severity"]} severity</span></div>'
        f'<div class="why">{why}</div></div>'
    )


def alternatives_block(alternatives):
    rows = "".join(
        f'<div class="alt{" top" if i == 0 else ""}">'
        f'{html.escape(alt["category"])} &nbsp;<b>{alt["confidence"]:.0%}</b>'
        f'<div class="track"><div class="fill" style="width:{max(alt["confidence"] * 100, 1):.1f}%"></div></div>'
        f'</div>'
        for i, alt in enumerate(alternatives)
    )
    return rows


# =============================
# Input
# =============================
st.markdown("## ⚖️ Legal Auditor AI")
st.caption("Clause classification with LegalBERT, and the clause types a contract is missing, "
           "measured against 510 lawyer-annotated contracts.")

with st.sidebar:
    st.subheader("Document")
    mode = st.radio("Source", ["Sample contract", "Paste text", "Upload PDF"], label_visibility="collapsed")

    text = ""
    if mode == "Sample contract":
        with open(SAMPLE_PATH, encoding="utf-8") as f:
            text = f.read()
        st.caption("An endorsement agreement from the CUAD test set, never seen in training.")

    elif mode == "Paste text":
        text = st.text_area("Contract text", height=220, label_visibility="collapsed")
        if len(text) > MAX_DOCUMENT_CHARS:
            st.warning(f"Only the first {MAX_DOCUMENT_CHARS:,} characters will be analysed.")
            text = text[:MAX_DOCUMENT_CHARS]

    else:
        uploaded = st.file_uploader("PDF", type=["pdf"], label_visibility="collapsed")
        if uploaded is not None:
            text, total_pages, truncated = read_pdf(uploaded.read())

            if total_pages > MAX_PDF_PAGES:
                st.warning(f"{total_pages} pages; only the first {MAX_PDF_PAGES} were read.")
            elif truncated:
                st.warning(f"Only the first {MAX_DOCUMENT_CHARS:,} characters were read.")

            st.caption(f"{len(text.split()):,} words from "
                       f"{min(total_pages, MAX_PDF_PAGES)} of {total_pages} pages.")

            if not text.strip():
                st.error("No text found. This looks like a scanned PDF; there is no OCR.")

    st.subheader("Compare against")
    choice = st.selectbox("Contract type", [AUTO_DETECT] + contract_types())
    st.caption("Clause types that are usual differ by contract type. Development agreements "
               "carry IP Ownership far more often than sponsorships do.")

    analyse = st.button("Analyse document", type="primary", width="stretch",
                        disabled=not text.strip())

if analyse:
    st.session_state.text = text
    st.session_state.picked = None

document = st.session_state.get("text", "")

if not document:
    with st.expander("How the missing-clause finding works", expanded=True):
        base = load_base_rates()
        st.markdown(
            f"""
Every clause is classified into one of **{len(base['clause_types'])} clause types** or *Other*.
The app then asks the opposite question: **which clause types should be here and are not?**

"Should" is measured, not assumed. Across the **{base['n_contracts']} CUAD contracts**,
Governing Law appears in **{base['overall']['Governing Law']:.0%}**, Term and Renewal in
**{base['overall']['Term and Renewal']:.0%}** and Limitation of Liability in
**{base['overall']['Limitation of Liability']:.0%}**. A contract missing one of those is unusual,
and that is a finding a per-clause label cannot express.

Pick a document in the sidebar and press **Analyse document**.
            """
        )
    st.stop()

with st.spinner("Loading the model (the first run downloads 440 MB)..."):
    warm_up()

with st.spinner("Classifying clauses..."):
    results = run_audit(document)

if not results:
    st.warning("No clauses found. The document may be a scanned PDF with no text layer.")
    st.stop()

contract_type = guess_contract_type(document) if choice == AUTO_DETECT else choice
coverage = audit_coverage(results, contract_type)

# =============================
# Summary
# =============================
counts = {level: sum(1 for r in results if r["risk"] == level) for level in RISK_ORDER}
recognised = sorted({r["category"] for r in results if r["category"] != OTHER_LABEL})

left, right = st.columns([1, 2.1], gap="medium")

with left:
    basis = describe_basis(coverage["basis"], coverage["n_contracts"])
    st.markdown(
        tile("Expected clause coverage", f"{coverage['coverage_score']:.0%}",
             f"vs {basis} &middot; {coverage['n_expected']} clause types usually present",
             hero=True),
        unsafe_allow_html=True,
    )

with right:
    n_recognised_clauses = sum(1 for r in results if r["category"] != OTHER_LABEL)
    n_needs_review = sum(1 for r in results if r.get("needs_review"))

    cols = st.columns(3, gap="small")
    cols[0].markdown(tile("Clauses", f"{len(results)}",
                          f"{n_recognised_clauses} matched a clause type"),
                     unsafe_allow_html=True)
    cols[1].markdown(tile("Clause types found", f"{len(recognised)}",
                          f"of {coverage['n_expected']} usually present"), unsafe_allow_html=True)
    cols[2].markdown(tile("Usually present, not found", f"{len(coverage['missing'])}",
                          f"{len(coverage['unconfirmed'])} unconfirmed &middot; "
                          f"{n_needs_review} clauses need review"), unsafe_allow_html=True)

    st.markdown(risk_meter(counts, len(results)), unsafe_allow_html=True)

st.write("")

reader_tab, findings_tab, table_tab = st.tabs(
    ["Contract", f"Coverage findings ({len(coverage['missing'])})", "All clauses"]
)

# =============================
# Reader: the document on the left, one clause on the right
# =============================
with reader_tab:
    controls = st.columns([1.1, 1.6, 1])
    risk_filter = controls[0].multiselect("Risk", RISK_ORDER, default=RISK_ORDER)
    type_filter = controls[1].multiselect("Clause type", recognised, default=[])
    show_other = controls[2].checkbox("Show text that is not a clause type", value=False)
    only_review = controls[2].checkbox("Only clauses that need review", value=False)

    visible = [
        (i, r) for i, r in enumerate(results)
        if (r["category"] != OTHER_LABEL or show_other)
        and (r["category"] == OTHER_LABEL or r["risk"] in risk_filter)
        and (not type_filter or r["category"] in type_filter)
        and (not only_review or r.get("needs_review"))
    ]

    doc_col, detail_col = st.columns([1.35, 1], gap="medium")

    with doc_col:
        st.caption(f"{len(visible)} of {len(results)} clauses, in document order")

        with st.container(height=620, border=False):
            if not visible:
                st.info("No clauses match these filters.")

            for i, row in visible:
                marker, card = st.columns([0.08, 0.92], gap="small", vertical_alignment="top")

                if marker.button(f"{i + 1}", key=f"pick_{i}", type="tertiary",
                                 help="Open this clause"):
                    st.session_state.picked = i

                card.markdown(
                    clause_card(row, i + 1, picked=st.session_state.get("picked") == i),
                    unsafe_allow_html=True,
                )

    with detail_col:
        picked = st.session_state.get("picked")

        if picked is None:
            st.info("Pick a clause number to see why it was classified that way.")
        else:
            row = results[picked]

            with st.container(border=True):
                if row["category"] == OTHER_LABEL:
                    st.markdown(f"**Clause {picked + 1}** · not one of the clause types")
                else:
                    st.markdown(
                        f'**Clause {picked + 1} · {html.escape(row["category"])}** '
                        f'<span style="color:{RISK_HEX[row["risk"]]}">●</span> {row["risk"]} risk',
                        unsafe_allow_html=True,
                    )

                with st.spinner("Finding the words that decided it..."):
                    keywords = explain(row["clause"]) if row["category"] != OTHER_LABEL else []

                st.markdown(
                    f'<div class="clause {row["risk"].lower()}">{highlight(row["clause"], keywords)}</div>',
                    unsafe_allow_html=True,
                )
                if keywords:
                    st.caption("Highlighted: removing these words drops the predicted type's "
                               "probability the most.")

                if row.get("needs_review"):
                    st.warning(
                        f'Confidence {row["confidence"]:.0%} is below the '
                        f'{abstain_threshold():.0%} threshold, so this label needs a human '
                        f'check. On the held-out contracts, clauses above it are 97% '
                        f'accurate against 88% for every clause answered.',
                        icon="⚠️")

                st.markdown("**The model's three best guesses**")
                st.markdown(alternatives_block(row["alternatives"]), unsafe_allow_html=True)

                if row["risk_reasons"]:
                    st.markdown(f'**Why {row["risk"]} risk**')
                    for name, detail, points in row["risk_reasons"]:
                        st.markdown(
                            f'<div class="signal">{html.escape(name)} '
                            f'<span class="pts">&mdash; {html.escape(detail)} (+{points})</span></div>',
                            unsafe_allow_html=True,
                        )
                    st.caption("Hand-written rules over the clause text and the model's "
                               "confidence, not a learned risk model.")
                else:
                    st.caption("No risk rule fired for this clause.")

# =============================
# Coverage findings
# =============================
with findings_tab:
    detected = detection_summary()
    basis_line = (f"Compared against **{describe_basis(coverage['basis'], coverage['n_contracts'])}** "
                  f"in CUAD. A clause type counts as found when one clause reaches "
                  f"**{coverage['min_confidence']:.0%}** confidence.")
    st.markdown(basis_line)

    if detected:
        st.caption(
            f"This step was measured on {detected['n_contracts']} held-out test contracts: "
            f"precision {detected['micro_precision']:.2f}, recall {detected['micro_recall']:.2f}, "
            f"micro F1 {detected['micro_f1']:.3f} "
            f"(src/eval/coverage_eval.py, results/coverage_detection_report.txt)."
        )

    cols = st.columns(2, gap="medium")

    with cols[0]:
        st.markdown("#### Usually present, not found")
        if coverage["missing"]:
            for row in coverage["missing"]:
                st.markdown(finding_card(row, coverage["basis"]), unsafe_allow_html=True)
        else:
            st.success("Every clause type that is usual for this contract type was found.")

        if coverage["unconfirmed"]:
            st.markdown("#### Possibly present")
            st.caption("Matched, but below the confidence threshold, so absence is not claimed.")
            for row in coverage["unconfirmed"]:
                st.markdown(finding_card(row, coverage["basis"]), unsafe_allow_html=True)

    with cols[1]:
        st.markdown("#### Found in this document")
        recall = detection_recall()
        st.dataframe(
            [
                {
                    "Clause type": p["type"],
                    "Clauses": p["n_clauses"],
                    "Best confidence": p["confidence"],
                    "Usual in this contract type": p["base_rate"],
                    "Detection recall": recall.get(p["type"]),
                }
                for p in coverage["present"]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "Best confidence": st.column_config.NumberColumn(format="percent", width="small"),
                "Usual in this contract type": st.column_config.NumberColumn(format="percent"),
                "Detection recall": st.column_config.NumberColumn(
                    format="%.2f", help="Share of held-out contracts containing this type "
                                        "where the model found it"),
            },
        )

# =============================
# Table view and downloads
# =============================
with table_tab:
    frame = results_dataframe(results)
    st.dataframe(
        frame[["clause_no", "category", "risk", "confidence", "second_guess", "risk_signals", "clause"]],
        hide_index=True,
        width="stretch",
        height=560,
        column_config={
            "clause_no": st.column_config.NumberColumn("#", width="small"),
            "category": "Clause type",
            "risk": st.column_config.TextColumn("Risk", width="small"),
            "confidence": st.column_config.NumberColumn("Confidence", format="%.2f", width="small"),
            "second_guess": "Second guess",
            "risk_signals": "Risk rules that fired",
            "clause": st.column_config.TextColumn("Clause", width="large"),
        },
    )

with st.sidebar:
    st.subheader("Download")
    st.download_button("Report (PDF)", data=build_pdf(results, coverage, contract_type),
                       file_name="contract_audit_report.pdf", mime="application/pdf",
                       width="stretch")
    st.download_button("Clauses (CSV)", data=results_csv(results),
                       file_name="contract_audit_clauses.csv", mime="text/csv",
                       width="stretch")
    st.caption("Risk levels and coverage findings are a reading aid, not legal advice.")
