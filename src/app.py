import html
import os
import sys

# Make "src" importable when the app is started with: streamlit run src/app.py
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from src.inference.predict import audit_document, OTHER_LABEL
import pymupdf
import pandas as pd

st.set_page_config(page_title="Legal Auditing AI", layout="wide")

# =============================
# 🔥 PREMIUM HEADER
# =============================
st.markdown("""
<h1 style='text-align: center;'>⚖️ Legal Auditing AI</h1>
<p style='text-align: center; color: gray;'>
Analyze contracts, detect risks, and understand clauses instantly
</p>
<hr>
""", unsafe_allow_html=True)

# =============================
# 🔹 INPUT MODE
# =============================
SAMPLE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sample_contract.txt")

mode = st.radio("Choose Input Method:", ["Sample Contract", "Paste Text", "Upload PDF"])

text = ""

# =============================
# 🔹 SAMPLE CONTRACT
# =============================
if mode == "Sample Contract":
    with open(SAMPLE_PATH, encoding="utf-8") as f:
        text = f.read()

    st.caption("An endorsement agreement from the CUAD test set (a contract the model never saw in training).")
    with st.expander("Show contract text"):
        st.text(text)

# =============================
# 🔹 TEXT INPUT
# =============================
elif mode == "Paste Text":
    text = st.text_area("Enter contract text:", height=250)

# =============================
# 🔹 PDF INPUT
# =============================
elif mode == "Upload PDF":
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded_file is not None:
        pdf = pymupdf.open(stream=uploaded_file.read(), filetype="pdf")
        text = ""

        for page in pdf:
            text += page.get_text()

        st.success("✅ PDF loaded successfully")

# =============================
# 🔹 HELPER
# =============================
def highlight_words(text, words):
    # Work word by word, so a highlight never lands inside HTML added for another word
    words = set(words)
    return " ".join(
        f"<span style='background-color: yellow; font-weight:bold;'>{html.escape(w)}</span>"
        if w in words else html.escape(w)
        for w in text.split()
    )


from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import io

def generate_pdf(results):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()

    elements = []

    elements.append(Paragraph("Legal Audit Report", styles["Title"]))
    elements.append(Spacer(1, 12))

    for r in results:
        text = f"""
        Clause: {r['clause']}<br/>
        Category: {r['category']}<br/>
        Risk: {r['risk']}<br/>
        Confidence: {r['confidence']:.2f}<br/><br/>
        """
        elements.append(Paragraph(text, styles["Normal"]))
        elements.append(Spacer(1, 10))

    doc.build(elements)
    buffer.seek(0)
    return buffer



# =============================
# 🔹 ANALYSIS
# =============================
show_other = st.checkbox("Also show text that is not one of the clause types (Other)", value=False)

if st.button("🚀 Analyze Document"):

    if text.strip() == "":
        st.warning("Please provide input")
    else:
        with st.spinner("Classifying clauses... (about a minute for a full contract)"):
            results = audit_document(text)

        if not show_other:
            results = [r for r in results if r["category"] != OTHER_LABEL]

        # =============================
        # 🔥 SUMMARY DASHBOARD
        # =============================
        high = sum(1 for r in results if r["risk"] == "High")
        medium = sum(1 for r in results if r["risk"] == "Medium")
        low = sum(1 for r in results if r["risk"] == "Low")

        col1, col2, col3 = st.columns(3)

        col1.metric("🔴 High Risk", high)
        col2.metric("🟠 Medium Risk", medium)
        col3.metric("🟢 Low Risk", low)

        st.write("---")


        import matplotlib.pyplot as plt

        # Count risks
        risk_counts = {
            "High": high,
            "Medium": medium,
            "Low": low
        }

# =============================
# 🔥 PIE CHART
# =============================
        fig1, ax1 = plt.subplots()
        ax1.pie(
            risk_counts.values(),
            labels=risk_counts.keys(),
            autopct="%1.1f%%"
        )
        ax1.set_title("Risk Distribution")

        st.pyplot(fig1)

# =============================
# 🔥 BAR CHART
# =============================
        fig2, ax2 = plt.subplots()
        ax2.bar(risk_counts.keys(), risk_counts.values())
        ax2.set_title("Risk Count")
        ax2.set_xlabel("Risk Level")
        ax2.set_ylabel("Number of Clauses")

        st.pyplot(fig2) 


        
        

        # =============================
        # 🔥 DOWNLOAD REPORT
        # =============================
        df = pd.DataFrame(results)

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Report (CSV)",
            data=csv,
            file_name="legal_audit_report.csv",
            mime="text/csv",
        )

        st.write("---")

        st.subheader("📊 Clause Analysis")


        
        pdf_buffer = generate_pdf(results)

        st.download_button(
        label="📄 Download PDF Report",
        data=pdf_buffer,
        file_name="legal_audit_report.pdf",
        mime="application/pdf"
        )

        # =============================
        # 🔥 RESULTS CARDS
        # =============================
        for r in results:
            clause = r["clause"]
            category = r["category"]
            risk = r["risk"]
            confidence = r["confidence"]
            keywords = r.get("keywords", [])

            # 🔹 Color logic
            if risk == "High":
                color = "#ff4d4d"
            elif risk == "Medium":
                color = "#ffa500"
            else:
                color = "#2ecc71"

            highlighted_clause = highlight_words(clause, keywords)

            st.markdown(f"""
            <div style="
                border-left: 6px solid {color};
                padding: 15px;
                margin-bottom: 15px;
                background-color: #ffffff;
                color: #000000;
                border-radius: 10px;
                box-shadow: 0px 4px 10px rgba(0,0,0,0.08);
                transition: 0.3s;
            ">
                <p><b>Clause:</b> {highlighted_clause}</p>
                <p><b>Category:</b> {category}</p>
                <p><b>Risk:</b> <span style="color:{color}; font-weight:bold;">{risk}</span></p>
                <p><b>Confidence:</b> {confidence:.2f}</p>
                <p><b>Key Words:</b> {", ".join(keywords)}</p>
            </div>
            """, unsafe_allow_html=True)