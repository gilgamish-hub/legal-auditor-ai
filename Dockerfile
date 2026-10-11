FROM python:3.11-slim

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app

# CPU-only PyTorch keeps the image small
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user src/ src/
COPY --chown=user data/sample_contract.txt data/sample_contract.txt
# The app reads the clause base rates and the measured detection metrics at runtime
COPY --chown=user results/clause_base_rates.json results/clause_base_rates.json
COPY --chown=user results/coverage_detection_metrics.json results/coverage_detection_metrics.json

# The trained model is downloaded from the Hugging Face Hub when the app starts.
# To use a local copy instead, mount it and set LEGAL_MODEL to its path.
ENV LEGAL_MODEL=GILGAMISH/legal-auditor-legalbert

EXPOSE 7860
CMD ["streamlit", "run", "src/app.py", "--server.port=7860", "--server.address=0.0.0.0"]
