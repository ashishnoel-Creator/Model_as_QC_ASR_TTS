# Poseidon: Model as QC (ASR Validation)

**Automated Validation Pipeline for Bengali ASR Models**

This project implements a rigorous evaluation framework to benchmark various ASR (Automatic Speech Recognition) models against a Gold Standard. The goal is to validate the efficacy of using "Model as QC" for large-scale audio transcription.

## 📄 **[READ THE FINAL TECHNICAL REPORT](Poseidon_Technical_Report_Final.md)**
> **Start Here**: The comprehensive findings, methodology, and model benchmarks are detailed in the **[Poseidon Technical Report](Poseidon_Technical_Report_Final.md)**.

---

## 📊 Pipeline Overview

The project follows a structured pipeline to fetch audio, transcribe using multiple models, and perform deep analysis.

### 1. Data Preparation
*   **Script**: `01_data_prep_v2.py`
*   **Function**: Downloads audio files from metadata, normalizes them to 16kHz mono WAV, and organizes them for processing.

### 2. Transcription
*   **Script**: `02_transcribe_v2.py`
*   **Function**: Runs the audio through multiple ASR engines:
    *   Sarvam AI
    *   AssemblyAI
    *   Groq (Whisper Large v3)
*   **Output**: JSON transcripts in `transcripts_v2/`.

### 3. Analysis & Verification
We use three key scripts to generate metrics:

*   **`03_wer_matrix.py`**: Generates an **NxN Word Error Rate (WER)** matrix to compare every model against every other model (including Gold Standard).
*   **`09_input_variance_analysis.py`**: Analyzes the variance in WER between a trusted "Proxy" model (Sarvam) and other models to detect input quality issues.
*   **`10_detailed_wer_breakdown.py`**: breakdown of errors into Substitutions, Deletions, and Insertions.

---

## 🛠️ Usage

### Prerequisites
1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Set up API keys in `.env` (see `.env.example` or create one):
    ```env
    GROQ_API_KEY=...
    SARVAM_API_KEY=...
    ASSEMBLYAI_API_KEY=...
    ```

### Running the Analysis
To reproduce the metrics found in the report:

```bash
# 1. Generate Overall WER Matrix
python 03_wer_matrix.py

# 2. Analyze Variance
python 09_input_variance_analysis.py

# 3. Get Detailed Error Breakdown
python 10_detailed_wer_breakdown.py
```

---

## 📂 Repository Structure

*   `Poseidon_Technical_Report_Final.md`: **MAIN REPORT** - Read this first.
*   `transcripts_v2/`: Generated transcripts from evaluation models.
*   `gold_transcripts/`: Human-verified "Gold Standard" transcripts.
*   `archive/`: Legacy v1 scripts and data (kept for reference).
*   `metadata_v2.jsonl`: Metadata for the evaluation dataset.
