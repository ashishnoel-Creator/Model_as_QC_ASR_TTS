# Comprehensive Technical Analysis: Bengali ASR Validation

**Date:** November 26, 2025  
**Project:** Poseidon Model Transcription Validation  
**Subject:** Feasibility of Automated <15% WER Validation

---

## 1. Executive Summary

**Objective**  
To determine if an automated "Model-vs-Model" evaluation pipeline (using Sarvam AI as a proxy) can reliably guarantee a Word Error Rate (WER) of **<15%** for Bengali audio, thereby eliminating the need for human verification.

**Conclusion**  
**The hypothesis is REJECTED for the <15% WER target.**  
While Sarvam AI correlates well with human judgment for *relative ranking* (identifying that Model A is better than Model B), it lacks the *absolute precision* required for high-quality validation. The "Judge Model" (Sarvam) itself has a baseline error rate of **33%**, making it mathematically impossible to reliably certify a transcript as having <15% error.

**Recommendation**  
**Human-in-the-Loop (HITL) validation is strictly required.** Automated scoring should only be used for coarse filtering (rejecting obvious garbage with >50% WER).

---

## 2. Technical Methodology & Workflow

### 2.1 Data Preparation
We selected a representative sample of 6 Bengali audio files with mixed complexity (single speaker, conversational, noisy).
*   **Preprocessing:** All audio was normalized to **16kHz, Mono, WAV** format using `ffmpeg` to ensure consistent input across all APIs.
*   **Gold Standard:** Human-verified transcripts were created to serve as the absolute ground truth.

### 2.2 Transcription Pipeline
We architected a Python-based pipeline to evaluate 5 state-of-the-art ASR models:

1.  **Sarvam AI (Saarika v2.5):**
    *   *Implementation:* Audio was chunked into <25s segments to maximize stability.
    *   *Role:* Proposed "Proxy Judge".
2.  **Speechmatics (Ursa):**
    *   *Implementation:* REST API with Bengali (bn) language code.
    *   *Role:* High-performance candidate.
3.  **ElevenLabs (Scribe v1):**
    *   *Implementation:* Python SDK (`model_id="scribe_v1"`).
    *   *Role:* New market entrant testing.
4.  **Groq (Whisper Large v3):**
    *   *Implementation:* OpenAI-compatible endpoint.
    *   *Role:* High-speed inference baseline.
5.  **Rev.ai:**
    *   *Implementation:* Asynchronous API.
    *   *Role:* Traditional ASR benchmark.

*(Note: AssemblyAI was tested but excluded from final results as it output Hindi script instead of Bengali.)*

### 2.3 Analysis Logic
1.  **Normalization:** All text (Gold and O/P Model) was normalized to remove punctuation and standardize spacing using Regex: `[^\w\s\u0980-\u09FF]`.
2.  **NxN Matrix:** We calculated the WER of *every* model against *every* other model to detect inter-model agreement.
3.  **Input Variance:** We measured the "Delta" between `WER(Model, Human)` and `WER(Model, AI_Judge)` to quantify the reliability of the AI Judge.

---

## 3. Results: NxN WER Matrix

*Values represent Word Error Rate (Lower is Better).*

| O/P Model (Hypothesis) | QC: Gold Standard | QC: Sarvam AI | QC: Speechmatics | QC: ElevenLabs | QC: Groq | QC: Rev.ai |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sarvam AI** | **33.17%** | 0.00% | 54.12% | 122.82% | 229.43% | 507.30% |
| **Speechmatics** | **46.44%** | 44.10% | 0.00% | 116.41% | 190.26% | 415.54% |
| **ElevenLabs** | **65.10%** | 66.84% | 76.42% | 0.00% | 125.49% | 281.48% |
| **Groq Whisper** | **88.53%** | 88.51% | 87.59% | 88.61% | 0.00% | 187.91% |
| **Rev.ai** | **91.04%** | 91.11% | 89.85% | 93.74% | 89.33% | 0.00% |

**Key Takeaway:** Sarvam AI is the most accurate model (33.17%), followed by Speechmatics (46.44%). The gap between the best model and "perfect" (0%) is still significant.

### 3.1 Understanding WER > 100% (Why is this possible?)

Your C-Level executives might ask: *"How can an error rate be more than 100%?"*

**The Formula:**
$$ WER = \frac{Substitutions (S) + Deletions (D) + Insertions (I)}{Number of Words in QC Model (N)} $$

**The Reason:**
WER is a measure of **edit distance**, not just accuracy. If the O/P Model outputs significantly *more* words than the QC Model, the "Insertions" count pushes the score above 100%. This often happens in Model-vs-Model comparison when one model fails to transcribe audio (outputting silence) while the other transcribes it.

**Real-World Example from Our Analysis:**
*   **File:** `bengali_d7375f94.wav`
*   **Comparison:** **Sarvam AI** (O/P Model) vs. **Rev.ai** (QC Model)

**What happened?**
1.  **QC Model (Rev.ai):** Failed to capture most of the audio. It output only **~42 words** (mostly missed speech).
2.  **O/P Model (Sarvam):** Correctly captured the speech. It output **~430 words**.
3.  **The Math:**
    *   When we treat Rev.ai as the "Truth" (QC Model), Sarvam's 430 words look like "hallucinations" or extra text.
    *   **Insertions (I):** ~388 extra words.
    *   **QC Model Length (N):** 42 words.
    *   **Calculation:**
        $$ WER = \frac{388 (I)}{42 (N)} = 9.23 = \mathbf{923\%} $$

**Conclusion:**
A WER > 100% simply means the O/P Model produced **much more text** than the QC Model. In this case, it actually meant Sarvam was *better* because Rev.ai missed the audio entirely.


---

## 4. Input Variance Analysis (Proxy Reliability)

We tested if Sarvam AI could reliably predict the "Gold Standard" score.
*   **Metric:** `Delta = |WER vs Gold - WER vs Sarvam|`

| Target Model | Avg Delta | Proxy Reliability |
| :--- | :--- | :--- |
| **Rev.ai** | 4.34% | ✅ **High** (Sarvam agrees with Human) |
| **Groq Whisper** | 5.95% | ✅ **High** (Sarvam agrees with Human) |
| **ElevenLabs** | 18.76% | ⚠️ **Moderate** |
| **Speechmatics** | **27.65%** | ❌ **Low** (Sarvam disagrees with Human) |

**Critical Insight:**
Sarvam is a reliable judge for "bad" models (Groq/Rev.ai). However, for "good" models like Speechmatics, Sarvam disagrees with the Human judge by **~27%**. This means Sarvam cannot reliably differentiate between a "Good" transcript and a "Great" one.

---

## 5. Critical Analysis: Why Automation Fails

### 5.1 The "Noisy Ruler" Problem
To validate a transcript to <15% error, your measuring tool (The Judge) must have an error rate significantly lower than 15%.
*   **Current Reality:** Our best Judge (Sarvam) has **33% error**.
*   **Implication:** Using Sarvam to certify a transcript is like measuring millimeters with a ruler that only has centimeter markings. The noise in the judge masks the fine-grained errors in the target.

### 5.2 High Variance Risks False Positives
On specific files, the automated judge failed dangerously:
*   **File:** `66cd7b09` (Speechmatics Transcript)
*   **Human Score:** **59% WER** (Fail)
*   **AI Judge Score:** **25% WER** (Pass)
*   **Result:** An automated pipeline would have **wrongly approved** this bad file.

### 5.3 Error Mode Divergence
*   **Hallucinations:** AI Judges are good at catching hallucinations (e.g., Groq generating text for silence).
*   **Phonetic Errors:** AI Judges are poor at catching subtle phonetic errors (e.g., Speechmatics writing a word that *sounds* right but is spelled wrong). The AI Judge often makes the *same* mistake, leading to false agreement.

---

## 6. Final Recommendation

To achieve the client's goal of **<15% WER**, we recommend the following workflow:

1.  **Primary Transcription:** Use **Speechmatics** or **Sarvam AI** as the base model.
2.  **Coarse Filtering (Automated):**
    *   Compare Base Transcript vs. Sarvam (or vice versa).
    *   If Difference > 50%: **Reject/Regenerate** (Audio is likely poor).
3.  **Human Verification (Mandatory):**
    *   All "passed" transcripts must go to human annotators.
    *   **Reason:** No current model is accurate enough to serve as a "Gold Standard" validator for <15% targets.

---

## 7. Appendix: Industry Benchmarks (Claimed Performance)

*Note: These are self-reported figures by the providers on standard datasets (FLEURS, Common Voice). Real-world performance (as seen in Section 3) often differs significantly.*

| Model | Claimed WER (Bengali) | Source / Dataset | Notes |
| :--- | :--- | :--- | :--- |
| **ElevenLabs Scribe** | **3.1%** | FLEURS Benchmark | Claimed best-in-class accuracy. |
| **OpenAI Whisper v3** | ~9.6% - 55% | HuggingFace Open ASR | 9.6% if finetuned, ~55% for baseline model. |
| **Speechmatics** | *Undisclosed* | Internal Benchmarks | Claims "market leading" but no specific Bengali number published. |
| **Sarvam AI** | *Undisclosed* | Internal Benchmarks | Focuses on "real-world" Indic performance. |
| **Rev.ai** | *Undisclosed* | General Benchmarks | Claims to beat Google/Amazon generally. |
