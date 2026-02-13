# Final Analysis Report: Bengali ASR Validation

## 1. Executive Summary
**Objective:** Determine if an automated "Model-vs-Model" evaluation pipeline can reliably guarantee a Word Error Rate (WER) of **<15%** for Bengali audio, thereby replacing or reducing the need for human verification.

**Conclusion:** **NO.** The hypothesis is **REJECTED** for the <15% WER target.
While automated models (like Sarvam AI) correlate with human judgment for *ranking* models, their own baseline error rates (33%+) and high variance make them **insufficient** for validating high-precision transcripts. You cannot reliably measure a <15% error margin using a "ruler" (Judge Model) that itself has a 33% error margin.

**Recommendation:** **Human-in-the-Loop (HITL) validation is strictly required** to achieve and verify <15% WER. Automated scoring should only be used for coarse filtering (rejecting >50% WER garbage).

---

## 2. Methodology

### A. Dataset & Ground Truth
- **Source**: 6 representative Bengali audio files (mixed difficulty).
- **Gold Standard**: Human-verified transcripts.
- **Preprocessing**: Audio normalized to 16kHz WAV.

### B. Models Evaluated
We implemented a 6-model comparison pipeline:
1.  **Sarvam AI** (Saarika v2.5)
2.  **Speechmatics** (Ursa)
3.  **ElevenLabs** (Scribe v1)
4.  **Groq** (Whisper Large v3)
5.  **Rev.ai**
6.  **AssemblyAI** (Excluded from final results due to Hindi script output)

### C. Analysis Metrics
- **NxN WER Matrix**: Every model compared against every other model to find correlations.
- **Input Variance**: Measured the "Delta" between `WER(Model, Gold)` and `WER(Model, Sarvam)` to test proxy reliability.

---

## 3. Results: NxN WER Matrix

This matrix shows the Word Error Rate (WER) of the **Hypothesis Model** (Row) when evaluated against a **Reference Model** (Column).

| Hypothesis Model | Ref: Gold Standard | Ref: Sarvam AI | Ref: Speechmatics | Ref: ElevenLabs | Ref: Groq | Ref: Rev.ai |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sarvam AI** | **33.17%** | 0.00% | 54.12% | 122.82% | 229.43% | 507.30% |
| **Speechmatics** | **46.44%** | 44.10% | 0.00% | 116.41% | 190.26% | 415.54% |
| **ElevenLabs** | **65.10%** | 66.84% | 76.42% | 0.00% | 125.49% | 281.48% |
| **Groq Whisper** | **88.53%** | 88.51% | 87.59% | 88.61% | 0.00% | 187.91% |
| **Rev.ai** | **91.04%** | 91.11% | 89.85% | 93.74% | 89.33% | 0.00% |

---

## 4. Critical Analysis: Why Automated Validation Fails

### A. The "Judge" is Flawed (Baseline Error)
The best performing model, **Sarvam AI**, still has a **33.17% WER** against the Gold Standard.
- To verify if a transcript is <15% WER, your validator needs to be significantly more accurate than the target.
- Using Sarvam (33% error) to judge Speechmatics (46% error) is like measuring millimeters with a stick marked only in centimeters. The noise in the judge masks the improvements in the target.

### B. High Variance & Disagreement
While Sarvam is a good *relative* proxy (it correctly ranks Speechmatics > Groq), it fails as an *absolute* proxy.
- **Speechmatics Variance**: On average, Sarvam estimates Speechmatics' WER as 44.10% (close to Gold's 46.44%).
- **However**, on specific files, the disagreement is huge.
    - *File 66cd7b09*: Gold says **59% WER** (Bad). Sarvam says **25% WER** (Okay).
    - **Delta**: **34%**.
- **Impact**: If you used Sarvam to auto-approve files with <30% WER, you would have **wrongly approved** this file which actually had 59% WER.

### C. Different Error Modes
- **Groq/Rev.ai**: Tend to hallucinate or use different spelling conventions. Sarvam catches this well.
- **Speechmatics**: Makes more subtle phonetic or grammatical errors that Sarvam (being an AI) might also make or overlook. This "shared bias" leads to false confidence.

---

## 5. Final Recommendation

### ❌ DO NOT rely on Model-vs-Model for Final Validation
You cannot use Sarvam (or any current API) to guarantee <15% WER. The risk of **False Negatives** (passing a bad file) is too high due to the 33%+ baseline error of the judge models.

### ✅ Implement Human-in-the-Loop (HITL)
To achieve <15% WER, you must:
1.  **Transcribe** using the best available model (Sarvam or Speechmatics).
2.  **Human Review**: Have human annotators correct *every* transcript.
3.  **Spot Check**: Have a senior linguist review 10-20% of the human corrections to ensure *they* meet the <15% target.

### ⚠️ Limited Use for Automated Scoring
You *can* use automated scoring for **Coarse Filtering** only:
- If `WER(Model, Sarvam) > 50%`: **Reject immediately** (The audio is likely garbage or the model hallucinated).
- If `WER(Model, Sarvam) < 50%`: **Send to Human** (It might be good, or it might be 40% wrong. A human must decide).
