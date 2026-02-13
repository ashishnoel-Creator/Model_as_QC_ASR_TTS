# Input Variance Analysis Report

## 1. Objective
To analyze the **Input Variance** of WER calculations. Specifically, we measured how the difference between "WER vs Gold" and "WER vs Sarvam" changes across different audio files. This helps us understand if the "Sarvam Proxy" hypothesis holds true for *all* types of audio or if it breaks down for specific inputs.

## 2. Methodology
- **Metric**: `Delta = |WER(Model, Gold) - WER(Model, Sarvam)|`
- **Goal**: A low Delta indicates that Sarvam is a consistent proxy. A high Delta indicates disagreement between Sarvam and Gold.

## 3. Key Findings

| Target Model | Avg Delta (Variance) | Proxy Reliability |
| :--- | :--- | :--- |
| **Rev.ai** | **4.34%** | ✅ **High** (Sarvam ≈ Gold) |
| **Groq Whisper** | **5.95%** | ✅ **High** (Sarvam ≈ Gold) |
| **ElevenLabs** | **18.76%** | ⚠️ **Moderate** |
| **Speechmatics** | **27.65%** | ❌ **Low** (Sarvam ≠ Gold) |

### Insights
1.  **Rev.ai & Groq**: Sarvam AI is an extremely reliable proxy. The error rates are consistent regardless of whether we compare to Human Gold or Sarvam.
2.  **Speechmatics**: This model has high variance (27.65%). Sarvam predicts a lower WER (44%) than Gold (46%) on average, but on specific files, the disagreement is large. This suggests Speechmatics makes different types of errors than Sarvam/Groq.
3.  **AssemblyAI Removed**: Removed from analysis due to script mismatch (Hindi output).

## 4. Summary Table (Top Variance Files)

| File ID | Target Model | WER vs Gold | WER vs Sarvam | Delta (Variance) |
| :--- | :--- | :--- | :--- | :--- |
| 66cd7b09 | Speechmatics | 59.36% | 25.16% | **34.21%** |
| d7375f94 | Speechmatics | 80.00% | 51.59% | **28.41%** |
| 3092f16f | Speechmatics | 65.06% | 37.18% | **27.88%** |

## 5. Recommendation
The "Sarvam Proxy" is highly effective for models like Groq/Whisper and Rev.ai. However, for models like Speechmatics, the proxy metric might diverge from human judgment on specific files.
