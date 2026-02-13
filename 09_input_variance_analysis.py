import os
import json
import jiwer
import pandas as pd
import re

# --- Configuration ---
# --- Configuration ---
METADATA_FILE = "metadata_v2.jsonl"
TRANSCRIPTS_DIR = "transcripts_v2"
OUTPUT_CSV = "input_variance_analysis.csv"

# Models to analyze as "Target Models" (Hypothesis)
TARGET_MODELS = ["groq_whisper", "elevenlabs", "speechmatics", "rev_ai"]

# Reference Models
REF_GOLD = "Gold Standard"
REF_PROXY = "sarvam_ai"

def normalize_text(text):
    """Normalize Bengali text for comparison."""
    if not isinstance(text, str): return ""
    # Remove punctuation and extra spaces
    text = re.sub(r'[^\w\s\u0980-\u09FF]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_transcript_text(source, file_id):
    """Retrieve text for a given source and file_id."""
    if source == "Gold Standard":
        # Load from gold_transcripts_v1 folder (txt files)
        path = f"gold_transcripts/{file_id}.txt"
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return normalize_text(f.read())
        return ""
    else:
        # Load from transcripts_v1/{source}/{file_id}.json
        path = f"{TRANSCRIPTS_DIR}/{source}/{file_id}.json"
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # Combine all segments
                    full_text = " ".join([seg.get("text", "") for seg in data])
                    return normalize_text(full_text)
            except:
                return ""
        return ""

def calculate_wer(ref, hyp):
    if not ref: return 1.0 # Penalize empty reference
    if not hyp: return 1.0 # Penalize empty hypothesis
    return jiwer.wer(ref, hyp)

def main():
    # Load metadata to get file list
    files = []
    with open(METADATA_FILE, 'r') as f:
        for line in f:
            files.append(json.loads(line))
    
    results = []
    
    print(f"Analyzing Input Variance across {len(files)} files...")
    
    for item in files:
        file_id = item['file_id']
        
        # Get Reference Texts
        text_gold = get_transcript_text(REF_GOLD, file_id)
        text_proxy = get_transcript_text(REF_PROXY, file_id)
        
        if not text_gold:
            print(f"Warning: No Gold Standard for {file_id}")
            continue
            
        if not text_proxy:
            print(f"Warning: No Sarvam AI (Proxy) transcript for {file_id}")
            continue

        for model in TARGET_MODELS:
            # Get Target Model Text
            text_target = get_transcript_text(model, file_id)
            
            # Calculate WERs
            wer_vs_gold = calculate_wer(text_gold, text_target)
            wer_vs_proxy = calculate_wer(text_proxy, text_target)
            
            # Calculate Variance (Delta)
            delta = abs(wer_vs_gold - wer_vs_proxy)
            
            results.append({
                "File ID": file_id,
                "Target Model": model,
                "WER vs Gold": round(wer_vs_gold * 100, 2),
                "WER vs Sarvam": round(wer_vs_proxy * 100, 2),
                "Delta (Variance)": round(delta * 100, 2),
                "Gold Length": len(text_gold.split()),
                "Sarvam Length": len(text_proxy.split()),
                "Target Length": len(text_target.split())
            })
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Save to CSV
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nAnalysis complete. Saved to {OUTPUT_CSV}")
    
    # Print Summary Stats
    print("\n--- Summary Statistics (Delta) ---")
    print(df.groupby("Target Model")["Delta (Variance)"].describe())
    
    # Identify Outliers (High Variance)
    print("\n--- Top 3 High Variance Files (Where Proxy Failed) ---")
    print(df.sort_values("Delta (Variance)", ascending=False).head(3)[["File ID", "Target Model", "WER vs Gold", "WER vs Sarvam", "Delta (Variance)"]])

if __name__ == "__main__":
    main()
