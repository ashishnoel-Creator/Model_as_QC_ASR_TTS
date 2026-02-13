import os
import json
import jiwer
import pandas as pd
import re

# --- Configuration ---
# --- Configuration ---
METADATA_FILE = "metadata_v2.jsonl"
TRANSCRIPTS_DIR = "transcripts_v2"
OUTPUT_CSV = "detailed_wer_breakdown.csv"

# Models to analyze
MODELS = ["sarvam_ai", "groq_whisper", "elevenlabs", "speechmatics", "rev_ai"]
REF_GOLD = "Gold Standard"

def normalize_text(text):
    """Normalize Bengali text for comparison."""
    if not isinstance(text, str): return ""
    text = re.sub(r'[^\w\s\u0980-\u09FF]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_transcript_text(source, file_id):
    """Retrieve text for a given source and file_id."""
    if source == "Gold Standard":
        path = f"gold_transcripts/{file_id}.txt"
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return normalize_text(f.read())
        return ""
    else:
        path = f"{TRANSCRIPTS_DIR}/{source}/{file_id}.json"
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    full_text = " ".join([seg.get("text", "") for seg in data])
                    return normalize_text(full_text)
            except:
                return ""
        return ""

def main():
    # Load metadata
    files = []
    with open(METADATA_FILE, 'r') as f:
        for line in f:
            files.append(json.loads(line))
    
    results = []
    
    print(f"Generating Detailed WER Breakdown for {len(files)} files...")
    
    for item in files:
        file_id = item['file_id']
        audio_name = os.path.basename(item['audio_file'])
        gold_url = item.get('gold_transcript_url', 'N/A')
        
        # Get Gold Text
        text_gold = get_transcript_text(REF_GOLD, file_id)
        
        if not text_gold:
            print(f"Skipping {file_id}: No Gold Standard")
            continue

        for model in MODELS:
            # Get Model Text
            text_model = get_transcript_text(model, file_id)
            
            if not text_model:
                # Handle missing transcript
                results.append({
                    "Audio File": audio_name,
                    "File ID": file_id,
                    "Model": model,
                    "Ref Length (N)": len(text_gold.split()),
                    "Substitutions (S)": 0,
                    "Deletions (D)": len(text_gold.split()),
                    "Insertions (I)": 0,
                    "WER": 1.0,
                    "Formula": f"(0 + {len(text_gold.split())} + 0) / {len(text_gold.split())}"
                })
                continue
            
            # Calculate Detailed Metrics
            out = jiwer.process_words(text_gold, text_model)
            
            S = out.substitutions
            D = out.deletions
            I = out.insertions
            H = out.hits
            N = S + D + H # Reference Length
            WER = out.wer
            
            results.append({
                "Audio File": audio_name,
                "File ID": file_id,
                "Model": model,
                "Ref Length (N)": N,
                "Substitutions (S)": S,
                "Deletions (D)": D,
                "Insertions (I)": I,
                "WER": round(WER, 4),
                "Formula": f"({S} + {D} + {I}) / {N}"
            })
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Save to CSV
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nDetailed breakdown saved to {OUTPUT_CSV}")
    
    # Print sample
    print("\n--- Sample Data ---")
    print(df.head(3))

if __name__ == "__main__":
    main()
