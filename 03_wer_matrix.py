import os
import json
import pandas as pd
from jiwer import wer
import re

# Configuration
# Configuration
METADATA_FILE = "metadata_v2.jsonl"
TRANSCRIPTS_DIR = "transcripts_v2"
GOLD_TRANSCRIPTS_DIR = "gold_transcripts"
OUTPUT_MATRIX = "wer_matrix.csv"

# Define sources
SOURCES = ["Gold Standard"]

# Detect available models
for model_dir in os.listdir(TRANSCRIPTS_DIR):
    if os.path.isdir(os.path.join(TRANSCRIPTS_DIR, model_dir)):
        # Check if it has files
        if len(os.listdir(os.path.join(TRANSCRIPTS_DIR, model_dir))) > 0:
            SOURCES.append(model_dir)

print(f"Detected sources: {SOURCES}")

def extract_text_from_gold(file_path):
    """Extract plain text from gold standard TXT file"""
    if not os.path.exists(file_path):
        return ""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Try to find and extract text from JSON if present
    texts = []
    try:
        text_matches = re.findall(r'"text":\s*"([^"]*)"', content)
        if text_matches:
            texts = text_matches
        else:
            texts = [content]
    except:
        texts = [content]
    
    return " ".join(texts).strip()

def extract_text_from_model(file_path):
    """Extract plain text from model JSON transcript"""
    if not os.path.exists(file_path):
        return ""
    with open(file_path, 'r', encoding='utf-8') as f:
        segments = json.load(f)
    
    texts = []
    for seg in segments:
        if isinstance(seg, dict) and 'text' in seg:
            texts.append(seg['text'].strip())
    
    return " ".join(texts).strip()

def get_transcript_text(source, file_id):
    """Get text for a specific source and file_id"""
    if source == "Gold Standard":
        path = f"{GOLD_TRANSCRIPTS_DIR}/{file_id}.txt"
        return extract_text_from_gold(path)
    else:
        path = f"{TRANSCRIPTS_DIR}/{source}/{file_id}.json"
        return extract_text_from_model(path)

def calculate_wer_safe(ref, hyp):
    """Calculate WER with safety checks"""
    if not ref or not hyp:
        return 100.0
    try:
        return wer(ref, hyp) * 100
    except:
        return 100.0

def main():
    print("Generating NxN WER Matrix...")
    
    # Load metadata to get file IDs
    with open(METADATA_FILE, 'r') as f:
        items = [json.loads(line) for line in f]
    
    file_ids = [item['file_id'] for item in items]
    print(f"Analyzing {len(file_ids)} files: {', '.join(file_ids)}\n")
    
    # Data structure to hold all WERs
    # matrix_data[ref_source][hyp_source] = [wer_file1, wer_file2, ...]
    matrix_data = {ref: {hyp: [] for hyp in SOURCES} for ref in SOURCES}
    
    # Calculate WER for every pair for every file
    for file_id in file_ids:
        # Cache texts for this file
        texts = {}
        for source in SOURCES:
            texts[source] = get_transcript_text(source, file_id)
        
        # Calculate pairwise WER
        for ref_source in SOURCES:
            for hyp_source in SOURCES:
                ref_text = texts[ref_source]
                hyp_text = texts[hyp_source]
                
                score = calculate_wer_safe(ref_text, hyp_text)
                matrix_data[ref_source][hyp_source].append(score)
    
    # Create the average matrix
    # Rows = Hypothesis, Columns = Reference
    # As per user request: "M1 o/p compared to Gold Standard o/p" -> Ref=Gold, Hyp=M1
    
    final_matrix = []
    
    for hyp_source in SOURCES:
        row = {'Hypothesis Model': hyp_source}
        for ref_source in SOURCES:
            # Calculate average WER across all files
            wers = matrix_data[ref_source][hyp_source]
            avg_wer = sum(wers) / len(wers) if wers else 0.0
            
            # Column name format: "Ref: {Source}"
            row[f"Ref: {ref_source}"] = f"{avg_wer:.2f}%"
        
        final_matrix.append(row)
    
    # Create DataFrame and save
    df = pd.DataFrame(final_matrix)
    
    # Reorder columns to put Hypothesis first, then Gold as first ref
    cols = ['Hypothesis Model'] + [f"Ref: {s}" for s in SOURCES]
    df = df[cols]
    
    print("="*100)
    print("NxN WER MATRIX (Hypothesis Testing)")
    print("Rows = Hypothesis Model (The model being evaluated)")
    print("Cols = Reference Model (The 'Ground Truth' used for evaluation)")
    print("="*100)
    print(df.to_string(index=False))
    print("="*100)
    
    df.to_csv(OUTPUT_MATRIX, index=False)
    print(f"\n✓ Matrix saved to {OUTPUT_MATRIX}")

if __name__ == "__main__":
    main()
