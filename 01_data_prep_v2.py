import os
import pandas as pd
import requests
import subprocess
import json
import hashlib
from pathlib import Path
import soundfile as sf
import noisereduce as nr
import numpy as np

# Configuration
CSV_FILE = "input_audio_dual_final.csv"
OUTPUT_BASE = "processed_audio_v2"
METADATA_OUTPUT = "metadata_v2.jsonl"

def download_audio(url, output_path):
    """Download audio from Google Drive link"""
    # Extract file ID from Google Drive URL
    if "drive.google.com" in url:
        file_id = url.split("/d/")[1].split("/")[0] if "/d/" in url else url.split("id=")[1].split("&")[0]
        download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    else:
        download_url = url
    
    print(f"  Downloading from {download_url[:50]}...")
    
    response = requests.get(download_url, allow_redirects=True)
    if response.status_code == 200:
        with open(output_path, 'wb') as f:
            f.write(response.content)
        return True
    else:
        print(f"  Failed to download: {response.status_code}")
        return False

def apply_noise_reduction(audio_path, output_path):
    """Apply noise reduction to audio file"""
    print(f"  Applying noise reduction...")
    
    # Load audio
    data, rate = sf.read(audio_path)
    
    # Convert to mono if stereo
    if len(data.shape) > 1:
        data = np.mean(data, axis=1)
    
    # Apply noise reduction
    reduced_noise = nr.reduce_noise(y=data, sr=rate, stationary=False)
    
    # Save cleaned audio
    sf.write(output_path, reduced_noise, rate)
    return True

def normalize_audio(input_path, output_path):
    """Normalize audio to 16kHz mono WAV"""
    print(f"  Normalizing to 16kHz mono...")
    
    cmd = [
        'ffmpeg', '-y', '-i', input_path,
        '-ar', '16000',
        '-ac', '1',
        '-acodec', 'pcm_s16le',
        output_path
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0

def main():
    # Create output directories
    Path(f"{OUTPUT_BASE}/speaker_a").mkdir(parents=True, exist_ok=True)
    Path(f"{OUTPUT_BASE}/speaker_b").mkdir(parents=True, exist_ok=True)
    Path("raw_audio_v2/speaker_a").mkdir(parents=True, exist_ok=True)
    Path("raw_audio_v2/speaker_b").mkdir(parents=True, exist_ok=True)
    Path("raw_audio_v2/combined").mkdir(parents=True, exist_ok=True)
    
    # Read CSV
    df = pd.read_csv(CSV_FILE)
    print(f"Found {len(df)} conversations to process.\n")
    
    metadata = []
    
    for idx, row in df.iterrows():
        topic = row['Topic']
        combined_url = row['Combined Audio']
        speaker_a_name = row['Speaker A - Name']
        speaker_b_name = row['Speaker B - Name']
        speaker_a_url = row['Speaker A - Audio']
        speaker_b_url = row['Speaker B - Audio']
        
        # Generate file ID
        file_id = hashlib.md5(combined_url.encode()).hexdigest()[:8]
        
        print(f"[{idx+1}/{len(df)}] Processing: {topic} (ID: {file_id})")
        print(f"  Speakers: {speaker_a_name} (A) vs {speaker_b_name} (B)")
        
        # Download combined audio
        combined_raw_path = f"raw_audio_v2/combined/bengali_{file_id}.wav"
        if not os.path.exists(combined_raw_path):
            download_audio(combined_url, combined_raw_path)
        
        # Process Speaker A
        print("  Processing Speaker A...")
        speaker_a_raw = f"raw_audio_v2/speaker_a/bengali_{file_id}_A.wav"
        speaker_a_clean = f"{OUTPUT_BASE}/speaker_a/bengali_{file_id}_A_clean.wav"
        speaker_a_final = f"{OUTPUT_BASE}/speaker_a/bengali_{file_id}_A.wav"
        
        if not os.path.exists(speaker_a_final):
            download_audio(speaker_a_url, speaker_a_raw)
            apply_noise_reduction(speaker_a_raw, speaker_a_clean)
            normalize_audio(speaker_a_clean, speaker_a_final)
        
        # Process Speaker B
        print("  Processing Speaker B...")
        speaker_b_raw = f"raw_audio_v2/speaker_b/bengali_{file_id}_B.wav"
        speaker_b_clean = f"{OUTPUT_BASE}/speaker_b/bengali_{file_id}_B_clean.wav"
        speaker_b_final = f"{OUTPUT_BASE}/speaker_b/bengali_{file_id}_B.wav"
        
        if not os.path.exists(speaker_b_final):
            download_audio(speaker_b_url, speaker_b_raw)
            apply_noise_reduction(speaker_b_raw, speaker_b_clean)
            normalize_audio(speaker_b_clean, speaker_b_final)
        
        # Store metadata
        metadata.append({
            "file_id": file_id,
            "topic": topic,
            "speaker_a": {
                "name": speaker_a_name,
                "audio_file": speaker_a_final,
                "label": "Speaker A"
            },
            "speaker_b": {
                "name": speaker_b_name,
                "audio_file": speaker_b_final,
                "label": "Speaker B"
            },
            "combined_audio": combined_raw_path
        })
        
        print(f"  ✓ Completed\n")
    
    # Save metadata
    with open(METADATA_OUTPUT, 'w') as f:
        for item in metadata:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✓ All processing complete!")
    print(f"✓ Metadata saved to {METADATA_OUTPUT}")
    print(f"✓ Processed audio saved to {OUTPUT_BASE}/")

if __name__ == "__main__":
    main()
