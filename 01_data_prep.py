import pandas as pd
import os
import json
import uuid
import subprocess
import requests
import re
from pathlib import Path

# Configuration
INPUT_CSV = "input_audio.csv"  # Expected CSV name
OUTPUT_DIR = "raw_audio"
METADATA_FILE = "metadata.jsonl"
TARGET_SR = 16000

def download_file_from_google_drive(url, destination):
    """
    Downloads a file from a Google Drive link.
    Handles 'drive.google.com' links by extracting the ID.
    """
    file_id = None
    # Extract ID from common Google Drive URL patterns
    patterns = [
        r'drive\.google\.com\/file\/d\/([^\/]+)',
        r'drive\.google\.com\/open\?id=([^\/]+)',
        r'docs\.google\.com\/file\/d\/([^\/]+)'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            file_id = match.group(1)
            break
            
    if not file_id:
        print(f"Warning: Could not extract ID from {url}. Trying direct download...")
        # Try direct download if not a standard Drive link
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            with open(destination, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            return True
        except Exception as e:
            print(f"Error downloading {url}: {e}")
            return False

    # Construct direct download URL for Google Drive
    download_url = f'https://drive.google.com/uc?export=download&id={file_id}'
    
    try:
        session = requests.Session()
        response = session.get(download_url, stream=True)
        
        # Handle confirmation token for large files
        token = None
        for key, value in response.cookies.items():
            if key.startswith('download_warning'):
                token = value
                break
        
        if token:
            params = {'id': file_id, 'confirm': token}
            response = session.get(download_url, params=params, stream=True)
            
        response.raise_for_status()
        
        with open(destination, 'wb') as f:
            for chunk in response.iter_content(chunk_size=32768):
                if chunk:
                    f.write(chunk)
        return True
    except Exception as e:
        print(f"Error downloading Drive file {file_id}: {e}")
        return False

def normalize_audio(input_path, output_path):
    """
    Converts audio to 16kHz Mono WAV using ffmpeg.
    """
    command = [
        "ffmpeg",
        "-y", # Overwrite
        "-i", input_path,
        "-ac", "1", # Mono
        "-ar", str(TARGET_SR), # 16000 Hz
        output_path
    ]
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error converting {input_path}: {e}")
        return False

def main():
    # 1. Setup
    if not os.path.exists(INPUT_CSV):
        print(f"Error: {INPUT_CSV} not found. Please upload the CSV file.")
        # Create a dummy template for the user
        df_template = pd.DataFrame(columns=["Topic", "Audio Link", "Speaker A - Name", "Speaker B - Name"])
        df_template.to_csv(INPUT_CSV, index=False)
        print(f"Created template {INPUT_CSV}. Please fill it in.")
        return

    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    
    df = pd.read_csv(INPUT_CSV)
    
    # Validate columns
    required_columns = ["Topic", "Audio Link", "Speaker A - Name", "Speaker B - Name"]
    if not all(col in df.columns for col in required_columns):
        print(f"Error: CSV missing required columns. Expected: {required_columns}")
        return

    metadata_list = []
    
    # global speaker map to ensure consistency across files if names repeat
    speaker_map = {} 

    print(f"Processing {len(df)} files...")

    for index, row in df.iterrows():
        topic = row["Topic"]
        url = row["Audio Link"]
        speaker_a_name = row["Speaker A - Name"]
        speaker_b_name = row["Speaker B - Name"]
        
        # Generate IDs
        file_uuid = str(uuid.uuid4())[:8]
        file_name = f"bengali_{file_uuid}.wav"
        raw_path = os.path.join(OUTPUT_DIR, f"temp_{file_name}")
        final_path = os.path.join(OUTPUT_DIR, file_name)
        
        # Handle Speaker IDs
        if speaker_a_name not in speaker_map:
            speaker_map[speaker_a_name] = f"SPK_{str(uuid.uuid4())[:6]}"
        if speaker_b_name not in speaker_map:
            speaker_map[speaker_b_name] = f"SPK_{str(uuid.uuid4())[:6]}"
            
        speaker_a_id = speaker_map[speaker_a_name]
        speaker_b_id = speaker_map[speaker_b_name]

        print(f"[{index+1}/{len(df)}] Downloading {url}...")
        
        # Download
        if download_file_from_google_drive(url, raw_path):
            # Normalize
            if normalize_audio(raw_path, final_path):
                # Get Duration
                # We can use ffprobe or just load it again, but let's assume success for metadata
                # Ideally we get exact duration. Let's use a quick ffmpeg probe if needed, 
                # or just store the path and let the transcription model handle it.
                # For this metadata spec, 'duration' is required.
                
                duration = 0.0
                try:
                    result = subprocess.run(
                        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", final_path],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE
                    )
                    duration = float(result.stdout)
                except Exception:
                    print("Warning: Could not determine duration.")

                # Create Metadata Entry
                meta = {
                    "audio_file": final_path,
                    "file_id": file_uuid,
                    "duration": duration,
                    "sampling_rate": TARGET_SR,
                    "topic": topic,
                    "speakers": [
                        {"name": speaker_a_name, "id": speaker_a_id, "role": "Speaker A"},
                        {"name": speaker_b_name, "id": speaker_b_id, "role": "Speaker B"}
                    ],
                    "original_url": url
                }
                metadata_list.append(meta)
                
                # Cleanup temp
                if os.path.exists(raw_path):
                    os.remove(raw_path)
            else:
                print("Failed to normalize.")
        else:
            print("Failed to download.")

    # Write Metadata
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        for entry in metadata_list:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            
    print(f"Done. Processed {len(metadata_list)} files. Metadata saved to {METADATA_FILE}")

if __name__ == "__main__":
    main()
