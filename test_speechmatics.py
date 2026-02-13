import requests
import os
import time
import json

import os
API_KEY = os.getenv("SPEECHMATICS_API_KEY")
AUDIO_FILE = "raw_audio_v1/bengali_9ee37c58.wav"
BASE_URL = "https://asr.api.speechmatics.com/v2"

def main():
    print("Testing Speechmatics API...")
    if not os.path.exists(AUDIO_FILE):
        print(f"File not found: {AUDIO_FILE}")
        return

    # 1. Upload & Submit Job
    print("Submitting job...")
    headers = {"Authorization": f"Bearer {API_KEY}"}
    
    with open(AUDIO_FILE, "rb") as f:
        files = {"data_file": f}
        config = {
            "type": "transcription",
            "transcription_config": {
                "language": "bn", # Bengali
                "diarization": "speaker"
            }
        }
        data = {"config": json.dumps(config)}
        
        response = requests.post(f"{BASE_URL}/jobs", headers=headers, files=files, data=data)
    
    if response.status_code != 201:
        print(f"Error submitting: {response.status_code} {response.text}")
        return

    job_id = response.json()["id"]
    print(f"Job ID: {job_id}")

    # 2. Poll for completion
    while True:
        response = requests.get(f"{BASE_URL}/jobs/{job_id}", headers=headers)
        status = response.json()["job"]["status"]
        print(f"Status: {status}")
        
        if status == "done":
            break
        elif status == "rejected":
            print("Job rejected!")
            return
        
        time.sleep(5)

    # 3. Get Transcript
    print("Fetching transcript...")
    response = requests.get(f"{BASE_URL}/jobs/{job_id}/transcript?format=json-v2", headers=headers)
    result = response.json()
    
    # Parse
    text = ""
    for item in result.get("results", []):
        if item["type"] == "word":
            text += item["alternatives"][0]["content"] + " "
    
    print(f"Transcript: {text[:100]}...")
    
    # Check Script
    is_bengali = any('\u0980' <= c <= '\u09FF' for c in text)
    if is_bengali: print("Script: BENGALI (Success!)")
    else: print("Script: Unknown/Hindi")

if __name__ == "__main__":
    main()
