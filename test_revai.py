import requests
import os
import time
import json

API_KEY = "02TDSF4K9omoJ_sgkMV1cyra7ZQ4zVtfsh-zb44EkR0sFZZhbk-Cqbza5yLaB9-Nm4WviCrNxQiR-8ZIZo4BGpQeQBzLI"
AUDIO_FILE = "raw_audio_v1/bengali_9ee37c58.wav"
BASE_URL = "https://api.rev.ai/speechtotext/v1"

def main():
    print("Testing Rev.ai API...")
    if not os.path.exists(AUDIO_FILE):
        print(f"File not found: {AUDIO_FILE}")
        return

    # 1. Upload & Submit Job
    print("Submitting job...")
    headers = {"Authorization": f"Bearer {API_KEY}"}
    
    with open(AUDIO_FILE, "rb") as f:
        files = {"media": f}
        options = {"language": "bn", "metadata": "Test Bengali"}
        data = {"options": json.dumps(options)}
        
        response = requests.post(f"{BASE_URL}/jobs", headers=headers, files=files, data=data)
    
    if response.status_code != 200:
        print(f"Error submitting: {response.status_code} {response.text}")
        return

    job_id = response.json()["id"]
    print(f"Job ID: {job_id}")

    # 2. Poll for completion
    while True:
        response = requests.get(f"{BASE_URL}/jobs/{job_id}", headers=headers)
        status = response.json()["status"]
        print(f"Status: {status}")
        
        if status == "transcribed":
            break
        elif status == "failed":
            print("Job failed!")
            return
        
        time.sleep(5)

    # 3. Get Transcript
    print("Fetching transcript...")
    headers["Accept"] = "application/vnd.rev.transcript.v1.0+json"
    response = requests.get(f"{BASE_URL}/jobs/{job_id}/transcript", headers=headers)
    result = response.json()
    
    # Parse
    text = ""
    for monolog in result.get("monologues", []):
        for element in monolog.get("elements", []):
            text += element["value"]
    
    print(f"Transcript: {text[:100]}...")
    
    # Check Script
    is_bengali = any('\u0980' <= c <= '\u09FF' for c in text)
    if is_bengali: print("Script: BENGALI (Success!)")
    else: print("Script: Unknown/Hindi")

if __name__ == "__main__":
    main()
