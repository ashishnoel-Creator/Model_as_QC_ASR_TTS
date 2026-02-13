import requests
import os
import time

# Use the token from env or the one I saw in the code
HF_TOKEN = os.getenv("HF_TOKEN", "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")
HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}
AUDIO_FILE = "raw_audio_v1/bengali_9ee37c58.wav"

def query(model_id, filename):
    print(f"\nTesting Model: {model_id}")
    api_url = f"https://api-inference.huggingface.co/models/{model_id}"
    
    with open(filename, "rb") as f:
        data = f.read()
    
    for i in range(5):
        response = requests.post(api_url, headers=HEADERS, data=data)
        if response.status_code == 200:
            print("  Success!")
            return response.json()
        elif "currently loading" in response.text:
            print(f"  Model loading... waiting {20}s")
            time.sleep(20)
        else:
            print(f"  Error {response.status_code}: {response.text[:500]}") # Print first 500 chars
            return None
    return None

def main():
    if not os.path.exists(AUDIO_FILE):
        print(f"File not found: {AUDIO_FILE}")
        return

    # Test 1: Whisper Large v3 (Might be Pro only, but worth a shot)
    res = query("openai/whisper-large-v3", AUDIO_FILE)
    if res: print(f"  Result: {res}")

    # Test 2: MMS 1B All (Previously tried)
    res = query("facebook/mms-1b-all", AUDIO_FILE)
    if res: print(f"  Result: {res}")
    
    # Test 3: IndicWav2Vec (AI4Bharat)
    res = query("ai4bharat/indicwav2vec_v1_bengali", AUDIO_FILE)
    if res: print(f"  Result: {res}")

if __name__ == "__main__":
    main()
