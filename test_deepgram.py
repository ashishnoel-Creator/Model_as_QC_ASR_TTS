import requests
import os
import json

# Key from the codebase
API_KEY = os.getenv("DEEPGRAM_API_KEY", "0cc4494e94ebba8686846414ed437c4dcb4fc8f3")
AUDIO_FILE = "raw_audio_v1/bengali_9ee37c58.wav"

def test_config(model, language):
    print(f"\nTesting: model={model}, language={language}")
    url = f"https://api.deepgram.com/v1/listen?model={model}&language={language}&smart_format=true"
    headers = {
        "Authorization": f"Token {API_KEY}",
        "Content-Type": "audio/wav"
    }

    try:
        with open(AUDIO_FILE, "rb") as file:
            data = file.read()
        
        response = requests.post(url, headers=headers, data=data)
        
        if response.status_code == 200:
            print("  Success!")
            result = response.json()
            transcript = result['results']['channels'][0]['alternatives'][0]['transcript']
            print(f"  Transcript: {transcript[:100]}...")
            return True
        else:
            print(f"  Error {response.status_code}: {response.text}")
            return False
            
    except Exception as e:
        print(f"  Exception: {e}")
        return False

def main():
    if not os.path.exists(AUDIO_FILE):
        print(f"File not found: {AUDIO_FILE}")
        return

    # Combinations to test
    configs = [
        ("whisper-large-v3", "bn"),
        ("whisper-v3", "bn"),
        ("whisper-large-v3", "ben")
    ]
    
    for model, lang in configs:
        if test_config(model, lang):
            print(f"\n✅ Found working config: Model={model}, Language={lang}")
            break

if __name__ == "__main__":
    main()
