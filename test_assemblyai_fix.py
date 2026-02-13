import assemblyai as aai
import os

# Key
aai.settings.api_key = os.getenv("ASSEMBLYAI_API_KEY", "ddaff26e58894c83a5e1be7013dbb263")

AUDIO_FILE = "raw_audio_v1/bengali_9ee37c58.wav"

def test_config(name, **kwargs):
    print(f"\nTesting Config: {name}")
    try:
        config = aai.TranscriptionConfig(**kwargs)
        transcriber = aai.Transcriber()
        transcript = transcriber.transcribe(AUDIO_FILE, config=config)
        
        if transcript.status == aai.TranscriptStatus.error:
            print(f"  Error: {transcript.error}")
        else:
            text = transcript.text[:100] if transcript.text else "No text"
            print(f"  Result: {text}...")
            # Check for Devanagari (Hindi) vs Bengali script
            # Bengali range: U+0980 to U+09FF
            # Devanagari range: U+0900 to U+097F
            is_bengali = any('\u0980' <= c <= '\u09FF' for c in text)
            is_devanagari = any('\u0900' <= c <= '\u097F' for c in text)
            
            if is_bengali: print("  Script: BENGALI (Success!)")
            elif is_devanagari: print("  Script: HINDI (Fail)")
            else: print("  Script: Unknown")
            
    except Exception as e:
        print(f"  Exception: {e}")

def main():
    if not os.path.exists(AUDIO_FILE):
        print(f"File not found: {AUDIO_FILE}")
        return

    # Test 1: Current (bn)
    test_config("Language='bn'", language_code="bn")
    
    # Test 2: Language='ben' (ISO 639-2)
    test_config("Language='ben'", language_code="ben")
    
    # Test 3: Auto Detect
    test_config("Auto Detect", language_detection=True)

if __name__ == "__main__":
    main()
