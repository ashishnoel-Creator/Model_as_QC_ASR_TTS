import os
import json
import time
from pathlib import Path
from pydub import AudioSegment

# Configuration
METADATA_FILE = "metadata_v2.jsonl"
OUTPUT_BASE_DIR = "transcripts_v2"
MODELS_TO_RUN = ["sarvam_ai", "assemblyai", "groq"]

# API Keys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY")

# Helper: Audio Chunking
def chunk_audio(audio_path, chunk_duration_ms=25000):
    """Split audio into chunks of specified duration"""
    audio = AudioSegment.from_wav(audio_path)
    chunks = []
    
    for i, start_ms in enumerate(range(0, len(audio), chunk_duration_ms)):
        end_ms =min(start_ms + chunk_duration_ms, len(audio))
        chunk = audio[start_ms:end_ms]
        
        # Create temp file
        chunk_path = f"/tmp/chunk_{i}_{os.path.basename(audio_path)}"
        chunk.export(chunk_path, format="wav")
        
        chunks.append({
            "path": chunk_path,
            "start_time": start_ms / 1000.0,  # Convert to seconds
            "duration": (end_ms - start_ms) / 1000.0
        })
    
    return chunks

def format_time(seconds):
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return "{:02d}:{:02d}:{:02d}".format(int(h), int(m), int(s))

# Models
class SarvamAI:
    def __init__(self):
        try:
            from sarvamai import SarvamAI as SarvamClient
            self.client = SarvamClient(api_subscription_key=SARVAM_API_KEY)
        except:
            self.client = None
    
    def transcribe(self, audio_path, speaker_label):
        if not self.client:
            return []
        
        print(f"    [Sarvam] Transcribing with chunking...")
        chunks = chunk_audio(audio_path, chunk_duration_ms=25000)
        all_segments = []
        
        for chunk_info in chunks:
            chunk_path = chunk_info["path"]
            chunk_start_time = chunk_info["start_time"]
            
            try:
                with open(chunk_path, 'rb') as audio_file:
                    result = self.client.speech_to_text.transcribe(
                        file=audio_file,
                        model="saarika:v2.5",
                        language_code="bn-IN"
                    )
                
                text = getattr(result, 'transcript', '')
                if text:
                    all_segments.append({
                        "start": format_time(chunk_start_time),
                        "end": format_time(chunk_start_time + chunk_info["duration"]),
                        "speaker": speaker_label,
                        "text": text,
                        "emotion": "neutral",
                        "language": "BEN",
                        "end_of_speech": False
                    })
            except Exception as e:
                print(f"      Chunk error: {e}")
            finally:
                if os.path.exists(chunk_path):
                    os.remove(chunk_path)
        
        return all_segments

class AssemblyAI:
    def __init__(self):
        try:
            import assemblyai as aai
            aai.settings.api_key = ASSEMBLYAI_API_KEY
            self.client = aai
        except:
            self.client = None
    
    def transcribe(self, audio_path, speaker_label):
        if not self.client:
            return []
        
        print(f"    [AssemblyAI] Transcribing...")
        try:
            config = self.client.TranscriptionConfig(language_code="bn")
            transcriber = self.client.Transcriber()
            transcript = transcriber.transcribe(audio_path, config=config)
            
            if transcript.status == self.client.TranscriptStatus.error:
                print(f"      Error: {transcript.error}")
                return []
            
            # Get all utterances and assign speaker label
            segments = []
            for utterance in transcript.utterances:
                segments.append({
                    "start": format_time(utterance.start / 1000.0),
                    "end": format_time(utterance.end / 1000.0),
                    "speaker": speaker_label,
                    "text": utterance.text,
                    "emotion": "neutral",
                    "language": "BEN",
                    "end_of_speech": False
                })
            
            return segments
        except Exception as e:
            print(f"      Error: {e}")
            return []

class Groq:
    def __init__(self):
        try:
            import openai
            self.client = openai.OpenAI(
                base_url="https://api.groq.com/openai/v1",
                api_key=GROQ_API_KEY
            )
        except:
            self.client = None
    
    def transcribe(self, audio_path, speaker_label):
        if not self.client:
            return []
        
        print(f"    [Groq] Transcribing...")
        try:
            with open(audio_path, "rb") as audio_file:
                transcript = self.client.audio.transcriptions.create(
                    model="whisper-large-v3",
                    file=audio_file,
                    response_format="verbose_json",
                    language="bn"
                )
            
            segments = []
            for seg in transcript.segments:
                segments.append({
                    "start": format_time(seg.start),
                    "end": format_time(seg.end),
                    "speaker": speaker_label,
                    "text": seg.text,
                    "emotion": "neutral",
                    "language": "BEN",
                    "end_of_speech": False
                })
            
            return segments
        except Exception as e:
            print(f"      Error: {e}")
            return []

def main():
    # Initialize models
    models = {
        "sarvam_ai": SarvamAI(),
        "assemblyai": AssemblyAI(),
        "groq": Groq()
    }
    
    # Read metadata
    if not os.path.exists(METADATA_FILE):
        print(f"Metadata file not found: {METADATA_FILE}")
        return
    
    with open(METADATA_FILE, 'r') as f:
        items = [json.loads(line) for line in f]
    
    print(f"Found {len(items)} conversations to transcribe.")
    print(f"Models: {', '.join(MODELS_TO_RUN)}\n")
    
    for item in items:
        file_id = item['file_id']
        speaker_a_audio = item['speaker_a']['audio_file']
        speaker_b_audio = item['speaker_b']['audio_file']
        speaker_a_label = item['speaker_a']['label']
        speaker_b_label = item['speaker_b']['label']
        
        print(f"Processing {file_id}...")
        
        for model_name, model in models.items():
            if model_name not in MODELS_TO_RUN:
                continue
            
            # Create directories
            Path(f"{OUTPUT_BASE_DIR}/{model_name}/speaker_a").mkdir(parents=True, exist_ok=True)
            Path(f"{OUTPUT_BASE_DIR}/{model_name}/speaker_b").mkdir(parents=True, exist_ok=True)
            
            # Transcribe Speaker A
            output_a = f"{OUTPUT_BASE_DIR}/{model_name}/speaker_a/{file_id}.json"
            if not os.path.exists(output_a):
                print(f"  Speaker A - {model_name}:")
                result_a = model.transcribe(speaker_a_audio, speaker_a_label)
                if result_a:
                    with open(output_a, 'w', encoding='utf-8') as f:
                        json.dump(result_a, f, indent=4, ensure_ascii=False)
            else:
                print(f"  Speaker A - {model_name}: Already done")
            
            # Transcribe Speaker B
            output_b = f"{OUTPUT_BASE_DIR}/{model_name}/speaker_b/{file_id}.json"
            if not os.path.exists(output_b):
                print(f"  Speaker B - {model_name}:")
                result_b = model.transcribe(speaker_b_audio, speaker_b_label)
                if result_b:
                    with open(output_b, 'w', encoding='utf-8') as f:
                        json.dump(result_b, f, indent=4, ensure_ascii=False)
            else:
                print(f"  Speaker B - {model_name}: Already done")
        
        print()
    
    print("✓ Per-speaker transcription complete!")

if __name__ == "__main__":
    main()
