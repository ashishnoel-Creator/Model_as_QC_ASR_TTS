import os
import json
import time
import requests
import torch
from pathlib import Path
from abc import ABC, abstractmethod
from pydub import AudioSegment

# --- Configuration ---
METADATA_FILE = "metadata.jsonl"
OUTPUT_BASE_DIR = "transcripts"
MODELS_TO_RUN = ["groq_whisper", "sarvam_ai", "assemblyai", "elevenlabs"]

# Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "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")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "sk_0uad1p22_oU3TAcZ8sZuYwimE8AYF98Zo")
HF_TOKEN = os.getenv("HF_TOKEN", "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")
ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY", "ddaff26e58894c83a5e1be7013dbb263")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "sk_5a232f866e728b2389a31b860817da75854126c1998fa0a1")

# --- Abstract Base Class ---
class ASRModel(ABC):
    @abstractmethod
    def transcribe(self, audio_path, speakers_meta):
        pass

# --- Helper: Diarization with Pyannote ---
class PyannoteDiarizer:
    def __init__(self):
        self.pipeline = None
        if HF_TOKEN:
            try:
                from pyannote.audio import Pipeline
                print("  [Pyannote] Loading pipeline... (this may take a moment)")
                self.pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    token=HF_TOKEN
                )
                if torch.cuda.is_available():
                    self.pipeline.to(torch.device("cuda"))
                elif torch.backends.mps.is_available():
                    self.pipeline.to(torch.device("mps"))
            except Exception as e:
                print(f"  [Pyannote] Failed to load pipeline: {e}")
                self.pipeline = None
        else:
            print("  [Pyannote] No HF_TOKEN provided. Diarization disabled.")

    def diarize(self, audio_path):
        if not self.pipeline:
            return []
        
        print(f"  [Pyannote] Diarizing {audio_path}...")
        try:
            diarize_output = self.pipeline(audio_path)
            
            # pyannote 3.x returns DiarizeOutput object
            # Access the actual Annotation via speaker_diarization attribute
            diarization = diarize_output.speaker_diarization
            
            segments = []
            for segment, track, speaker in diarization.itertracks(yield_label=True):
                segments.append({
                    "start": segment.start,
                    "end": segment.end,
                    "speaker": speaker
                })
            
            return segments
        except Exception as e:
            print(f"  [Pyannote] Error: {e}")
            return []

# --- Helper: Audio Chunking ---
def chunk_audio(audio_path, chunk_duration_ms=25000):
    """Split audio into chunks of specified duration"""
    audio = AudioSegment.from_wav(audio_path)
    chunks = []
    
    for i, start_ms in enumerate(range(0, len(audio), chunk_duration_ms)):
        end_ms = min(start_ms + chunk_duration_ms, len(audio))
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

# --- Model Implementations ---

class GroqWhisperModel(ASRModel):
    def __init__(self):
        import openai
        if not GROQ_API_KEY or "gsk_" not in GROQ_API_KEY:
             print("Warning: Invalid Groq Key.")
             self.client = None
             return
        
        self.client = openai.OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=GROQ_API_KEY
        )
        # Initialize Diarizer
        self.diarizer = PyannoteDiarizer()

    def transcribe(self, audio_path, speakers_meta):
        if not self.client:
            return []
            
        print(f"  [Groq] Transcribing {audio_path}...")
        try:
            # 1. Transcribe with Groq
            with open(audio_path, "rb") as audio_file:
                transcript = self.client.audio.transcriptions.create(
                    model="whisper-large-v3", 
                    file=audio_file, 
                    response_format="verbose_json",
                    language="bn"
                )
            
            # 2. Diarize with Pyannote
            diarization_segments = self.diarizer.diarize(audio_path)
            
            # 3. Merge
            output_segments = []
            for seg in transcript.segments:
                start = seg.start
                end = seg.end
                text = seg.text
                
                # Find dominant speaker
                best_speaker = "Unknown"
                max_overlap = 0
                
                if diarization_segments:
                    for d_seg in diarization_segments:
                        # Calculate overlap
                        overlap_start = max(start, d_seg['start'])
                        overlap_end = min(end, d_seg['end'])
                        overlap = max(0, overlap_end - overlap_start)
                        
                        if overlap > max_overlap:
                            max_overlap = overlap
                            best_speaker = d_seg['speaker']
                
                # Map SPEAKER_00 -> Speaker A
                if best_speaker.startswith("SPEAKER_"):
                    try:
                        idx = int(best_speaker.split("_")[1])
                        best_speaker = f"Speaker {chr(65 + idx)}"
                    except:
                        pass

                output_segments.append({
                    "start": self._format_time(start),
                    "end": self._format_time(end),
                    "speaker": best_speaker,
                    "text": text,
                    "emotion": "neutral",
                    "language": "BEN",
                    "end_of_speech": False
                })
            return output_segments
        except Exception as e:
            print(f"  [Groq] Error: {e}")
            return []

    def _format_time(self, seconds):
        m, s = divmod(seconds, 60)
        h, m = divmod(m, 60)
        return "{:02d}:{:02d}:{:02d}".format(int(h), int(m), int(s))

class SarvamAIModel(ASRModel):
    def __init__(self):
        self.api_key = SARVAM_API_KEY
        if not self.api_key or "sk_" not in self.api_key:
            print("  [Sarvam] No API Key provided. Skipping.")
            self.client = None
            return
            
        try:
            from sarvamai import SarvamAI
            self.client = SarvamAI(api_subscription_key=self.api_key)
        except Exception as e:
            print(f"  [Sarvam] Failed to initialize SDK: {e}")
            self.client = None

    def transcribe(self, audio_path, speakers_meta):
        if not self.client:
            return []

        print(f"  [Sarvam] Transcribing {audio_path} with chunking...")
        
        try:
            # Chunk audio into <30s pieces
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
                    
                    # Extract transcript text
                    text = getattr(result, 'transcript', '')
                    
                    if text:
                        all_segments.append({
                            "start": self._format_time(chunk_start_time),
                            "end": self._format_time(chunk_start_time + chunk_info["duration"]),
                            "speaker": "Unknown",  # Sarvam SDK doesn't expose diarization yet
                            "text": text,
                            "emotion": "neutral",
                            "language": "BEN",
                            "end_of_speech": False
                        })
                
                except Exception as chunk_error:
                    print(f"  [Sarvam] Chunk error: {chunk_error}")
                
                finally:
                    # Clean up temp chunk file
                    if os.path.exists(chunk_path):
                        os.remove(chunk_path)
            
            return all_segments

        except Exception as e:
            print(f"  [Sarvam] Error: {e}")
            return []

    def _format_time(self, seconds):
        m, s = divmod(seconds, 60)
        h, m = divmod(m, 60)
        return "{:02d}:{:02d}:{:02d}".format(int(h), int(m), int(s))

class AssemblyAIModel(ASRModel):
    def __init__(self):
        self.api_key = ASSEMBLYAI_API_KEY
        if not self.api_key:
            print("  [AssemblyAI] No API Key provided. Skipping.")
            self.client = None
            return
            
        try:
            import assemblyai as aai
            aai.settings.api_key = self.api_key
            self.client = aai
        except Exception as e:
            print(f"  [AssemblyAI] Failed to initialize: {e}")
            self.client = None

    def transcribe(self, audio_path, speakers_meta):
        if not self.client:
            return []
            
        print(f"  [AssemblyAI] Transcribing {audio_path}...")
        try:
            config = self.client.TranscriptionConfig(
                language_code="bn",
                speaker_labels=True
            )
            
            transcriber = self.client.Transcriber()
            transcript = transcriber.transcribe(audio_path, config=config)
            
            if transcript.status == self.client.TranscriptStatus.error:
                print(f"  [AssemblyAI] Error: {transcript.error}")
                return []
            
            output_segments = []
            for utterance in transcript.utterances:
                # Map speaker A/B/C to Speaker A/B/C
                speaker_label = f"Speaker {utterance.speaker}"
                
                output_segments.append({
                    "start": self._format_time(utterance.start / 1000.0),
                    "end": self._format_time(utterance.end / 1000.0),
                    "speaker": speaker_label,
                    "text": utterance.text,
                    "emotion": "neutral",
                    "language": "BEN",
                    "end_of_speech": False
                })
            
            return output_segments
        except Exception as e:
            print(f"  [AssemblyAI] Error: {e}")
            return []

    def _format_time(self, seconds):
        m, s = divmod(seconds, 60)
        h, m = divmod(m, 60)
        return "{:02d}:{:02d}:{:02d}".format(int(h), int(m), int(s))

class ElevenLabsModel(ASRModel):
    def __init__(self):
        self.api_key = ELEVENLABS_API_KEY
        if not self.api_key:
            print("  [ElevenLabs] No API Key provided. Skipping.")
            self.client = None
            return
            
        try:
            from elevenlabs.client import ElevenLabs
            self.client = ElevenLabs(api_key=self.api_key)
        except Exception as e:
            print(f"  [ElevenLabs] Failed to initialize: {e}")
            self.client = None

    def transcribe(self, audio_path, speakers_meta):
        if not self.client:
            return []
            
        print(f"  [ElevenLabs] Transcribing {audio_path}...")
        try:
            with open(audio_path, "rb") as audio_file:
                result = self.client.speech_to_text.convert(
                    audio=audio_file,
                    model="scribe_v1",
                    language_code="ben"
                )
            
            output_segments = []
            
            # ElevenLabs returns detailed transcript with speakers
            if hasattr(result, 'segments') and result.segments:
                for segment in result.segments:
                    speaker_label = f"Speaker {segment.speaker}" if hasattr(segment, 'speaker') else "Unknown"
                    
                    output_segments.append({
                        "start": self._format_time(segment.start),
                        "end": self._format_time(segment.end),
                        "speaker": speaker_label,
                        "text": segment.text,
                        "emotion": "neutral",
                        "language": "BEN",
                        "end_of_speech": False
                    })
            else:
                # Fallback to full text
                text = getattr(result, 'text', '')
                output_segments.append({
                    "start": "00:00:00",
                    "end": "Unknown",
                    "speaker": "Unknown",
                    "text": text,
                    "emotion": "neutral",
                    "language": "BEN",
                    "end_of_speech": False
                })
            
            return output_segments
        except Exception as e:
            print(f"  [ElevenLabs] Error: {e}")
            return []

    def _format_time(self, seconds):
        m, s = divmod(seconds, 60)
        h, m = divmod(m, 60)
        return "{:02d}:{:02d}:{:02d}".format(int(h), int(m), int(s))

# --- Main Execution ---

def main():
    # Initialize Models
    models = {
        "groq_whisper": GroqWhisperModel(),
        "sarvam_ai": SarvamAIModel(),
        "assemblyai": AssemblyAIModel(),
        "elevenlabs": ElevenLabsModel()
    }
    
    if not os.path.exists(METADATA_FILE):
        print("Metadata file not found. Run 01_data_prep.py first.")
        return

    with open(METADATA_FILE, 'r') as f:
        items = [json.loads(line) for line in f]

    print(f"Found {len(items)} items to transcribe.")

    for item in items:
        audio_path = item['audio_file']
        file_id = item['file_id']
        speakers = item['speakers']
        
        if not os.path.exists(audio_path):
            print(f"Audio not found: {audio_path}. Skipping.")
            continue

        print(f"Processing {file_id}...")

        for model_name, model in models.items():
            if model_name not in MODELS_TO_RUN:
                continue
                
            output_dir = os.path.join(OUTPUT_BASE_DIR, model_name)
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            output_path = os.path.join(output_dir, f"{file_id}.json")
            
            if os.path.exists(output_path):
                print(f"  {model_name} already done. Skipping.")
                continue
                
            try:
                result = model.transcribe(audio_path, speakers)
                if result:
                    # Save Result
                    with open(output_path, 'w', encoding='utf-8') as out_f:
                        json.dump(result, out_f, indent=4, ensure_ascii=False)
            except Exception as e:
                print(f"  Failed to run {model_name}: {e}")

    print("Transcription complete.")

if __name__ == "__main__":
    main()
