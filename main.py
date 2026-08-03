import argparse
import os
from anti_spoofing import analyze_audio_spoofing
from intent_recognition import IntentRecognizer, analyze_audio_intent
from fusion import fuse_scores

def process_call(audio_path):
    print(f"--- Processing Call: {audio_path} ---")
    
    if not os.path.exists(audio_path):
        print(f"Error: File not found at {audio_path}")
        return
        
    print("\n[Stage 1] Analyzing audio for spoofing/deepfakes...")
    spoofing_score = analyze_audio_spoofing(audio_path)
    print(f"Spoofing Score: {spoofing_score:.4f}")
    
    print("\n[Stage 2] Transcribing and analyzing intent...")
    # Initialize the recognizer here to load models
    intent_recognizer = IntentRecognizer(whisper_model_size="base")
    intent_score = analyze_audio_intent(audio_path, recognizer=intent_recognizer)
    print(f"Intent Fraud Score: {intent_score:.4f}")
    
    print("\n[Stage 3] Fusing scores...")
    # You can adjust weights here if you trust one model more than the other
    final_score, verdict = fuse_scores(spoofing_score, intent_score, spoofing_weight=0.5, intent_weight=0.5)
    
    print("-" * 40)
    print(f"Final Risk Score : {final_score:.4f}")
    print(f"Final Verdict    : {verdict}")
    print("-" * 40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dual-Stage Fraud Call Detection Pipeline")
    parser.add_argument("audio_path", type=str, help="Path to the audio file (.wav, .mp3, etc.)")
    
    args = parser.parse_args()
    process_call(args.audio_path)
