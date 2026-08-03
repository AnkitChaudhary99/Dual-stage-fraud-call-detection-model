import whisper
from transformers import pipeline
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class IntentRecognizer:
    def __init__(self, whisper_model_size="base"):
        """
        Initializes the ASR model and the NLP intent classifier.
        Using 'base' Whisper model for balance between speed and accuracy.
        Using a zero-shot classifier to detect fraudulent intent based on transcript.
        """
        print(f"Loading Whisper model ({whisper_model_size})...")
        self.asr_model = whisper.load_model(whisper_model_size)
        
        print("Loading Zero-Shot Intent Classifier...")
        # facebook/bart-large-mnli is a standard zero-shot classifier
        self.intent_classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
        
        # Define the labels we want to classify the text against
        self.labels = ["fraudulent request", "scam attempt", "asking for sensitive information", "urgent money transfer", "genuine conversation", "normal customer service", "casual talk"]
        
        # We consider these labels as indicators of fraud
        self.fraud_labels = ["fraudulent request", "scam attempt", "asking for sensitive information", "urgent money transfer"]

    def transcribe(self, audio_path):
        """Transcribes audio file to text."""
        try:
            result = self.asr_model.transcribe(audio_path)
            return result["text"]
        except Exception as e:
            print(f"Error in transcription: {e}")
            return ""

    def analyze_intent(self, text):
        """
        Analyzes text and returns a fraud probability score (0 to 1).
        """
        if not text or text.strip() == "":
            return 0.0 # No text means no intent detected
        
        result = self.intent_classifier(text, candidate_labels=self.labels)
        
        # Aggregate scores of fraud-related labels
        fraud_score = 0.0
        for label, score in zip(result['labels'], result['scores']):
            if label in self.fraud_labels:
                fraud_score += score
                
        return fraud_score

def analyze_audio_intent(audio_path, recognizer=None):
    """
    Wrapper function to transcribe and analyze intent.
    Accepts a pre-loaded recognizer to avoid reloading models for multiple calls.
    """
    if recognizer is None:
        recognizer = IntentRecognizer()
        
    text = recognizer.transcribe(audio_path)
    print(f"Transcription: '{text.strip()}'")
    
    score = recognizer.analyze_intent(text)
    return score

if __name__ == "__main__":
    print("Intent Recognition Module Loaded.")
