# Dual-Stage Fraud Call Detection Model

This repository contains a dual-stage machine learning pipeline for detecting fraudulent phone calls and scams. The model analyzes both the acoustic properties of the voice (to detect AI-generated deepfakes or spoofing) and the conversational intent (to detect scam scripts or urgent money requests).

## Architecture

1. **Stage 1: Anti-Spoofing (Audio)**
   - Extracts Mel-spectrograms from the audio using `librosa`.
   - Passes the features through a Convolutional Neural Network (CNN) built in `PyTorch` to predict the likelihood of the voice being synthetic or spoofed.

2. **Stage 2: Intent Recognition (NLP)**
   - Transcribes the audio into text using OpenAI's `Whisper`.
   - Uses a Hugging Face zero-shot classification pipeline (e.g., `facebook/bart-large-mnli`) to analyze the transcript for fraudulent intents (e.g., "urgent money transfer", "scam attempt", "asking for sensitive information").

3. **Stage 3: Fusion**
   - Combines the scores from Stage 1 and Stage 2 to provide a final risk assessment and verdict.

## Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd Dual-stage-fraud-call-detection-model
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: You may need to install `ffmpeg` on your system for `librosa` and `whisper` to process certain audio formats.*

## Usage

Run the main pipeline by pointing it to an audio file:

```bash
python main.py path/to/your/audio_file.wav
```

### Example Output

```
--- Processing Call: path/to/your/audio_file.wav ---

[Stage 1] Analyzing audio for spoofing/deepfakes...
Spoofing Score: 0.8521

[Stage 2] Transcribing and analyzing intent...
Loading Whisper model (base)...
Loading Zero-Shot Intent Classifier...
Transcription: 'Please send me the OTP immediately to secure your bank account.'
Intent Fraud Score: 0.9102

[Stage 3] Fusing scores...
----------------------------------------
Final Risk Score : 0.8812
Final Verdict    : Fraudulent Call Detected (High Risk)
----------------------------------------
```

## Testing

Run the included basic test pipeline (which uses dummy audio data):

```bash
python test_pipeline.py
```

## Note on Model Weights

The CNN in `anti_spoofing.py` currently initializes with random weights to provide a functional pipeline structure. For production use, you should train the model on a dataset like ASVspoof and load the trained `.pth` weights. The Intent Recognition module uses pre-trained weights from Hugging Face and OpenAI and works out of the box.
