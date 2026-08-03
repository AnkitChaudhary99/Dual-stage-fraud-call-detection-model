import os
import numpy as np
import soundfile as sf
from anti_spoofing import analyze_audio_spoofing
from fusion import fuse_scores
import unittest

class TestFraudDetectionPipeline(unittest.TestCase):
    
    def setUp(self):
        # Create a dummy audio file for testing
        self.dummy_audio_path = "dummy_test_audio.wav"
        sr = 16000
        duration = 2 # seconds
        # Generate random noise as a dummy audio signal
        dummy_signal = np.random.uniform(-1, 1, sr * duration)
        sf.write(self.dummy_audio_path, dummy_signal, sr)

    def tearDown(self):
        # Clean up the dummy audio file
        if os.path.exists(self.dummy_audio_path):
            os.remove(self.dummy_audio_path)

    def test_anti_spoofing_module(self):
        score = analyze_audio_spoofing(self.dummy_audio_path)
        self.assertTrue(0.0 <= score <= 1.0, "Score should be between 0 and 1")

    def test_fusion_module(self):
        score, verdict = fuse_scores(0.9, 0.8)
        self.assertTrue(score > 0.8)
        self.assertEqual(verdict, "Fraudulent Call Detected (High Risk)")
        
        score, verdict = fuse_scores(0.1, 0.2)
        self.assertTrue(score < 0.3)
        self.assertEqual(verdict, "Genuine Call (Low Risk)")

if __name__ == "__main__":
    unittest.main()
