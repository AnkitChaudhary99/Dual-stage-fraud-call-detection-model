from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os
import uuid
import shutil

# Import ML functions
from anti_spoofing import analyze_audio_spoofing
from intent_recognition import IntentRecognizer, analyze_audio_intent
from fusion import fuse_scores

app = FastAPI(title="Fraud Call Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure temp directory exists for uploads
os.makedirs("temp_uploads", exist_ok=True)

# Mount the static directory
app.mount("/static", StaticFiles(directory="static"), name="static")

print("Initializing ML Models... (This might take a moment)")
intent_recognizer = IntentRecognizer(whisper_model_size="base")

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("static/index.html", "r") as f:
        return f.read()

@app.post("/api/analyze")
async def analyze_audio(audio: UploadFile = File(...)):
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No file selected")
    
    file_extension = os.path.splitext(audio.filename)[1]
    if not file_extension:
        file_extension = ".wav" # Default for recorded blobs
        
    temp_path = f"temp_uploads/{uuid.uuid4()}{file_extension}"
    
    try:
        # Save the uploaded file temporarily
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(audio.file, buffer)
            
        print(f"Analyzing {temp_path}...")
        
        # Run ML Pipeline
        spoof_score = analyze_audio_spoofing(temp_path)
        intent_score = analyze_audio_intent(temp_path, recognizer=intent_recognizer)
        final_score, verdict = fuse_scores(spoof_score, intent_score)
        
        return {
            "status": "success",
            "results": {
                "spoofing_score": round(spoof_score, 4),
                "intent_score": round(intent_score, 4),
                "final_score": round(final_score, 4),
                "verdict": verdict
            }
        }
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    import uvicorn
    print("Starting Fraud Detection Server on http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
