from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import tempfile
import os
from faster_whisper import WhisperModel
from model_providers import get_provider

app = FastAPI(title="Doctor Speech to Report Generator")

# Load Whisper model
whisper_model = WhisperModel("medium", device="cpu", compute_type="int8")

# Load LLM provider
llm_provider = get_provider("openrouter")
default_model = "google/gemini-2.0-flash-exp:free"  # Free tier model

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

def transcribe_audio(audio_bytes: bytes) -> str:
    """Transcribe audio bytes using Faster Whisper"""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        segments, info = whisper_model.transcribe(tmp_path, beam_size=5)
        transcription = "".join([segment.text for segment in segments])
        return transcription
    finally:
        os.unlink(tmp_path)

def generate_report(transcription: str) -> str:
    """Generate medical report from transcription using LLM"""
    system_prompt = """You are a medical assistant tasked with converting doctor's speech into a structured medical report.

Format the report with the following sections if applicable:
- Patient Information
- Chief Complaint
- History of Present Illness
- Physical Examination
- Diagnosis
- Treatment Plan
- Follow-up Instructions

Be professional and concise. Extract relevant medical information from the transcription."""

    user_prompt = f"Please convert the following doctor's speech transcription into a structured medical report:\n\n{transcription}"

    try:
        report = llm_provider.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=default_model
        )
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")

@app.get("/", response_class=HTMLResponse)
async def get_home():
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Doctor Speech to Report</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
            .container { margin-bottom: 30px; }
            .upload-section { border: 1px solid #ddd; padding: 20px; border-radius: 5px; margin-bottom: 20px; }
            .record-section { border: 1px solid #ddd; padding: 20px; border-radius: 5px; margin-bottom: 20px; }
            button { padding: 10px 20px; margin: 5px; border: none; border-radius: 5px; cursor: pointer; }
            .record-btn { background-color: #ff4444; color: white; }
            .stop-btn { background-color: #4444ff; color: white; }
            .upload-btn { background-color: #44aa44; color: white; }
            .result { border: 1px solid #ddd; padding: 15px; border-radius: 5px; background-color: #f9f9f9; }
            .loading { color: #ffa500; }
        </style>
    </head>
    <body>
        <h1>Doctor Speech to Report Generator</h1>

        <div class="container upload-section">
            <h3>Upload Audio File</h3>
            <p>Supported formats: MP3, MP4, WAV, M4A, OGG, WebM, etc.</p>
            <input type="file" id="audioFile" accept="audio/*" />
            <button class="upload-btn" onclick="uploadFile()">Upload and Process</button>
        </div>

        <div class="container record-section">
            <h3>Record Audio</h3>
            <button class="record-btn" id="recordBtn" onclick="startRecording()">Start Recording</button>
            <button class="stop-btn" id="stopBtn" onclick="stopRecording()" disabled>Stop Recording</button>
            <p id="status">Ready to record</p>
        </div>

        <div class="container result" id="results" style="display: none;">
            <h3>Results</h3>
            <div id="transcription"></div>
            <div id="report"></div>
        </div>

        <script>
            let mediaRecorder;
            let audioChunks = [];

            async function uploadFile() {
                const fileInput = document.getElementById('audioFile');
                const file = fileInput.files[0];
                if (!file) {
                    alert('Please select a file first');
                    return;
                }

                const status = document.getElementById('status');
                status.innerText = 'Processing...';
                status.className = 'loading';

                const formData = new FormData();
                formData.append('file', file);

                try {
                    const response = await fetch('/process', {
                        method: 'POST',
                        body: formData
                    });

                    if (!response.ok) {
                        throw new Error(`HTTP error! status: ${response.status}`);
                    }

                    const result = await response.json();
                    displayResults(result);
                } catch (error) {
                    console.error('Error:', error);
                    alert('Processing failed: ' + error.message);
                }

                status.innerText = 'Ready to record';
                status.className = '';
            }

            async function startRecording() {
                try {
                    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                    mediaRecorder = new MediaRecorder(stream);
                    audioChunks = [];

                    mediaRecorder.ondataavailable = event => {
                        audioChunks.push(event.data);
                    };

                    mediaRecorder.onstop = async () => {
                        const audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
                        await processRecording(audioBlob);
                    };

                    mediaRecorder.start();
                    document.getElementById('recordBtn').disabled = true;
                    document.getElementById('stopBtn').disabled = false;
                    document.getElementById('status').innerText = 'Recording...';
                } catch (error) {
                    console.error('Error starting recording:', error);
                    alert('Error accessing microphone: ' + error.message);
                }
            }

            function stopRecording() {
                if (mediaRecorder && mediaRecorder.state === 'recording') {
                    mediaRecorder.stop();
                    mediaRecorder.stream.getTracks().forEach(track => track.stop());
                }
                document.getElementById('recordBtn').disabled = false;
                document.getElementById('stopBtn').disabled = true;
                document.getElementById('status').innerText = 'Processing recording...';
                document.getElementById('status').className = 'loading';
            }

            async function processRecording(audioBlob) {
                const formData = new FormData();
                formData.append('file', audioBlob, 'recording.wav');

                try {
                    const response = await fetch('/process', {
                        method: 'POST',
                        body: formData
                    });

                    if (!response.ok) {
                        throw new Error(`HTTP error! status: ${response.status}`);
                    }

                    const result = await response.json();
                    displayResults(result);
                } catch (error) {
                    console.error('Error processing recording:', error);
                    alert('Processing failed: ' + error.message);
                }

                document.getElementById('status').innerText = 'Ready to record';
                document.getElementById('status').className = '';
            }

            function displayResults(result) {
                document.getElementById('results').style.display = 'block';
                document.getElementById('transcription').innerHTML = `<h4>Transcription:</h4><p>${result.transcription}</p>`;
                document.getElementById('report').innerHTML = `<h4>Medical Report:</h4><pre>${result.report}</pre>`;
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/process")
async def process_audio(file: UploadFile = File(...)):
    """Process uploaded audio file: transcribe and generate report"""
    try:
        # Validate file type
        allowed_types = ['audio/mp3', 'audio/mp4', 'audio/wav', 'audio/m4a', 'audio/ogg', 'audio/webm', 'audio/mpeg']
        if file.content_type not in allowed_types:
            # Allow if extension suggests audio
            filename_lower = file.filename.lower()
            if not any(filename_lower.endswith(ext) for ext in ['.mp3', '.mp4', '.wav', '.m4a', '.ogg', '.webm', '.mpeg', '.flac', '.oa']):
                raise HTTPException(status_code=400, detail="Unsupported audio format")

        # Read file content
        audio_bytes = await file.read()

        # Transcribe
        transcription = transcribe_audio(audio_bytes)

        # Generate report
        report = generate_report(transcription)

        return {
            "transcription": transcription,
            "report": report
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
