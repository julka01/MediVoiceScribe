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
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Doctor Speech to Report - Medical Transcription AI</title>
        <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }

            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                color: #333;
                line-height: 1.6;
            }

            .container {
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
            }

            .header {
                text-align: center;
                margin-bottom: 40px;
            }

            .header h1 {
                color: white;
                font-size: 2.5em;
                margin-bottom: 10px;
                text-shadow: 0 2px 4px rgba(0,0,0,0.3);
            }

            .header p {
                color: rgba(255,255,255,0.9);
                font-size: 1.2em;
            }

            .main-content {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 30px;
                margin-bottom: 40px;
            }

            .card {
                background: white;
                border-radius: 20px;
                padding: 30px;
                box-shadow: 0 20px 40px rgba(0,0,0,0.1);
                transition: transform 0.3s ease, box-shadow 0.3s ease;
                border: 2px solid transparent;
            }

            .card:hover {
                transform: translateY(-5px);
                box-shadow: 0 30px 60px rgba(0,0,0,0.2);
            }

            .card.upload-card {
                background: linear-gradient(135deg, #fff 0%, #f8f9ff 100%);
            }

            .card.record-card {
                background: linear-gradient(135deg, #fff 0%, #fff5f5 100%);
            }

            .card h3 {
                color: #2c3e50;
                margin-bottom: 20px;
                font-size: 1.5em;
                display: flex;
                align-items: center;
                gap: 10px;
            }

            .card h3 i {
                color: #3498db;
            }

            .record-card h3 i {
                color: #e74c3c;
            }

            .upload-area {
                border: 2px dashed #bdc3c7;
                border-radius: 15px;
                padding: 40px;
                text-align: center;
                transition: all 0.3s ease;
                cursor: pointer;
                background: rgba(52, 152, 219, 0.05);
            }

            .upload-area:hover {
                border-color: #3498db;
                background: rgba(52, 152, 219, 0.1);
            }

            .upload-area.dragover {
                border-color: #2ecc71;
                background: rgba(46, 204, 113, 0.1);
            }

            .upload-area i {
                font-size: 3em;
                color: #7f8c8d;
                margin-bottom: 15px;
                display: block;
            }

            .upload-area p {
                color: #7f8c8d;
                margin-bottom: 10px;
            }

            .file-info {
                font-size: 0.9em;
                color: #95a5a6;
            }

            .file-name {
                font-weight: bold;
                color: #2c3e50;
            }

            .record-controls {
                display: flex;
                flex-direction: column;
                gap: 20px;
                align-items: center;
            }

            .record-buttons {
                display: flex;
                gap: 15px;
                align-items: center;
            }

            .btn {
                padding: 15px 30px;
                border: none;
                border-radius: 50px;
                font-size: 1em;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.3s ease;
                display: flex;
                align-items: center;
                gap: 8px;
                min-width: 140px;
                justify-content: center;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }

            .btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(0,0,0,0.15);
            }

            .btn:active {
                transform: translateY(0);
            }

            .btn:disabled {
                opacity: 0.6;
                cursor: not-allowed;
                transform: none;
            }

            .btn-primary {
                background: #3498db;
                color: white;
            }

            .btn-success {
                background: #27ae60;
                color: white;
            }

            .btn-danger {
                background: #e74c3c;
                color: white;
            }

            .btn-secondary {
                background: #95a5a6;
                color: white;
            }

            .status {
                text-align: center;
                padding: 10px;
                border-radius: 25px;
                font-weight: 500;
                margin-top: 10px;
                min-height: 20px;
            }

            .status.ready {
                background: #3498db;
                color: white;
            }

            .status.recording {
                background: #e74c3c;
                color: white;
                animation: pulse 1s infinite;
            }

            .status.processing {
                background: #f39c12;
                color: white;
                animation: pulse 1s infinite;
            }

            .status.success {
                background: #27ae60;
                color: white;
            }

            @keyframes pulse {
                0% { opacity: 1; }
                50% { opacity: 0.7; }
                100% { opacity: 1; }
            }

            .results-section {
                grid-column: 1 / -1;
                display: none;
            }

            .results-container {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 30px;
            }

            .result-card {
                background: white;
                border-radius: 15px;
                padding: 25px;
                border: 2px solid #3498db;
            }

            .result-card h4 {
                color: #2c3e50;
                margin-bottom: 15px;
                font-size: 1.2em;
                border-bottom: 2px solid #3498db;
                padding-bottom: 10px;
            }

            .transcription-content {
                font-family: 'Courier New', monospace;
                background: #f8f9fa;
                padding: 15px;
                border-radius: 10px;
                white-space: pre-wrap;
                line-height: 1.5;
                max-height: 300px;
                overflow-y: auto;
            }

            .report-content {
                background: #f8f9fa;
                padding: 15px;
                border-radius: 10px;
                white-space: pre-wrap;
                line-height: 1.6;
                max-height: 300px;
                overflow-y: auto;
            }

            .progress-bar {
                display: none;
                margin-top: 20px;
            }

            .progress-bar .bar {
                height: 8px;
                background: #ecf0f1;
                border-radius: 4px;
                overflow: hidden;
            }

            .progress-bar .fill {
                height: 100%;
                background: linear-gradient(90deg, #3498db, #2980b9);
                width: 0%;
                transition: width 0.3s ease;
                border-radius: 4px;
            }

            .error-message {
                background: #ffeaea;
                border: 1px solid #e74c3c;
                color: #c0392b;
                padding: 10px;
                border-radius: 5px;
                margin-top: 10px;
                display: none;
            }

            .supported-formats {
                font-size: 0.9em;
                color: #7f8c8d;
                margin-top: 10px;
            }

            @media (max-width: 768px) {
                .main-content {
                    grid-template-columns: 1fr;
                }

                .results-container {
                    grid-template-columns: 1fr;
                }

                .header h1 {
                    font-size: 2em;
                }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <header class="header">
                <h1><i class="fas fa-stethoscope"></i> Doctor Speech to Report</h1>
                <p>AI-Powered Medical Transcription & Report Generation</p>
            </header>

            <div class="main-content">
                <div class="card upload-card">
                    <h3><i class="fas fa-cloud-upload-alt"></i> Upload Audio File</h3>
                    <div class="upload-area" id="uploadArea" onclick="document.getElementById('audioFile').click()">
                        <i class="fas fa-cloud-upload-alt"></i>
                        <p>Click to select or drag & drop audio file</p>
                        <div class="file-info" id="fileInfo">No file selected</div>
                        <div class="supported-formats">Supported: MP3, WAV, MP4, M4A, OGG, WebM</div>
                    </div>
                    <input type="file" id="audioFile" accept="audio/*" style="display: none;" onchange="handleFileSelect()" />
                    <button class="btn btn-success" id="uploadBtn" onclick="uploadFile()" disabled>
                        <i class="fas fa-cloud-upload-alt"></i> Process File
                    </button>
                </div>

                <div class="card record-card">
                    <h3><i class="fas fa-microphone"></i> Record Live Audio</h3>
                    <div class="record-controls">
                        <div class="record-buttons">
                            <button class="btn btn-danger" id="recordBtn" onclick="startRecording()">
                                <i class="fas fa-circle"></i> Start Recording
                            </button>
                            <button class="btn btn-secondary" id="stopBtn" onclick="stopRecording()" disabled>
                                <i class="fas fa-stop"></i> Stop
                            </button>
                        </div>
                        <div class="status ready" id="status">Ready to record</div>
                    </div>
                </div>
            </div>

            <div class="results-section" id="resultsSection">
                <div class="progress-bar" id="progressBar">
                    <div class="bar">
                        <div class="fill" id="progressFill"></div>
                    </div>
                </div>
                <div class="results-container">
                    <div class="result-card">
                        <h4><i class="fas fa-file-alt"></i> Speech Transcription</h4>
                        <div class="transcription-content" id="transcription">Processing your audio...</div>
                    </div>
                    <div class="result-card">
                        <h4><i class="fas fa-file-medical"></i> Medical Report</h4>
                        <div class="report-content" id="report">Generating structured medical report...</div>
                    </div>
                </div>
                <div class="error-message" id="errorMessage"></div>
            </div>
        </div>

        <script>
            let mediaRecorder;
            let audioChunks = [];
            let selectedFile = null;

            // Drag and drop functionality
            const uploadArea = document.getElementById('uploadArea');

            ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
                uploadArea.addEventListener(eventName, preventDefaults, false);
            });

            function preventDefaults(e) {
                e.preventDefault();
                e.stopPropagation();
            }

            ['dragenter', 'dragover'].forEach(eventName => {
                uploadArea.addEventListener(eventName, highlight, false);
            });

            ['dragleave', 'drop'].forEach(eventName => {
                uploadArea.addEventListener(eventName, unhighlight, false);
            });

            function highlight(e) {
                uploadArea.classList.add('dragover');
            }

            function unhighlight(e) {
                uploadArea.classList.remove('dragover');
            }

            uploadArea.addEventListener('drop', handleDrop, false);

            function handleDrop(e) {
                const dt = e.dataTransfer;
                const files = dt.files;
                handleFiles(files);
            }

            function handleFiles(files) {
                if (files.length > 0) {
                    selectedFile = files[0];
                    displayFileInfo(selectedFile);
                }
            }

            function handleFileSelect() {
                const fileInput = document.getElementById('audioFile');
                if (fileInput.files.length > 0) {
                    selectedFile = fileInput.files[0];
                    displayFileInfo(selectedFile);
                }
            }

            function displayFileInfo(file) {
                const fileInfo = document.getElementById('fileInfo');
                const uploadBtn = document.getElementById('uploadBtn');

                const sizeKB = Math.round(file.size / 1024);
                fileInfo.innerHTML = `<span class="file-name">${file.name}</span> (${sizeKB} KB)`;
                uploadBtn.disabled = false;
            }

            async function uploadFile() {
                if (!selectedFile) {
                    showError('Please select a file first');
                    return;
                }

                startProcessing();

                const formData = new FormData();
                formData.append('file', selectedFile);

                try {
                    const response = await fetch('/process', {
                        method: 'POST',
                        body: formData
                    });

                    if (!response.ok) {
                        throw new Error(`Server error: ${response.status}`);
                    }

                    const result = await response.json();
                    showResults(result);
                } catch (error) {
                    console.error('Error:', error);
                    showError(error.message);
                    resetStatus();
                }
            }

            async function startRecording() {
                try {
                    const stream = await navigator.mediaDevices.getUserMedia({
                        audio: {
                            sampleRate: 16000,
                            channelCount: 1,
                            echoCancellation: true
                        }
                    });

                    mediaRecorder = new MediaRecorder(stream, {
                        mimeType: 'audio/webm;codecs=opus'
                    });

                    audioChunks = [];

                    mediaRecorder.ondataavailable = event => {
                        if (event.data.size > 0) {
                            audioChunks.push(event.data);
                        }
                    };

                    mediaRecorder.onstop = async () => {
                        stream.getTracks().forEach(track => track.stop());
                        await processRecording(new Blob(audioChunks, { type: 'audio/webm' }));
                    };

                    mediaRecorder.start(1000);
                    updateRecordButtons(true);
                    updateStatus('recording', 'Recording... Click Stop when finished');

                } catch (error) {
                    console.error('Error starting recording:', error);
                    showError('Could not access microphone. Please check permissions.');
                }
            }

            function stopRecording() {
                if (mediaRecorder && mediaRecorder.state === 'recording') {
                    mediaRecorder.stop();
                    updateStatus('processing', 'Processing recording...');
                }
            }

            async function processRecording(audioBlob) {
                startProcessing();

                const formData = new FormData();
                formData.append('file', audioBlob, 'recording.webm');

                try {
                    const response = await fetch('/process', {
                        method: 'POST',
                        body: formData
                    });

                    if (!response.ok) {
                        throw new Error(`Server error: ${response.status}`);
                    }

                    const result = await response.json();
                    showResults(result);
                } catch (error) {
                    console.error('Error processing recording:', error);
                    showError(error.message);
                    resetStatus();
                }
            }

            function startProcessing() {
                document.getElementById('resultsSection').style.display = 'block';
                document.getElementById('progressBar').style.display = 'block';
                updateProgress(50);

                document.getElementById('transcription').textContent = 'Processing your audio...';
                document.getElementById('report').textContent = 'Generating structured medical report...';
            }

            function showResults(result) {
                updateProgress(100);
                updateStatus('success', 'Processing complete!');

                document.getElementById('transcription').textContent = result.transcription;
                document.getElementById('report').textContent = result.report;

                setTimeout(() => {
                    document.getElementById('progressBar').style.display = 'none';
                    updateProgress(0);
                    updateRecordButtons(false);
                    resetStatus();
                }, 1000);
            }

            function showError(message) {
                const errorDiv = document.getElementById('errorMessage');
                errorDiv.textContent = `Error: ${message}`;
                errorDiv.style.display = 'block';

                updateRecordButtons(false);
                resetStatus();

                setTimeout(() => {
                    errorDiv.style.display = 'none';
                }, 5000);
            }

            function updateRecordButtons(isRecording) {
                document.getElementById('recordBtn').disabled = isRecording;
                document.getElementById('stopBtn').disabled = !isRecording;
            }

            function updateStatus(statusClass, text) {
                const statusDiv = document.getElementById('status');
                statusDiv.className = `status ${statusClass}`;
                statusDiv.textContent = text;
            }

            function resetStatus() {
                updateStatus('ready', 'Ready to record');
            }

            function updateProgress(percent) {
                document.getElementById('progressFill').style.width = `${percent}%`;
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
