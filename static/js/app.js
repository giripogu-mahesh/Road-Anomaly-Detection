document.addEventListener("DOMContentLoaded", () => {
    console.log("RoadGuard AI Dashboard Initializing...");

    // ==========================================
    // 1. DOM ELEMENT DECLARATIONS (Declared first to avoid TDZ errors)
    // ==========================================
    
    // Tab switching
    const navItems = document.querySelectorAll(".nav-item");
    const tabPanes = document.querySelectorAll(".tab-pane");

    // Image detection
    const uploadZone = document.getElementById("uploadZone");
    const imageInput = document.getElementById("imageInput");
    const btnSelectImage = document.getElementById("btnSelectImage");
    const imageResults = document.getElementById("imageResults");
    const originalImg = document.getElementById("originalImg");
    const annotatedImg = document.getElementById("annotatedImg");
    const compOverlay = document.getElementById("compOverlay");
    const sliderHandle = document.getElementById("sliderHandle");
    const sliderBtn = document.getElementById("sliderBtn");
    const comparisonBox = document.querySelector(".comparison-box");
    const totalDetectionsText = document.getElementById("totalDetections");
    const classCountsTable = document.getElementById("classCountsTable");
    const sampleGrid = document.getElementById("sampleGrid");
    const downloadReportBtn = document.getElementById("downloadReportBtn");

    // Video detection
    const videoInput = document.getElementById("videoInput");
    const btnSelectVideo = document.getElementById("btnSelectVideo");
    const videoUploadZone = document.getElementById("videoUploadZone");
    const videoProgressPanel = document.getElementById("videoProgressPanel");
    const videoProgressBar = document.getElementById("videoProgressBar");
    const videoProgressPercent = document.getElementById("videoProgressPercent");
    const videoProgressLog = document.getElementById("videoProgressLog");
    const videoResultsPanel = document.getElementById("videoResultsPanel");
    const processedVideoPlayer = document.getElementById("processedVideoPlayer");
    const videoStatsContainer = document.getElementById("videoStatsContainer");
    let sseSource = null;

    // Webcam live streaming
    const webcamVideo = document.getElementById("webcamVideo");
    const webcamCanvas = document.getElementById("webcamCanvas");
    const btnStartWebcam = document.getElementById("btnStartWebcam");
    const btnStopWebcam = document.getElementById("btnStopWebcam");
    const webcamFps = document.getElementById("webcamFps");
    const liveAlertsList = document.getElementById("liveAlertsList");
    const webcamResultsPanel = document.getElementById("webcamResultsPanel");
    const webcamVideoPlayer = document.getElementById("webcamVideoPlayer");
    const downloadWebcamSessionBtn = document.getElementById("downloadWebcamSessionBtn");
    
    let webcamActive = false;
    let streamTrack = null;
    let wsConnection = null;
    let frameInterval = null;
    let frameCount = 0;
    let lastFpsUpdateTime = Date.now();
    let currentReportData = null;
    let currentReportFilename = "report.json";
    const canvasContext = webcamCanvas.getContext("2d");
    const captureCanvas = document.createElement("canvas");
    const captureCtx = captureCanvas.getContext("2d");

    // Active alert deduplication & styles
    const classIndices = {
        "Longitudinal Crack": 0,
        "Transverse Crack": 1,
        "Alligator Crack": 2,
        "Other Corruption": 3,
        "Pothole": 4
    };

    // ==========================================
    // 2. TAB SWITCHING SYSTEM
    // ==========================================
    navItems.forEach(item => {
        item.addEventListener("click", () => {
            const targetTab = item.getAttribute("data-tab");
            console.log(`Switching to tab: ${targetTab}`);
            
            navItems.forEach(nav => nav.classList.remove("active"));
            tabPanes.forEach(pane => pane.classList.remove("active"));
            
            item.classList.add("active");
            document.getElementById(targetTab).classList.add("active");
            
            if (targetTab === "image-tab") {
                loadSampleImages();
            }
        });
    });

    // ==========================================
    // 3. IMAGE TAB INFERENCE LOGIC
    // ==========================================
    
    // Trigger image upload via file dialog
    imageInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            console.log("Image selected via file explorer:", e.target.files[0].name);
            uploadImage(e.target.files[0]);
        }
    });

    // Drag and drop event handlers
    ["dragenter", "dragover"].forEach(eventName => {
        uploadZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadZone.classList.add("dragover");
        }, false);
    });

    ["dragleave", "drop"].forEach(eventName => {
        uploadZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadZone.classList.remove("dragover");
        }, false);
    });

    uploadZone.addEventListener("drop", (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0 && files[0].type.startsWith("image/")) {
            console.log("Image dropped:", files[0].name);
            uploadImage(files[0]);
        }
    });

    // Comparison slider mouse/touch tracking
    let isSliding = false;
    
    function setSliderPosition(x) {
        const rect = comparisonBox.getBoundingClientRect();
        let position = ((x - rect.left) / rect.width) * 100;
        
        if (position < 0) position = 0;
        if (position > 100) position = 100;
        
        compOverlay.style.width = `${position}%`;
        sliderHandle.style.left = `${position}%`;
        sliderBtn.style.left = `${position}%`;
    }

    sliderHandle.addEventListener("mousedown", () => isSliding = true);
    window.addEventListener("mouseup", () => isSliding = false);
    window.addEventListener("mousemove", (e) => {
        if (!isSliding) return;
        setSliderPosition(e.clientX);
    });
    
    sliderHandle.addEventListener("touchstart", () => isSliding = true);
    window.addEventListener("touchend", () => isSliding = false);
    window.addEventListener("touchmove", (e) => {
        if (!isSliding) return;
        setSliderPosition(e.touches[0].clientX);
    });

    // Upload & predict image on FastAPI backend
    function uploadImage(file) {
        showImageLoading();
        
        const formData = new FormData();
        formData.append("file", file);
        
        console.log("Uploading image to backend API...");
        fetch("/api/image/predict", {
            method: "POST",
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                console.log("Inference completed successfully:", data);
                renderImageResults(data);
            } else {
                alert("Prediction failed: " + data.detail);
            }
        })
        .catch(error => {
            console.error("Error uploading image:", error);
            alert("Error running prediction.");
        })
        .finally(() => hideImageLoading());
    }

    // Load available sample files
    function loadSampleImages() {
        if (sampleGrid.children.length > 0) return; 
        
        console.log("Fetching sample image gallery list...");
        fetch("/api/image/samples")
        .then(res => res.json())
        .then(data => {
            sampleGrid.innerHTML = "";
            if (data.samples && data.samples.length > 0) {
                data.samples.forEach(sample => {
                    const div = document.createElement("div");
                    div.className = "sample-thumb";
                    div.innerHTML = `<img src="/sample_test_30/${sample}" alt="${sample}">`;
                    
                    div.addEventListener("click", () => {
                        document.querySelectorAll(".sample-thumb").forEach(t => t.classList.remove("selected"));
                        div.classList.add("selected");
                        predictSample(sample);
                    });
                    sampleGrid.appendChild(div);
                });
            } else {
                sampleGrid.innerHTML = "<p style='grid-column: 1/-1; text-align: center; color: var(--text-secondary);'>No sample images found.</p>";
            }
        })
        .catch(err => console.error("Error loading sample list:", err));
    }

    // Run prediction on sample file
    function predictSample(filename) {
        showImageLoading();
        console.log(`Running inference on sample: ${filename}`);
        
        fetch(`/api/image/predict-sample/${filename}`, {
            method: "POST"
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                renderImageResults(data);
            } else {
                alert("Prediction failed: " + data.detail);
            }
        })
        .catch(err => {
            console.error("Error predicting sample:", err);
            alert("Error processing sample image.");
        })
        .finally(() => hideImageLoading());
    }

    // Populate comparison box and stats table
    function renderImageResults(data) {
        originalImg.src = data.original_url;
        annotatedImg.src = data.annotated_url;
        
        compOverlay.style.width = "50%";
        sliderHandle.style.left = "50%";
        sliderBtn.style.left = "50%";
        
        totalDetectionsText.textContent = data.total_detections;
        classCountsTable.innerHTML = "";
        
        for (const [className, count] of Object.entries(data.class_counts)) {
            const classIdx = classIndices[className] !== undefined ? classIndices[className] : 0;
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td><span class="class-badge badge-${classIdx}">${className}</span></td>
                <td><strong style="color: #fff; font-size: 1.1rem;">${count}</strong></td>
                <td>${count > 0 ? `<span style="color: var(--accent-success);">Detected</span>` : `<span style="color: var(--text-secondary);">None</span>`}</td>
            `;
            classCountsTable.appendChild(tr);
        }
        
        currentReportData = {
            filename: data.original_url.split('/').pop(),
            timestamp: new Date().toISOString(),
            total_detections: data.total_detections,
            class_counts: data.class_counts,
            detections: data.detections
        };
        currentReportFilename = `${currentReportData.filename.split('.')[0]}_report.json`;
        downloadReportBtn.style.display = "inline-flex";
        
        imageResults.style.display = "block";
        imageResults.scrollIntoView({ behavior: "smooth" });
    }

    function showImageLoading() {
        uploadZone.style.opacity = "0.5";
        uploadZone.style.pointerEvents = "none";
        document.body.style.cursor = "wait";
    }

    function hideImageLoading() {
        uploadZone.style.opacity = "1";
        uploadZone.style.pointerEvents = "auto";
        document.body.style.cursor = "default";
    }

    // ==========================================
    // 4. VIDEO TAB INFERENCE LOGIC
    // ==========================================
    
    videoInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            console.log("Video selected via explorer:", e.target.files[0].name);
            uploadVideo(e.target.files[0]);
        }
    });

    // Upload video and initialize SSE tracker
    function uploadVideo(file) {
        videoProgressPanel.style.display = "block";
        videoResultsPanel.style.display = "none";
        videoProgressBar.style.width = "0%";
        videoProgressPercent.textContent = "0%";
        videoProgressLog.innerHTML = "> Uploading file to server...\n";
        
        const formData = new FormData();
        formData.append("file", file);
        
        console.log("Uploading video file to backend...");
        fetch("/api/video/predict", {
            method: "POST",
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                const taskId = data.task_id;
                addLog(`> Upload complete. Registered Background Task: ${taskId}`);
                addLog(`> Initializing YOLOv11 frame parser...`);
                trackVideoProgress(taskId);
            } else {
                addLog(`> Error: ${data.detail}`);
                alert("Upload failed.");
            }
        })
        .catch(err => {
            console.error("Error uploading video:", err);
            addLog(`> Connection error during file upload.`);
            alert("Error uploading video.");
        });
    }

    function addLog(message) {
        videoProgressLog.innerHTML += message + "\n";
        videoProgressLog.scrollTop = videoProgressLog.scrollHeight;
    }

    // SSE connection tracker
    function trackVideoProgress(taskId) {
        if (sseSource) {
            sseSource.close();
        }
        
        console.log(`Connecting to SSE stream for task: ${taskId}`);
        sseSource = new EventSource(`/api/video/progress/${taskId}`);
        
        sseSource.onmessage = (event) => {
            const task = JSON.parse(event.data);
            
            if (task.status === "processing") {
                const progress = task.progress;
                videoProgressBar.style.width = `${progress}%`;
                videoProgressPercent.textContent = `${progress}%`;
                addLog(`> Processing frame sequence: ${Math.round(progress)}% complete`);
            } 
            else if (task.status === "completed") {
                videoProgressBar.style.width = "100%";
                videoProgressPercent.textContent = "100%";
                addLog(`> Frame rendering complete! Displaying output player...`);
                sseSource.close();
                showVideoResults(task);
            } 
            else if (task.status === "failed") {
                addLog(`> Backend failure: ${task.error}`);
                alert("Video processing failed: " + task.error);
                sseSource.close();
            }
        };
        
        sseSource.onerror = (err) => {
            console.error("SSE stream error, re-establishing:", err);
        };
    }

    function showVideoResults(task) {
        processedVideoPlayer.src = task.video_url;
        processedVideoPlayer.load();
        
        const res = task.result;
        videoStatsContainer.innerHTML = `
            <div class="stat-card">
                <span class="stat-label">Inference Speed</span>
                <span class="stat-value" style="color: var(--accent-cyan);">${res.fps_processed} FPS</span>
                <span class="stat-desc">Frames processed per second</span>
            </div>
            <div class="stat-card">
                <span class="stat-label">Total Detections</span>
                <span class="stat-value" style="color: var(--accent-purple);">${res.total_detections}</span>
                <span class="stat-desc">Objects detected in video</span>
            </div>
            <div class="stat-card">
                <span class="stat-label">Time Taken</span>
                <span class="stat-value" style="color: var(--accent-success);">${res.processing_time_sec}s</span>
                <span class="stat-desc">Processed ${res.processed_frames} frames</span>
            </div>
        `;
        
        videoResultsPanel.style.display = "block";
        videoResultsPanel.scrollIntoView({ behavior: "smooth" });
    }

    // ==========================================
    // 5. WEBCAM LIVE STREAMING LOGIC
    // ==========================================
    
    btnStartWebcam.addEventListener("click", startWebcamStream);
    btnStopWebcam.addEventListener("click", stopWebcamStream);
    
    downloadReportBtn.addEventListener("click", (e) => {
        e.preventDefault();
        if (!currentReportData) return;
        
        // Calculate pothole vs crack count
        let potholeCount = currentReportData.class_counts["Pothole"] || 0;
        let crackCount = 0;
        for (const [cls, count] of Object.entries(currentReportData.class_counts)) {
            if (cls.toLowerCase().includes("crack")) {
                crackCount += count;
            }
        }
        
        const timestamp = new Date(currentReportData.timestamp).toLocaleString();
        
        // Generate table rows
        let tableRows = "";
        for (const [className, count] of Object.entries(currentReportData.class_counts)) {
            const classIdx = classIndices[className] !== undefined ? classIndices[className] : 0;
            tableRows += `
                <tr>
                    <td><span class="badge badge-${classIdx}">${className}</span></td>
                    <td><strong>${count}</strong></td>
                    <td>${count > 0 ? `<span style="color: #059669; font-weight: 600;">Detected</span>` : `<span style="color: #64748b;">None</span>`}</td>
                </tr>
            `;
        }

        // Open print window
        const printWindow = window.open("", "_blank");
        printWindow.document.write(`
            <!DOCTYPE html>
            <html>
            <head>
                <title>Road Inspection Report - ${currentReportData.filename}</title>
                <style>
                    body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; padding: 2rem; color: #1e293b; line-height: 1.5; }
                    .header { display: flex; justify-content: space-between; border-bottom: 2px solid #3b82f6; padding-bottom: 1rem; margin-bottom: 2rem; }
                    .title { font-size: 24px; font-weight: bold; color: #1e3a8a; }
                    .subtitle { font-size: 14px; color: #64748b; margin-top: 0.25rem; }
                    .meta { font-size: 14px; color: #64748b; text-align: right; }
                    .section { margin-bottom: 2rem; }
                    .section-title { font-size: 18px; font-weight: 600; border-bottom: 1px solid #e2e8f0; padding-bottom: 0.5rem; margin-bottom: 1rem; color: #0f172a; }
                    .stats-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-bottom: 1.5rem; }
                    .stat-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1rem; text-align: center; }
                    .stat-val { font-size: 24px; font-weight: bold; color: #1e3a8a; }
                    .stat-lbl { font-size: 12px; color: #64748b; text-transform: uppercase; font-weight: 600; margin-top: 0.25rem; }
                    table { width: 100%; border-collapse: collapse; margin-top: 1rem; }
                    th { background: #f1f5f9; padding: 0.75rem; text-align: left; border-bottom: 2px solid #cbd5e1; font-weight: 600; color: #334155; }
                    td { padding: 0.75rem; border-bottom: 1px solid #e2e8f0; color: #334155; }
                    .image-container { text-align: center; margin-top: 1.5rem; }
                    .image-container img { max-width: 100%; max-height: 450px; border-radius: 12px; border: 1px solid #cbd5e1; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); }
                    .badge { display: inline-block; padding: 0.25rem 0.6rem; border-radius: 6px; font-size: 12px; font-weight: 600; }
                    .badge-0 { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
                    .badge-1 { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
                    .badge-2 { background: #f3e8ff; color: #5b21b6; border: 1px solid #d8b4fe; }
                    .badge-3 { background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }
                    .badge-4 { background: #d1fae5; color: #065f46; border: 1px solid #6ee7b7; }
                    @media print {
                        body { padding: 0; }
                    }
                </style>
            </head>
            <body>
                <div class="header">
                    <div>
                        <div class="title">RoadGuard AI</div>
                        <div class="subtitle">Automated Road Condition Inspection Report</div>
                    </div>
                    <div class="meta">
                        <div><strong>Inspection Date:</strong> ${timestamp}</div>
                        <div><strong>Image Name:</strong> ${currentReportData.filename}</div>
                    </div>
                </div>
                
                <div class="section">
                    <div class="section-title">Inspection Summary</div>
                    <div class="stats-grid">
                        <div class="stat-card">
                            <div class="stat-val">${currentReportData.total_detections}</div>
                            <div class="stat-lbl">Total Anomalies</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-val">${potholeCount}</div>
                            <div class="stat-lbl">Potholes</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-val">${crackCount}</div>
                            <div class="stat-lbl">Cracks</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <div class="section-title">Detailed Detections Table</div>
                    <table>
                        <thead>
                            <tr>
                                <th>Anomaly Type</th>
                                <th>Count</th>
                                <th>Status</th>
                            </tr>
                        </thead>
                        <tbody>
                            ${tableRows}
                        </tbody>
                    </table>
                </div>

                <div class="section" style="page-break-before: always;">
                    <div class="section-title">Annotated Inspection Image</div>
                    <div class="image-container">
                        <img src="${annotatedImg.src}" alt="Annotated Detections">
                    </div>
                </div>
                
                <script>
                    window.onload = function() {
                        setTimeout(function() {
                            window.print();
                            setTimeout(function() {
                                window.close();
                            }, 500);
                        }, 500);
                    }
                </script>
            </body>
            </html>
        `);
        printWindow.document.close();
    });

    function startWebcamStream() {
        if (webcamActive) return;
        
        console.log("Starting webcam stream request...");
        webcamResultsPanel.style.display = "none";
        liveAlertsList.innerHTML = `<div class="placeholder-text"><p>Waiting for live detections...</p></div>`;
        btnStartWebcam.style.display = "none";
        btnStopWebcam.style.display = "inline-flex";
        
        navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                frameRate: { ideal: 15 }
            },
            audio: false
        })
        .then(stream => {
            webcamVideo.srcObject = stream;
            webcamVideo.play();
            
            streamTrack = stream.getVideoTracks()[0];
            webcamActive = true;
            
            const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
            wsConnection = new WebSocket(`${protocol}//${window.location.host}/api/webcam/stream`);
            
            wsConnection.onopen = () => {
                console.log("Webcam WebSocket opened.");
                startSendingFrames();
            };
            
            wsConnection.onmessage = (event) => {
                const data = JSON.parse(event.data);
                
                if (data.success) {
                    if (data.session_completed) {
                        console.log("Webcam session recorded successfully:", data.video_url);
                        webcamResultsPanel.style.display = "block";
                        webcamVideoPlayer.src = data.video_url;
                        webcamVideoPlayer.load();
                        downloadWebcamSessionBtn.href = data.video_url;
                        webcamResultsPanel.scrollIntoView({ behavior: "smooth" });
                        
                        if (wsConnection) {
                            wsConnection.close();
                            wsConnection = null;
                        }
                        return;
                    }
                    
                    const img = new Image();
                    img.onload = () => {
                        if (webcamCanvas.width !== img.width) {
                            webcamCanvas.width = img.width;
                            webcamCanvas.height = img.height;
                        }
                        canvasContext.drawImage(img, 0, 0);
                    };
                    img.src = data.image;
                    
                    updateWebcamAlerts(data.detections);
                    
                    frameCount++;
                    const now = Date.now();
                    const elapsed = now - lastFpsUpdateTime;
                    if (elapsed >= 1000) {
                        const currentFps = Math.round((frameCount * 1000) / elapsed);
                        webcamFps.textContent = `FPS: ${currentFps}`;
                        frameCount = 0;
                        lastFpsUpdateTime = now;
                    }
                }
            };
            
            wsConnection.onclose = () => {
                console.log("Webcam WebSocket connection closed.");
                if (webcamActive) {
                    stopWebcamStream();
                }
            };
        })
        .catch(err => {
            console.error("Camera access failed:", err);
            alert("Could not access camera stream. Check system permissions.");
            btnStartWebcam.style.display = "inline-flex";
            btnStopWebcam.style.display = "none";
            webcamActive = false;
        });
    }

    function startSendingFrames() {
        frameInterval = setInterval(() => {
            if (!webcamActive || wsConnection.readyState !== WebSocket.OPEN) return;
            
            if (captureCanvas.width !== webcamVideo.videoWidth) {
                captureCanvas.width = webcamVideo.videoWidth || 640;
                captureCanvas.height = webcamVideo.videoHeight || 480;
            }
            
            captureCtx.drawImage(webcamVideo, 0, 0, captureCanvas.width, captureCanvas.height);
            const base64Frame = captureCanvas.toDataURL("image/jpeg", 0.6);
            wsConnection.send(base64Frame);
        }, 1000 / 12);
    }

    function stopWebcamStream() {
        if (!webcamActive) return;
        
        console.log("Stopping webcam stream, requesting final video save...");
        webcamActive = false;
        
        btnStartWebcam.style.display = "inline-flex";
        btnStopWebcam.style.display = "none";
        
        if (frameInterval) {
            clearInterval(frameInterval);
            frameInterval = null;
        }
        
        if (webcamVideo.srcObject) {
            webcamVideo.srcObject.getTracks().forEach(track => track.stop());
            webcamVideo.srcObject = null;
        }
        
        // Request server to compile and return the recorded video URL
        if (wsConnection && wsConnection.readyState === WebSocket.OPEN) {
            wsConnection.send(JSON.stringify({ type: "stop" }));
        } else {
            if (wsConnection) {
                wsConnection.close();
                wsConnection = null;
            }
        }
        
        canvasContext.clearRect(0, 0, webcamCanvas.width, webcamCanvas.height);
        webcamCanvas.width = 640;
        webcamCanvas.height = 480;
        canvasContext.fillStyle = "#0f172a";
        canvasContext.fillRect(0, 0, 640, 480);
        canvasContext.font = "16px sans-serif";
        canvasContext.fillStyle = "#64748b";
        canvasContext.textAlign = "center";
        canvasContext.fillText("Live Webcam Stream Stopped", 320, 240);
        
        webcamFps.textContent = "FPS: 0";
    }

    function updateWebcamAlerts(detections) {
        if (!detections || detections.length === 0) return;
        
        if (liveAlertsList.querySelector(".placeholder-text")) {
            liveAlertsList.innerHTML = "";
        }
        
        const timestamp = new Date().toLocaleTimeString();
        
        detections.forEach(det => {
            const card = document.createElement("div");
            card.className = "alert-card";
            
            const classIdx = classIndices[det.class_name] !== undefined ? classIndices[det.class_name] : 0;
            
            card.innerHTML = `
                <div class="alert-header">
                    <span class="class-badge badge-${classIdx}">${det.class_name}</span>
                    <span class="alert-conf">Conf: ${Math.round(det.confidence * 100)}%</span>
                </div>
                <div style="font-size: 0.8rem; margin-top: 0.25rem;">
                    Detected anomaly on road surface.
                </div>
                <div class="alert-time">${timestamp}</div>
            `;
            
            liveAlertsList.insertBefore(card, liveAlertsList.firstChild);
            
            if (liveAlertsList.children.length > 15) {
                liveAlertsList.removeChild(liveAlertsList.lastChild);
            }
        });
    }

    // ==========================================
    // 6. INITIALIZATION TRIGGERS
    // ==========================================
    loadSampleImages();
});
