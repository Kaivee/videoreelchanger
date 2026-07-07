document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const browseBtn = document.getElementById('browse-btn');
    const fileDetails = document.getElementById('file-details');
    const selectedFileName = document.getElementById('selected-file-name');
    const selectedFileSize = document.getElementById('selected-file-size');
    const removeFileBtn = document.getElementById('remove-file-btn');
    
    const smoothnessSlider = document.getElementById('smoothness-slider');
    const smoothnessValue = document.getElementById('smoothness-value');
    const prioritySelect = document.getElementById('priority-select');
    const smoothingMethodSelect = document.getElementById('smoothing-method-select');
    const processBtn = document.getElementById('process-btn');
    const resetBtn = document.getElementById('reset-btn');
    
    const statusOverlay = document.getElementById('status-overlay');
    const progressStatusTitle = document.getElementById('progress-status-title');
    const progressStatusDesc = document.getElementById('progress-status-desc');
    const progressBarContainer = document.getElementById('progress-bar-container');
    const progressBarFill = document.getElementById('progress-bar-fill');
    const progressPercentage = document.getElementById('progress-percentage');
    
    const previewLayout = document.getElementById('preview-layout');
    const originalPlayer = document.getElementById('original-player');
    const croppedPlayer = document.getElementById('cropped-player');
    const downloadBtn = document.getElementById('download-btn');

    let selectedFile = null;
    let taskId = null;
    let pollInterval = null;

    // --- Slider UI Progress Fill ---
    const updateSliderProgress = () => {
        const val = ((smoothnessSlider.value - smoothnessSlider.min) / (smoothnessSlider.max - smoothnessSlider.min)) * 100;
        smoothnessSlider.style.setProperty('--range-progress', `${val}%`);
        smoothnessValue.textContent = `${smoothnessSlider.value} frames`;
    };
    smoothnessSlider.addEventListener('input', updateSliderProgress);
    updateSliderProgress(); // Init

    // --- Drag & Drop Event Listeners ---
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
        }, false);
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFileSelect(files[0]);
        }
    });

    browseBtn.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            handleFileSelect(fileInput.files[0]);
        }
    });

    removeFileBtn.addEventListener('click', () => {
        clearSelectedFile();
    });

    // --- File Handlers ---
    const handleFileSelect = (file) => {
        const validExtensions = ['mp4', 'mov', 'avi', 'mkv', 'webm'];
        const fileExt = file.name.split('.').pop().toLowerCase();
        
        if (!validExtensions.includes(fileExt)) {
            alert('Invalid file format. Please upload a video (MP4, MOV, AVI, MKV, or WEBM).');
            return;
        }

        selectedFile = file;
        selectedFileName.textContent = file.name;
        selectedFileSize.textContent = formatBytes(file.size);
        
        fileDetails.classList.remove('idles-hide');
        dropZone.style.display = 'none';
        processBtn.disabled = false;
        
        // Update overlay text to prompt user to start
        progressStatusTitle.textContent = "Import Complete";
        progressStatusDesc.textContent = "Set tracking preferences and click 'Analyze & Crop' to start.";
    };

    const clearSelectedFile = () => {
        selectedFile = null;
        fileInput.value = '';
        fileDetails.classList.add('idles-hide');
        dropZone.style.display = 'flex';
        processBtn.disabled = true;
        
        progressStatusTitle.textContent = "Awaiting Import";
        progressStatusDesc.textContent = "Upload a horizontal video to start tracking faces.";
    };

    const formatBytes = (bytes, decimals = 2) => {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const dm = decimals < 0 ? 0 : decimals;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
    };

    // --- Start Pipeline Processing ---
    processBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        try {
            // Step 1: Upload the file
            disableControls(true);
            updateProgressOverlay("Uploading Video...", "Transferring local file to processing store...", 0);
            progressBarContainer.style.display = 'block';
            
            const formData = new FormData();
            formData.append('file', selectedFile);

            const uploadRes = await fetch('/api/upload', {
                method: 'POST',
                body: formData
            });

            if (!uploadRes.ok) {
                const err = await uploadRes.json();
                throw new Error(err.detail || "Failed to upload video.");
            }

            const uploadData = await uploadRes.json();
            taskId = uploadData.task_id;

            // Step 2: Kickoff the cropping pipeline
            updateProgressOverlay("Initializing AI Models...", "Launching face detection...", 5);
            
            const processForm = new FormData();
            processForm.append('task_id', taskId);
            processForm.append('smoothness', smoothnessSlider.value);
            processForm.append('smoothing_method', smoothingMethodSelect.value);
            processForm.append('priority', prioritySelect.value);

            const processRes = await fetch('/api/process', {
                method: 'POST',
                body: processForm
            });

            if (!processRes.ok) {
                const err = await processRes.json();
                throw new Error(err.detail || "Failed to start rendering pipeline.");
            }

            // Step 3: Start polling status
            startPolling();

        } catch (error) {
            console.error("Pipeline failure:", error);
            showErrorState(error.message);
            disableControls(false);
        }
    });

    // --- Polling Loops ---
    const startPolling = () => {
        if (pollInterval) clearInterval(pollInterval);
        
        pollInterval = setInterval(async () => {
            try {
                const response = await fetch(`/api/status/${taskId}`);
                if (!response.ok) {
                    throw new Error("Failed to fetch task status.");
                }
                
                const data = await response.json();
                
                if (data.error) {
                    throw new Error(data.error);
                }
                
                // Update UI progress
                updateProgressOverlay("Processing Video", data.status, data.percentage);

                if (data.completed) {
                    clearInterval(pollInterval);
                    finishProcessing();
                }
            } catch (error) {
                clearInterval(pollInterval);
                console.error("Polling error:", error);
                showErrorState(error.message);
                disableControls(false);
            }
        }, 600);
    };

    const updateProgressOverlay = (title, description, percentage) => {
        progressStatusTitle.textContent = title;
        progressStatusDesc.textContent = description;
        progressBarFill.style.width = `${percentage}%`;
        progressPercentage.textContent = `${Math.round(percentage)}%`;
    };

    const showErrorState = (errorMessage) => {
        progressStatusTitle.textContent = "Cropping Failed";
        progressStatusDesc.innerHTML = `<span style="color: var(--danger); font-weight: 500;">Error:</span> ${errorMessage}`;
        progressBarContainer.style.display = 'none';
    };

    const finishProcessing = () => {
        // Load videos into players
        originalPlayer.src = `/api/video/original/${taskId}`;
        croppedPlayer.src = `/api/video/cropped/${taskId}`;
        downloadBtn.href = `/api/download/${taskId}`;
        
        // Hide overlay, reveal players
        statusOverlay.style.display = 'none';
        previewLayout.style.display = 'flex';
        
        // Autoplay the vertical preview
        croppedPlayer.play().catch(e => console.log("Autoplay blocked by browser."));
    };

    const disableControls = (disabled) => {
        smoothnessSlider.disabled = disabled;
        prioritySelect.disabled = disabled;
        smoothingMethodSelect.disabled = disabled;
        processBtn.disabled = disabled;
        removeFileBtn.disabled = disabled;
    };

    // --- Reset / Start Over ---
    const resetApp = () => {
        if (pollInterval) clearInterval(pollInterval);
        
        // Stop players
        originalPlayer.pause();
        originalPlayer.src = "";
        croppedPlayer.pause();
        croppedPlayer.src = "";
        
        taskId = null;
        clearSelectedFile();
        
        // Reset states
        previewLayout.style.display = 'none';
        statusOverlay.style.display = 'flex';
        progressBarContainer.style.display = 'none';
        progressBarFill.style.width = '0%';
        progressPercentage.textContent = '0%';
        
        disableControls(false);
        processBtn.disabled = true; // Wait for upload
    };

    resetBtn.addEventListener('click', resetApp);
});
