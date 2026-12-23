(() => {
    const data = window.SeedData;
    const ui = window.SeedUi;
    const maxVideoFrames = 8;

    let selectedFile = null;
    let playbackTimer = null;
    let activeDetections = [];
    let activeFrameResults = [];
    let models = data.models.map((model) => ({ ...model, available: false }));

    function isDetectionModel(model) {
        return model.taskType === "object_detection";
    }

    function setProcessingMessage(message) {
        const node = document.getElementById("processing-message");
        if (node) {
            node.textContent = message;
        }
    }

    function getConfidenceThreshold() {
        const slider = document.getElementById("confidence-threshold");
        const value = Number(slider?.value);
        return Number.isFinite(value) ? value : 0.5;
    }

    function updateThresholdLabel() {
        const output = document.getElementById("threshold-value");
        if (output) {
            output.textContent = getConfidenceThreshold().toFixed(2);
        }
    }

    function formatMetric(name, value) {
        if (value === undefined || value === null || value === "") {
            return "--";
        }
        const numericValue = Number(value);
        const displayValue = Number.isFinite(numericValue)
            ? `${(numericValue * 100).toFixed(2)}%`
            : value;
        return `${name} ${displayValue}`;
    }

    function initialize() {
        ui.renderModelCards(models);
        ui.renderMetricsTable(models);
        ui.renderSelectedMetrics(data.selectedMetrics);
        ui.renderBars("loss-chart", data.lossCurve, "", 1);
        ui.renderBars("f1-chart", data.f1Curve, "germinated", 1);
        ui.renderConfusionMatrix(data.confusionMatrix);
        ui.updateSummary([]);
        renderModelChoice();
        bindEvents();
        updateThresholdLabel();
        loadBackendModels();
        window.addEventListener("resize", ui.syncOverlayToImage);
    }

    function renderModelChoice() {
        const usable = models.filter((model) => model.available);
        const preferred = usable.find(isDetectionModel) || usable[0];
        ui.renderModelOptions(usable, preferred?.id);
        document.getElementById("analyze-btn").disabled = !usable.length;
        updateActiveModelChip();
    }

    function showNotice(message) {
        const notice = document.getElementById("notice");
        notice.textContent = message;
        notice.classList.toggle("hidden", !message);
    }

    function setStatus(text, online) {
        document.getElementById("status-text").textContent = text;
        document.getElementById("status-dot").classList.toggle("offline", !online);
    }

    async function loadBackendModels() {
        try {
            const registry = await window.SeedApi.getModels();
            const available = new Set(registry.models.filter((model) => model.available).map((model) => model.id));
            models = models.map((model) => ({ ...model, available: available.has(model.id) }));
        } catch {
            setStatus("Backend offline", false);
            showNotice("Predictions need the backend: uvicorn src.webapp.api:app. The Model Comparison tab works without it.");
            return;
        }
        renderModelChoice();
        const ready = models.some((model) => model.available);
        setStatus(ready ? "Backend ready" : "No checkpoint", ready);
        if (!models.some((model) => model.available && isDetectionModel(model))) {
            showNotice(
                "The Faster R-CNN checkpoint is not in this copy of the project, so seeds are not found automatically. " +
                "You can still classify seeds one by one with the Custom CNN."
            );
        }
    }

    function bindEvents() {
        document.querySelectorAll(".tab-button").forEach((button) => {
            button.addEventListener("click", () => switchTab(button.dataset.tab));
        });

        const dropzone = document.getElementById("dropzone");
        const fileInput = document.getElementById("file-input");

        document.getElementById("choose-file").addEventListener("click", () => fileInput.click());
        fileInput.addEventListener("change", (event) => {
            if (event.target.files.length) {
                handleFile(event.target.files[0]);
            }
        });

        dropzone.addEventListener("dragover", (event) => {
            event.preventDefault();
            dropzone.classList.add("dragover");
        });
        dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
        dropzone.addEventListener("drop", (event) => {
            event.preventDefault();
            dropzone.classList.remove("dragover");
            if (event.dataTransfer.files.length) {
                handleFile(event.dataTransfer.files[0]);
            }
        });

        document.getElementById("clear-input").addEventListener("click", clearInput);
        document.getElementById("analyze-btn").addEventListener("click", analyzeInput);
        document.getElementById("model-select").addEventListener("change", updateActiveModelChip);
        document.getElementById("confidence-threshold").addEventListener("input", updateThresholdLabel);
        document.getElementById("export-report").addEventListener("click", exportCsv);
        document.getElementById("download-results").addEventListener("click", downloadAnnotatedImage);

        document.getElementById("frame-slider").addEventListener("input", (event) => {
            showVideoFrame(Number(event.target.value) - 1);
        });

        document.getElementById("play-pause").addEventListener("click", togglePlayback);

        bindBoxDrawing(document.getElementById("bounding-boxes"));
        document.getElementById("bounding-boxes").addEventListener("click", (event) => {
            const box = event.target.closest(".bounding-box");
            if (!box) return;
            const seed = activeDetections.find((item) => String(item.id) === box.dataset.seedId);
            if (seed) {
                ui.updateCurrentPrediction(seed);
            }
        });
    }

    function updateActiveModelChip() {
        const model = getSelectedModel();
        document.getElementById("active-model-chip").textContent = model?.name || "No model";
        const cropMode = Boolean(model) && !isDetectionModel(model);
        document.getElementById("crop-hint").classList.toggle("hidden", !cropMode);
        document.getElementById("threshold-control").classList.toggle("hidden", cropMode);
        setDrawing(false);
    }

    function getSelectedModel() {
        const modelId = document.getElementById("model-select").value;
        return models.find((model) => model.id === modelId);
    }

    function switchTab(tab) {
        document.querySelectorAll(".tab-button").forEach((button) => {
            button.classList.toggle("active", button.dataset.tab === tab);
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => panel.classList.remove("active"));
        document.getElementById(`panel-${tab}`).classList.add("active");
    }

    function handleFile(file) {
        clearInput();
        selectedFile = file;
        const fileType = file.type ? file.type.split("/")[0] : "unknown";
        document.getElementById("file-name").textContent = file.name || "selected_input";
        document.getElementById("file-type").textContent = fileType;
        document.getElementById("file-resolution").textContent =
            fileType === "image" ? "uploaded image" : fileType === "video" ? "video frames" : "unsupported";
        document.getElementById("file-frames").textContent =
            fileType === "image" ? "1" : fileType === "video" ? `up to ${maxVideoFrames}` : "--";
        document.getElementById("file-card").classList.remove("hidden");
    }

    function normalizeApiDetections(detections) {
        return detections.map((item, index) => ({
            id: item.id || index + 1,
            state: item.display_state || item.class_name,
            confidence: Math.round(Number(item.score || 0) * 100),
            bbox: item.bbox_percent || { x: 0, y: 0, width: 0, height: 0 },
            pixelBbox: item.bbox || null,
        }));
    }

    async function analyzeInput() {
        if (!selectedFile) {
            showNotice("Choose an image or video file first.");
            return;
        }

        const selectedModel = getSelectedModel();
        showNotice("");
        if (!isDetectionModel(selectedModel)) {
            if (selectedFile.type.startsWith("image/")) {
                showPreview([]);
                setDrawing(true);
            } else {
                showNotice("The Custom CNN works on images. Video analysis needs the Faster R-CNN checkpoint.");
            }
            return;
        }

        document.getElementById("preview-processing").classList.remove("hidden");
        document.getElementById("preview-empty").classList.add("hidden");

        const modelId = selectedModel.id;
        const confidenceThreshold = getConfidenceThreshold();
        try {
            if (selectedFile.type.startsWith("image/")) {
                setProcessingMessage("Analyzing image with Faster R-CNN...");
                const prediction = await window.SeedApi.predictDetections(selectedFile, modelId, confidenceThreshold);
                showPreview(normalizeApiDetections(prediction.detections));
            } else if (selectedFile.type.startsWith("video/")) {
                setProcessingMessage("Sampling video frames...");
                const frames = await analyzeVideoFile(selectedFile, modelId, confidenceThreshold);
                showVideoPreview(frames);
            } else {
                showNotice("Unsupported file type. Use an image or a short video.");
            }
        } catch (error) {
            console.error(error);
            showNotice(error.message);
            if (selectedFile.type.startsWith("image/")) {
                showPreview([]);
            }
        } finally {
            document.getElementById("preview-processing").classList.add("hidden");
            setProcessingMessage("Analyzing frames...");
        }
    }

    async function analyzeVideoFile(file, modelId, confidenceThreshold) {
        const frames = await extractVideoFrames(file);
        const results = [];
        for (const [index, frame] of frames.entries()) {
            setProcessingMessage(`Analyzing frame ${index + 1}/${frames.length}...`);
            const prediction = await window.SeedApi.predictDetections(frame.file, modelId, confidenceThreshold);
            results.push({
                ...frame,
                detections: normalizeApiDetections(prediction.detections),
            });
        }
        return results;
    }

    async function extractVideoFrames(file) {
        const video = await loadVideo(file);
        const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
        const frameCount = Math.min(maxVideoFrames, Math.max(1, Math.ceil(duration)));
        const canvas = document.createElement("canvas");
        const width = video.videoWidth || 640;
        const height = video.videoHeight || 640;
        const context = canvas.getContext("2d");
        canvas.width = width;
        canvas.height = height;

        const frames = [];
        for (let index = 0; index < frameCount; index += 1) {
            const timestamp = Math.min(duration - 0.05, (duration * (index + 0.5)) / frameCount);
            await seekVideo(video, Math.max(0, timestamp));
            context.drawImage(video, 0, 0, width, height);
            const blob = await canvasToBlob(canvas);
            const name = `video_frame_${String(index + 1).padStart(3, "0")}.jpg`;
            frames.push({
                file: new File([blob], name, { type: "image/jpeg" }),
                imageUrl: URL.createObjectURL(blob),
                timestamp,
                width,
                height,
                detections: [],
            });
        }

        URL.revokeObjectURL(video.src);
        return frames;
    }

    function loadVideo(file) {
        return new Promise((resolve, reject) => {
            const video = document.createElement("video");
            video.preload = "metadata";
            video.muted = true;
            video.playsInline = true;
            video.src = URL.createObjectURL(file);
            video.onloadedmetadata = () => resolve(video);
            video.onerror = () => reject(new Error("Cannot load video metadata."));
        });
    }

    function seekVideo(video, time) {
        return new Promise((resolve, reject) => {
            if (Math.abs(video.currentTime - time) < 0.001) {
                requestAnimationFrame(resolve);
                return;
            }
            const cleanup = () => {
                video.removeEventListener("seeked", onSeeked);
                video.removeEventListener("error", onError);
            };
            const onSeeked = () => {
                cleanup();
                resolve();
            };
            const onError = () => {
                cleanup();
                reject(new Error("Cannot seek video frame."));
            };
            video.addEventListener("seeked", onSeeked);
            video.addEventListener("error", onError);
            video.currentTime = time;
        });
    }

    function canvasToBlob(canvas) {
        return new Promise((resolve, reject) => {
            canvas.toBlob((blob) => {
                if (blob) {
                    resolve(blob);
                } else {
                    reject(new Error("Cannot export video frame."));
                }
            }, "image/jpeg", 0.92);
        });
    }

    function showPreview(detections) {
        activeFrameResults = [];
        activeDetections = detections;
        const previewImage = document.getElementById("preview-image");
        previewImage.onload = () => {
            if (selectedFile?.type?.startsWith("image/")) {
                document.getElementById("file-resolution").textContent =
                    `${previewImage.naturalWidth} x ${previewImage.naturalHeight}`;
            }
            ui.syncOverlayToImage();
            ui.renderBoundingBoxes(activeDetections);
        };
        previewImage.src = URL.createObjectURL(selectedFile);
        document.getElementById("preview-empty").classList.add("hidden");
        document.getElementById("preview-content").classList.remove("hidden");
        document.getElementById("timeline-controls").classList.add("hidden");
        document.getElementById("current-frame").textContent = "1";
        document.getElementById("total-frames").textContent = "1";
        document.getElementById("video-results").classList.add("hidden");
        renderDetections();
    }

    function renderDetections() {
        ui.renderBoundingBoxes(activeDetections);
        requestAnimationFrame(ui.syncOverlayToImage);
        ui.updateSummary(activeDetections);
        if (activeDetections.length) {
            ui.updateCurrentPrediction(activeDetections[activeDetections.length - 1]);
        } else {
            ui.resetCurrentPrediction();
        }
        const hasResults = activeDetections.length > 0;
        document.getElementById("export-report").disabled = !hasResults;
        document.getElementById("download-results").disabled = !hasResults;
    }

    function summarizeFrame(frame) {
        const count = (state) => frame.detections.filter((seed) => seed.state === state).length;
        const germinated = count("germinated");
        const total = frame.detections.length;
        return {
            time: `${frame.timestamp.toFixed(1)}s`,
            germinated,
            nonGerminated: count("non_germinated"),
            transition: count("transition"),
            percentage: total ? Math.round((germinated / total) * 100) : 0,
        };
    }

    // Lets the user mark one seed at a time for the crop classifier.
    function setDrawing(enabled) {
        document.getElementById("bounding-boxes").classList.toggle("drawing", enabled);
    }

    function bindBoxDrawing(overlay) {
        let start = null;
        let box = null;
        const position = (event) => {
            const rect = overlay.getBoundingClientRect();
            const clamp = (value) => Math.min(100, Math.max(0, value));
            return {
                x: clamp(((event.clientX - rect.left) / rect.width) * 100),
                y: clamp(((event.clientY - rect.top) / rect.height) * 100),
            };
        };
        const area = (end) => ({
            x: Math.min(start.x, end.x),
            y: Math.min(start.y, end.y),
            width: Math.abs(end.x - start.x),
            height: Math.abs(end.y - start.y),
        });

        overlay.addEventListener("pointerdown", (event) => {
            if (!overlay.classList.contains("drawing") || event.target !== overlay) return;
            event.preventDefault();
            start = position(event);
            box = document.createElement("div");
            box.className = "draw-box";
            overlay.append(box);
            overlay.setPointerCapture(event.pointerId);
        });
        overlay.addEventListener("pointermove", (event) => {
            if (!start) return;
            const { x, y, width, height } = area(position(event));
            Object.assign(box.style, { left: `${x}%`, top: `${y}%`, width: `${width}%`, height: `${height}%` });
        });
        const finish = (event) => {
            if (!start) return;
            const bbox = area(position(event));
            start = null;
            box.remove();
            if (event.type === "pointerup" && bbox.width > 0.8 && bbox.height > 0.8) {
                classifySeed(bbox);
            }
        };
        overlay.addEventListener("pointerup", finish);
        overlay.addEventListener("pointercancel", finish);
    }

    async function classifySeed(bbox) {
        const image = document.getElementById("preview-image");
        const source = selectedFile;
        const pixels = {
            x: Math.round((bbox.x / 100) * image.naturalWidth),
            y: Math.round((bbox.y / 100) * image.naturalHeight),
            width: Math.max(1, Math.round((bbox.width / 100) * image.naturalWidth)),
            height: Math.max(1, Math.round((bbox.height / 100) * image.naturalHeight)),
        };
        const canvas = document.createElement("canvas");
        canvas.width = pixels.width;
        canvas.height = pixels.height;
        canvas.getContext("2d").drawImage(
            image, pixels.x, pixels.y, pixels.width, pixels.height, 0, 0, pixels.width, pixels.height
        );
        try {
            const blob = await canvasToBlob(canvas);
            const result = await window.SeedApi.predictCrop(new File([blob], "seed.jpg"), getSelectedModel().id);
            if (selectedFile !== source) return;
            showNotice("");
            activeDetections = [...activeDetections, {
                id: activeDetections.length + 1,
                state: result.display_state,
                confidence: Math.round(result.confidence * 100),
                bbox,
                pixelBbox: pixels,
            }];
            renderDetections();
        } catch (error) {
            showNotice(error.message);
        }
    }

    function saveBlob(blob, name) {
        const link = document.createElement("a");
        link.href = URL.createObjectURL(blob);
        link.download = name;
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }

    function resultName(extension) {
        return `${selectedFile.name.replace(/\.[^.]+$/, "")}_result.${extension}`;
    }

    function exportCsv() {
        const frames = activeFrameResults.length
            ? activeFrameResults
            : [{ timestamp: "", detections: activeDetections }];
        const rows = [["time_s", "seed_id", "state", "confidence_percent", "x", "y", "width", "height"]];
        frames.forEach((frame) => frame.detections.forEach((seed) => {
            const box = seed.pixelBbox;
            rows.push([
                frame.timestamp === "" ? "" : frame.timestamp.toFixed(2),
                seed.id, seed.state, seed.confidence, box.x, box.y, box.width, box.height,
            ]);
        }));
        saveBlob(new Blob([rows.map((row) => row.join(",")).join("\n")], { type: "text/csv" }), resultName("csv"));
    }

    async function downloadAnnotatedImage() {
        const image = document.getElementById("preview-image");
        const canvas = document.createElement("canvas");
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
        const context = canvas.getContext("2d");
        const colors = getComputedStyle(document.documentElement);
        context.drawImage(image, 0, 0);
        context.lineWidth = Math.max(2, canvas.width / 400);
        context.font = `${Math.max(12, Math.round(canvas.width / 55))}px sans-serif`;
        activeDetections.forEach((seed) => {
            const box = seed.pixelBbox;
            const color = colors.getPropertyValue(`--${seed.state.replace("_", "-")}`).trim();
            context.strokeStyle = color;
            context.fillStyle = color;
            context.strokeRect(box.x, box.y, box.width, box.height);
            context.fillText(`${seed.id}: ${seed.confidence}%`, box.x, Math.max(12, box.y - 4));
        });
        saveBlob(await canvasToBlob(canvas), resultName("jpg"));
    }

    function showVideoPreview(frames) {
        activeFrameResults = frames;
        const summaries = frames.map(summarizeFrame);
        ui.renderBars("germination-chart", summaries.map((item) => item.percentage), "germinated", 100);
        ui.renderFrameSummary(summaries);
        document.getElementById("video-results").classList.remove("hidden");
        const slider = document.getElementById("frame-slider");
        slider.max = String(Math.max(frames.length, 1));
        slider.value = "1";
        document.getElementById("total-frames").textContent = String(frames.length);
        document.getElementById("timeline-controls").classList.toggle("hidden", frames.length <= 1);
        document.getElementById("file-frames").textContent = String(frames.length);
        if (frames[0]) {
            document.getElementById("file-resolution").textContent = `${frames[0].width} x ${frames[0].height}`;
        }
        showVideoFrame(0);
    }

    function showVideoFrame(index) {
        const frame = activeFrameResults[index];
        if (!frame) {
            return;
        }
        activeDetections = frame.detections;
        const previewImage = document.getElementById("preview-image");
        previewImage.onload = () => {
            ui.syncOverlayToImage();
            ui.renderBoundingBoxes(activeDetections);
        };
        previewImage.src = frame.imageUrl;
        document.getElementById("preview-empty").classList.add("hidden");
        document.getElementById("preview-content").classList.remove("hidden");
        document.getElementById("current-frame").textContent = String(index + 1);
        document.getElementById("frame-slider").value = String(index + 1);
        renderDetections();
    }

    function clearInput() {
        selectedFile = null;
        activeDetections = [];
        activeFrameResults = [];
        document.getElementById("file-input").value = "";
        document.getElementById("file-card").classList.add("hidden");
        document.getElementById("preview-empty").classList.remove("hidden");
        document.getElementById("preview-content").classList.add("hidden");
        document.getElementById("timeline-controls").classList.add("hidden");
        document.getElementById("video-results").classList.add("hidden");
        showNotice("");
        setDrawing(false);
        renderDetections();
        stopPlayback();
    }

    function togglePlayback() {
        const icon = document.querySelector("#play-pause i");
        if (playbackTimer) {
            stopPlayback();
            return;
        }
        icon.classList.remove("fa-play");
        icon.classList.add("fa-pause");
        const slider = document.getElementById("frame-slider");
        const speed = Number(document.getElementById("speed-select").value) || 1;
        playbackTimer = setInterval(() => {
            const next = Number(slider.value) + 1;
            if (next > Number(slider.max)) {
                stopPlayback();
                return;
            }
            slider.value = String(next);
            showVideoFrame(next - 1);
        }, 650 / speed);
    }

    function stopPlayback() {
        if (playbackTimer) {
            clearInterval(playbackTimer);
            playbackTimer = null;
        }
        const icon = document.querySelector("#play-pause i");
        icon.classList.remove("fa-pause");
        icon.classList.add("fa-play");
    }

    document.addEventListener("DOMContentLoaded", initialize);
})();
