(() => {
    "use strict";

    const $ = (id) => document.getElementById(id);
    const els = {
        record: $("record-btn"),
        stop: $("stop-btn"),
        timer: $("record-timer"),
        drop: $("drop-zone"),
        file: $("file-input"),
        reference: $("reference"),
        results: $("results-card"),
        transcript: $("transcript-text"),
        metrics: $("metrics"),
        intent: $("intent"),
        sentiment: $("sentiment"),
        summary: $("summary"),
        entities: $("entities"),
        keywords: $("keywords"),
        history: $("history-body"),
        healthDot: $("health-dot"),
        healthText: $("health-text"),
    };

    let mediaRecorder = null;
    let recordedChunks = [];
    let timerHandle = null;
    let recordingStart = 0;

    init();

    function init() {
        checkHealth();
        loadHistory();
        bindRecording();
        bindFileUpload();
    }

    async function checkHealth() {
        try {
            const r = await fetch("/api/health");
            const data = await r.json();
            els.healthDot.classList.add("ok");
            els.healthText.textContent = `model: ${data.asr_model} • nlu: ${data.nlu_backend}`;
        } catch (err) {
            els.healthDot.classList.add("err");
            els.healthText.textContent = "offline";
        }
    }

    function bindRecording() {
        els.record.addEventListener("click", startRecording);
        els.stop.addEventListener("click", stopRecording);
    }

    async function startRecording() {
        if (!navigator.mediaDevices?.getUserMedia) {
            alert("This browser does not support microphone capture.");
            return;
        }
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            recordedChunks = [];
            const options = { mimeType: pickMimeType() };
            mediaRecorder = new MediaRecorder(stream, options);
            mediaRecorder.ondataavailable = (event) => {
                if (event.data && event.data.size > 0) recordedChunks.push(event.data);
            };
            mediaRecorder.onstop = async () => {
                stream.getTracks().forEach((t) => t.stop());
                const blob = new Blob(recordedChunks, { type: options.mimeType || "audio/webm" });
                await submitBlob(blob, `recording.${extensionForMime(options.mimeType)}`);
            };
            mediaRecorder.start();
            recordingStart = Date.now();
            updateTimer();
            timerHandle = setInterval(updateTimer, 250);
            els.record.classList.add("recording");
            els.record.textContent = "Recording";
            els.record.disabled = true;
            els.stop.disabled = false;
        } catch (err) {
            alert("Microphone permission denied or unavailable.");
            console.error(err);
        }
    }

    function stopRecording() {
        if (mediaRecorder && mediaRecorder.state !== "inactive") mediaRecorder.stop();
        clearInterval(timerHandle);
        els.timer.textContent = "0:00";
        els.record.classList.remove("recording");
        els.record.textContent = "Record";
        els.record.disabled = false;
        els.stop.disabled = true;
    }

    function updateTimer() {
        const seconds = Math.floor((Date.now() - recordingStart) / 1000);
        const m = Math.floor(seconds / 60);
        const s = seconds % 60;
        els.timer.textContent = `${m}:${s.toString().padStart(2, "0")}`;
    }

    function pickMimeType() {
        const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
        for (const c of candidates) {
            if (MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(c)) return c;
        }
        return "";
    }
    function extensionForMime(mime) {
        if (!mime) return "webm";
        if (mime.startsWith("audio/webm")) return "webm";
        if (mime.startsWith("audio/ogg")) return "ogg";
        if (mime.startsWith("audio/mp4")) return "m4a";
        if (mime.startsWith("audio/wav")) return "wav";
        return "audio";
    }

    function bindFileUpload() {
        els.file.addEventListener("change", (e) => {
            const file = e.target.files?.[0];
            if (file) submitBlob(file, file.name);
            els.file.value = "";
        });
        ["dragenter", "dragover"].forEach((ev) =>
            els.drop.addEventListener(ev, (e) => {
                e.preventDefault();
                e.stopPropagation();
                els.drop.classList.add("dragging");
            }),
        );
        ["dragleave", "drop"].forEach((ev) =>
            els.drop.addEventListener(ev, (e) => {
                e.preventDefault();
                e.stopPropagation();
                els.drop.classList.remove("dragging");
            }),
        );
        els.drop.addEventListener("drop", (e) => {
            const file = e.dataTransfer?.files?.[0];
            if (file) submitBlob(file, file.name);
        });
    }

    async function submitBlob(blob, filename) {
        const form = new FormData();
        form.append("audio", blob, filename);
        const reference = els.reference.value.trim();
        if (reference) form.append("reference", reference);

        setLoading(true);
        try {
            const response = await fetch("/api/transcribe", { method: "POST", body: form });
            if (!response.ok) {
                const detail = await response.text();
                throw new Error(`server error (${response.status}): ${detail}`);
            }
            const data = await response.json();
            renderResult(data);
            await loadHistory();
        } catch (err) {
            alert(err.message);
            console.error(err);
        } finally {
            setLoading(false);
        }
    }

    function setLoading(isLoading) {
        els.record.disabled = isLoading;
        if (isLoading) {
            els.healthText.textContent = "processing...";
        } else {
            checkHealth();
        }
    }

    function renderResult(data) {
        els.results.hidden = false;
        els.transcript.textContent = data.transcription?.text || "(no speech detected)";
        const t = data.transcription || {};
        const metric = (label, value) => `<span><b>${label}</b> ${value}</span>`;
        const parts = [
            metric("duration", `${(t.duration || 0).toFixed(2)}s`),
            metric("rtf", (t.rtf || 0).toFixed(3)),
            metric("language", t.language || "n/a"),
            metric("model", t.model || "n/a"),
        ];
        if (data.wer !== null && data.wer !== undefined) {
            parts.push(metric("WER", data.wer.toFixed(4)));
        }
        els.metrics.innerHTML = parts.join("");

        const nlu = data.nlu || {};
        els.intent.textContent = nlu.intent
            ? `${nlu.intent.label} (${(nlu.intent.score || 0).toFixed(2)})`
            : "n/a";
        els.summary.textContent = nlu.summary || "(none)";

        const s = nlu.sentiment?.label || "NEUTRAL";
        const sentimentClass =
            s === "POSITIVE" ? "sentiment-pos" : s === "NEGATIVE" ? "sentiment-neg" : "sentiment-neu";
        els.sentiment.className = sentimentClass;
        els.sentiment.textContent = `${s} (${(nlu.sentiment?.score || 0).toFixed(2)})`;

        els.entities.innerHTML = "";
        (nlu.entities || []).slice(0, 24).forEach((ent) => {
            const li = document.createElement("li");
            li.innerHTML = `<span class="tag">${ent.label}</span>${ent.text}`;
            els.entities.appendChild(li);
        });
        if (!(nlu.entities || []).length) {
            const li = document.createElement("li");
            li.className = "muted";
            li.textContent = "none";
            els.entities.appendChild(li);
        }

        els.keywords.innerHTML = "";
        (nlu.keywords || []).slice(0, 12).forEach((kw) => {
            const li = document.createElement("li");
            li.textContent = kw.text;
            els.keywords.appendChild(li);
        });
        if (!(nlu.keywords || []).length) {
            const li = document.createElement("li");
            li.className = "muted";
            li.textContent = "none";
            els.keywords.appendChild(li);
        }
    }

    async function loadHistory() {
        try {
            const r = await fetch("/api/transcripts?limit=20");
            const data = await r.json();
            renderHistory(data.items || []);
        } catch (err) {
            console.warn("history fetch failed", err);
        }
    }

    function renderHistory(items) {
        if (!items.length) {
            els.history.innerHTML = `<tr><td colspan="4" class="muted">No transcripts yet.</td></tr>`;
            return;
        }
        els.history.innerHTML = items
            .map((it) => {
                const date = new Date(it.created_at * 1000).toLocaleString();
                const text = (it.text || "").slice(0, 140);
                return `<tr>
                    <td>${date}</td>
                    <td>${escapeHtml(it.source)}</td>
                    <td>${(it.duration || 0).toFixed(1)}s</td>
                    <td>${escapeHtml(text)}</td>
                </tr>`;
            })
            .join("");
    }

    function escapeHtml(s) {
        return String(s || "").replace(/[&<>"']/g, (c) => ({
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;",
        }[c]));
    }
})();
