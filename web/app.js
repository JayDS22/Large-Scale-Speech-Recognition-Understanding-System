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
        detail: $("pipeline-detail"),
        detailTitle: $("detail-title"),
        detailModule: $("detail-module"),
        detailBackend: $("detail-backend"),
        detailTiming: $("detail-timing"),
        detailOutput: $("detail-output"),
        detailClose: $("detail-close"),
    };

    let mediaRecorder = null;
    let recordedChunks = [];
    let timerHandle = null;
    let recordingStart = 0;

    init();

    function init() {
        Pipeline.render();
        checkHealth();
        loadHistory();
        bindRecording();
        bindFileUpload();
        bindPipelineUi();
    }

    function bindPipelineUi() {
        els.detailClose.addEventListener("click", () => {
            els.detail.hidden = true;
            Pipeline.clearSelection();
        });
    }

    async function checkHealth() {
        try {
            const r = await fetch("/api/health");
            const data = await r.json();
            els.healthDot.classList.add("ok");
            els.healthText.textContent = `model: ${data.asr_model} • nlu: ${data.nlu_backend}`;
            Pipeline.applyHealth(data);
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
        Pipeline.reset();
        Pipeline.beginCapture({ filename, size: blob.size });
        try {
            const response = await fetch("/api/transcribe", { method: "POST", body: form });
            if (!response.ok) {
                const detail = await response.text();
                throw new Error(`server error (${response.status}): ${detail}`);
            }
            const data = await response.json();
            Pipeline.applyResult(data);
            renderResult(data);
            await loadHistory();
        } catch (err) {
            Pipeline.markError(err.message);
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

    // --- Interactive pipeline diagram ------------------------------------

    const SVG_NS = "http://www.w3.org/2000/svg";

    const STAGES = [
        { id: "capture",   label: "Capture",   sub: "audio_io",       module: "asr.audio_io",   col: 0, row: 1 },
        { id: "vad",       label: "VAD",       sub: "energy + zcr",   module: "asr.vad",        col: 1, row: 1 },
        { id: "asr",       label: "ASR",       sub: "faster-whisper", module: "asr.transcriber", col: 2, row: 1 },
        { id: "intent",    label: "Intent",    sub: "bart-mnli",      module: "nlu.intent",     col: 3, row: 0 },
        { id: "entities",  label: "Entities",  sub: "bert-ner",       module: "nlu.entities",   col: 3, row: 1 },
        { id: "sentiment", label: "Sentiment", sub: "distilbert",     module: "nlu.sentiment",  col: 3, row: 2 },
        { id: "keywords",  label: "Keywords",  sub: "yake",           module: "nlu.keywords",   col: 4, row: 0 },
        { id: "summary",   label: "Summary",   sub: "distilbart",     module: "nlu.summarizer", col: 4, row: 2 },
        { id: "store",     label: "Store",     sub: "sqlite",         module: "storage.database", col: 5, row: 1 },
    ];

    const EDGES = [
        ["capture", "vad"],
        ["vad", "asr"],
        ["asr", "intent"],
        ["asr", "entities"],
        ["asr", "sentiment"],
        ["entities", "keywords"],
        ["entities", "summary"],
        ["intent", "store"],
        ["entities", "store"],
        ["sentiment", "store"],
        ["keywords", "store"],
        ["summary", "store"],
    ];

    const Pipeline = (() => {
        const NODE_W = 132;
        const NODE_H = 54;
        const COL_X = [40, 200, 360, 530, 700, 870];
        const ROW_Y = [40, 110, 180];

        const state = {
            svg: null,
            edgeLayer: null,
            nodeLayer: null,
            nodes: new Map(),         // id -> { group, rect, dot, timingText }
            edges: new Map(),         // "from->to" -> { line, flow }
            stageState: new Map(),    // id -> { status, timing, output }
            selected: null,
        };

        function render() {
            state.svg = $("pipeline-svg");
            state.edgeLayer = $("edges");
            state.nodeLayer = $("nodes");
            state.edgeLayer.innerHTML = "";
            state.nodeLayer.innerHTML = "";
            state.nodes.clear();
            state.edges.clear();

            // Edges first so nodes overlap them cleanly.
            EDGES.forEach(([from, to]) => drawEdge(from, to));
            STAGES.forEach(drawNode);

            STAGES.forEach((s) => state.stageState.set(s.id, { status: "idle", timing: null, output: null }));
        }

        function center(stage) {
            return {
                x: COL_X[stage.col] + NODE_W / 2,
                y: ROW_Y[stage.row] + NODE_H / 2,
            };
        }

        function drawNode(stage) {
            const g = document.createElementNS(SVG_NS, "g");
            g.setAttribute("class", "node-group");
            g.setAttribute("data-id", stage.id);
            g.setAttribute("transform", `translate(${COL_X[stage.col]} ${ROW_Y[stage.row]})`);

            const rect = document.createElementNS(SVG_NS, "rect");
            rect.setAttribute("class", "node-rect");
            rect.setAttribute("width", String(NODE_W));
            rect.setAttribute("height", String(NODE_H));
            rect.setAttribute("rx", "8");
            g.appendChild(rect);

            const dot = document.createElementNS(SVG_NS, "circle");
            dot.setAttribute("class", "node-dot idle");
            dot.setAttribute("cx", String(NODE_W - 12));
            dot.setAttribute("cy", "12");
            dot.setAttribute("r", "4");
            g.appendChild(dot);

            const label = document.createElementNS(SVG_NS, "text");
            label.setAttribute("class", "node-label");
            label.setAttribute("x", "14");
            label.setAttribute("y", "22");
            label.textContent = stage.label;
            g.appendChild(label);

            const sub = document.createElementNS(SVG_NS, "text");
            sub.setAttribute("class", "node-sub");
            sub.setAttribute("x", "14");
            sub.setAttribute("y", "38");
            sub.textContent = stage.sub;
            g.appendChild(sub);

            const timing = document.createElementNS(SVG_NS, "text");
            timing.setAttribute("class", "node-timing");
            timing.setAttribute("x", "14");
            timing.setAttribute("y", "50");
            timing.textContent = "";
            g.appendChild(timing);

            g.addEventListener("click", () => select(stage.id));

            state.nodeLayer.appendChild(g);
            state.nodes.set(stage.id, { group: g, rect, dot, timingText: timing });
        }

        function drawEdge(fromId, toId) {
            const from = STAGES.find((s) => s.id === fromId);
            const to = STAGES.find((s) => s.id === toId);
            if (!from || !to) return;
            const a = center(from);
            const b = center(to);
            const startX = COL_X[from.col] + NODE_W;
            const startY = a.y;
            const endX = COL_X[to.col];
            const endY = b.y;
            const mid = (startX + endX) / 2;
            const d = `M ${startX} ${startY} C ${mid} ${startY}, ${mid} ${endY}, ${endX} ${endY}`;

            const edge = document.createElementNS(SVG_NS, "path");
            edge.setAttribute("class", "edge");
            edge.setAttribute("d", d);
            edge.setAttribute("marker-end", "url(#arrow)");
            state.edgeLayer.appendChild(edge);

            const flow = document.createElementNS(SVG_NS, "path");
            flow.setAttribute("class", "edge-flow");
            flow.setAttribute("d", d);
            state.edgeLayer.appendChild(flow);

            state.edges.set(`${fromId}->${toId}`, { edge, flow });
        }

        function setStatus(id, status) {
            const node = state.nodes.get(id);
            if (!node) return;
            node.group.classList.remove("active", "done", "error");
            node.dot.classList.remove("idle", "active", "done", "error");
            if (status === "idle") {
                node.dot.classList.add("idle");
            } else {
                node.group.classList.add(status);
                node.dot.classList.add(status);
            }
            const s = state.stageState.get(id) || {};
            s.status = status;
            state.stageState.set(id, s);
        }

        function lightEdges(fromId, lit) {
            state.edges.forEach((value, key) => {
                if (key.startsWith(`${fromId}->`)) {
                    value.edge.classList.toggle("lit", lit);
                    value.flow.classList.toggle("lit", lit);
                }
            });
        }

        function setTiming(id, seconds) {
            const node = state.nodes.get(id);
            if (!node) return;
            node.timingText.textContent = seconds == null ? "" : formatTiming(seconds);
            const s = state.stageState.get(id) || {};
            s.timing = seconds;
            state.stageState.set(id, s);
        }

        function setOutput(id, sample) {
            const s = state.stageState.get(id) || {};
            s.output = sample;
            state.stageState.set(id, s);
            if (state.selected === id) renderDetail(id);
        }

        function formatTiming(seconds) {
            if (seconds < 0.001) return `${(seconds * 1000).toFixed(2)} ms`;
            if (seconds < 1) return `${(seconds * 1000).toFixed(0)} ms`;
            return `${seconds.toFixed(2)} s`;
        }

        function reset() {
            STAGES.forEach((s) => {
                setStatus(s.id, "idle");
                setTiming(s.id, null);
                setOutput(s.id, null);
            });
            state.edges.forEach((v) => {
                v.edge.classList.remove("lit");
                v.flow.classList.remove("lit");
            });
        }

        function beginCapture(meta) {
            setStatus("capture", "active");
            lightEdges("capture", true);
            setOutput("capture", meta ? `file: ${meta.filename}\nbytes: ${meta.size}` : null);

            // ASR is the long-running step; show it pulsing while the request is in flight.
            setTimeout(() => {
                setStatus("capture", "done");
                lightEdges("capture", false);
                setStatus("vad", "done");
                lightEdges("vad", true);
                setStatus("asr", "active");
            }, 250);
        }

        function applyResult(data) {
            const t = data.transcription || {};
            const nlu = data.nlu || {};

            lightEdges("vad", false);
            setStatus("capture", "done");
            setStatus("vad", "done");
            setStatus("asr", "done");
            setTiming("asr", t.inference_seconds ?? null);
            setOutput("asr", t.text || "(empty)");

            lightEdges("asr", true);
            const nluIds = ["intent", "entities", "sentiment", "keywords", "summary"];
            nluIds.forEach((id) => setStatus(id, "active"));

            // Animate the fan-out briefly, then mark completed with their outputs.
            setTimeout(() => {
                lightEdges("asr", false);
                setStatus("intent", "done");
                setOutput("intent", JSON.stringify(nlu.intent || {}, null, 2));
                setStatus("entities", "done");
                setOutput("entities", JSON.stringify(nlu.entities || [], null, 2));
                setStatus("sentiment", "done");
                setOutput("sentiment", JSON.stringify(nlu.sentiment || {}, null, 2));
                setStatus("keywords", "done");
                setOutput("keywords", JSON.stringify(nlu.keywords || [], null, 2));
                setStatus("summary", "done");
                setOutput("summary", nlu.summary || "(no summary)");

                ["intent", "entities", "sentiment", "keywords", "summary"].forEach((id) =>
                    lightEdges(id, true),
                );
                setStatus("store", "active");

                setTimeout(() => {
                    ["intent", "entities", "sentiment", "keywords", "summary"].forEach((id) =>
                        lightEdges(id, false),
                    );
                    setStatus("store", "done");
                    setOutput("store", `id: ${data.id}\nsource: ${data.source}`);
                }, 450);
            }, 350);
        }

        function markError(message) {
            STAGES.forEach((s) => {
                const cur = state.stageState.get(s.id);
                if (cur && cur.status === "active") setStatus(s.id, "error");
            });
            setOutput("store", message);
        }

        function applyHealth(health) {
            const asr = state.nodes.get("asr");
            if (asr) asr.group.querySelector(".node-sub").textContent = `whisper:${health.asr_model}`;
            const intent = state.nodes.get("intent");
            if (intent && health.nlu_backend === "rules") {
                ["intent", "entities", "sentiment", "summary"].forEach((id) => {
                    const n = state.nodes.get(id);
                    if (n) n.group.querySelector(".node-sub").textContent = "rules";
                });
            }
        }

        function select(id) {
            if (state.selected === id) {
                clearSelection();
                els.detail.hidden = true;
                return;
            }
            state.selected = id;
            state.nodes.forEach((node, key) => node.group.classList.toggle("selected", key === id));
            renderDetail(id);
            els.detail.hidden = false;
        }

        function clearSelection() {
            state.selected = null;
            state.nodes.forEach((node) => node.group.classList.remove("selected"));
        }

        function renderDetail(id) {
            const stage = STAGES.find((s) => s.id === id);
            const data = state.stageState.get(id) || {};
            if (!stage) return;
            els.detailTitle.textContent = stage.label;
            els.detailModule.textContent = `speech_understanding.${stage.module}`;
            els.detailBackend.textContent = stage.sub;
            els.detailTiming.textContent =
                data.timing != null ? formatTiming(data.timing) : data.status === "idle" ? "n/a" : data.status;
            els.detailOutput.textContent = data.output || "no output captured yet";
        }

        return {
            render,
            reset,
            beginCapture,
            applyResult,
            applyHealth,
            markError,
            clearSelection,
        };
    })();
})();
