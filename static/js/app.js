/**
 * Fitness Trainer — Minimalist UI Controller
 */
(() => {
  const state = {
    ws: null,
    wsConnected: false,
    awaitingReply: false,
    lastSentAt: 0,

    mode: "webcam", // 'webcam' | 'video' | 'simulate'
    webcamRunning: false,
    simRunning: false,
    mediaStream: null,
    uploadedFile: null,

    exercises: [],
    connections: [],
    samples: [],
    currentExerciseId: "bicep_curl",
    modelVariant: "lite",
    mirrorWebcam: true,
    faultMode: false,
    voiceEnabled: true,

    latestKeypoints: [],
    latestAnalysis: null,
    historyData: [],

    frameCounter: 0,
    fpsLastCheck: performance.now(),
    rafId: null,
    simTimer: null,
    lastSpokenWarningAt: 0,
  };

  const el = {
    exercisePills: document.getElementById("exercisePills"),
    btnVoice: document.getElementById("btnVoice"),

    btnModeWebcam: document.getElementById("btnModeWebcam"),
    btnModeVideo: document.getElementById("btnModeVideo"),
    btnModeSim: document.getElementById("btnModeSim"),

    optWebcam: document.getElementById("optWebcam"),
    optVideo: document.getElementById("optVideo"),
    optSim: document.getElementById("optSim"),

    chkMirror: document.getElementById("chkMirror"),
    videoFileInput: document.getElementById("videoFileInput"),
    sampleSelect: document.getElementById("sampleSelect"),
    btnLoadSample: document.getElementById("btnLoadSample"),
    chkFaultMode: document.getElementById("chkFaultMode"),

    videoElement: document.getElementById("videoElement"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    captureCanvas: document.getElementById("captureCanvas"),
    welcomeOverlay: document.getElementById("welcomeOverlay"),
    btnStartMain: document.getElementById("btnStartMain"),
    btnTryDemo: document.getElementById("btnTryDemo"),
    feedbackPill: document.getElementById("feedbackPill"),
    feedbackText: document.getElementById("feedbackText"),
    btnStopSource: document.getElementById("btnStopSource"),

    activeExName: document.getElementById("activeExName"),
    activeStage: document.getElementById("activeStage"),
    repValue: document.getElementById("repValue"),
    repLabel: document.getElementById("repLabel"),
    romText: document.getElementById("romText"),
    romBar: document.getElementById("romBar"),
    angleVal: document.getElementById("angleVal"),
    scoreVal: document.getElementById("scoreVal"),
    calVal: document.getElementById("calVal"),
    tipText: document.getElementById("tipText"),

    btnReset: document.getElementById("btnReset"),
    btnSave: document.getElementById("btnSave"),

    btnToggleDrawer: document.getElementById("btnToggleDrawer"),
    drawerContent: document.getElementById("drawerContent"),
    drawerArrow: document.getElementById("drawerArrow"),
    fpsInfo: document.getElementById("fpsInfo"),
    angleChartCanvas: document.getElementById("angleChartCanvas"),
    modelSelect: document.getElementById("modelSelect"),
    telJoints: document.getElementById("telJoints"),
    telConf: document.getElementById("telConf"),
    telMath: document.getElementById("telMath"),
    btnScreenshot: document.getElementById("btnScreenshot"),
    btnExportVideo: document.getElementById("btnExportVideo"),
    exportStatus: document.getElementById("exportStatus"),
    historyBody: document.getElementById("historyBody"),
    btnExportCsv: document.getElementById("btnExportCsv"),
    btnClearHistory: document.getElementById("btnClearHistory"),
  };

  function simplifyStage(rawStage) {
    const s = String(rawStage || "").toUpperCase();
    if (s.includes("ANGKAT") || s.includes("DORONG") || s.includes("NAIK")) return "Angkat";
    if (s.includes("TURUN")) return "Turun";
    if (s.includes("PUNCAK") || s.includes("BAWAH") || s.includes("TAHAN")) return "Tahan";
    if (s.includes("SELESAI")) return "Bagus!";
    if (s.includes("KOREKSI")) return "Perbaiki";
    return "Siap";
  }

  async function init() {
    bindEvents();
    await fetchCatalog();
    await fetchHistory();
    connectWebSocket();
    drawAngleChart([]);
  }

  async function fetchCatalog() {
    try {
      const res = await fetch("/api/exercises");
      const data = await res.json();
      state.exercises = data.exercises || [];
      state.connections = data.connections || [];
      state.samples = data.samples || [];
      renderExercisePills();
      renderSamples();
    } catch (e) {
      console.error(e);
    }
  }

  function renderExercisePills() {
    el.exercisePills.innerHTML = "";
    state.exercises.forEach((ex) => {
      const btn = document.createElement("button");
      btn.className = `ex-pill ${ex.id === state.currentExerciseId ? "active" : ""}`;
      btn.textContent = ex.name.replace(" (Tahan Postur)", "");
      btn.addEventListener("click", () => selectExercise(ex.id));
      el.exercisePills.appendChild(btn);
    });
    updateExerciseMeta();
  }

  function renderSamples() {
    el.sampleSelect.innerHTML = state.samples
      .map((s) => `<option value="${s.url}">${s.label}</option>`)
      .join("");
  }

  function selectExercise(id) {
    state.currentExerciseId = id;
    renderExercisePills();
    sendWs({ type: "config", exercise: id, model: state.modelVariant });
  }

  function updateExerciseMeta() {
    const ex = state.exercises.find((e) => e.id === state.currentExerciseId);
    if (!ex) return;
    el.activeExName.textContent = ex.name.replace(" (Tahan Postur)", "");
    el.tipText.textContent = ex.tips;
    el.repLabel.textContent = ex.is_isometric ? "Detik Plank Lurus" : "Repetisi";
  }

  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
    state.ws = ws;

    ws.onopen = () => {
      state.wsConnected = true;
      state.awaitingReply = false;
      sendWs({ type: "config", exercise: state.currentExerciseId, model: state.modelVariant });
    };

    ws.onmessage = (ev) => {
      state.awaitingReply = false;
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "result") handleCvResult(msg);
      } catch (_) {}
    };

    ws.onclose = () => {
      state.wsConnected = false;
      setTimeout(connectWebSocket, 1500);
    };
  }

  function sendWs(payload) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify(payload));
    }
  }

  // -------------------------------------------------------------------
  // SUMBER VIDEO & KONTROL SEDERHANA
  // -------------------------------------------------------------------
  function setModeUI(mode) {
    state.mode = mode;
    el.btnModeWebcam.classList.toggle("active", mode === "webcam");
    el.btnModeVideo.classList.toggle("active", mode === "video");
    el.btnModeSim.classList.toggle("active", mode === "simulate");

    el.optWebcam.classList.toggle("hidden", mode !== "webcam");
    el.optVideo.classList.toggle("hidden", mode !== "video");
    el.optSim.classList.toggle("hidden", mode !== "simulate");
  }

  function stopAll(showWelcome = true) {
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }
    state.webcamRunning = false;

    el.videoElement.pause();
    el.videoElement.removeAttribute("src");
    el.videoElement.srcObject = null;
    el.videoElement.controls = false;

    if (state.simTimer) {
      clearInterval(state.simTimer);
      state.simTimer = null;
    }
    state.simRunning = false;

    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    state.awaitingReply = false;

    const ctx = el.overlayCanvas.getContext("2d");
    ctx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);

    if (showWelcome) {
      el.welcomeOverlay.classList.remove("hidden");
      el.feedbackPill.classList.add("hidden");
      el.btnStopSource.classList.add("hidden");
    }
  }

  async function startWebcam() {
    stopAll(false);
    setModeUI("webcam");

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 } },
        audio: false,
      });
      state.mediaStream = stream;
      state.webcamRunning = true;

      el.videoElement.srcObject = stream;
      el.videoElement.muted = true;
      el.videoElement.classList.toggle("mirrored", state.mirrorWebcam);
      await el.videoElement.play();

      el.welcomeOverlay.classList.add("hidden");
      el.feedbackPill.classList.remove("hidden");
      el.btnStopSource.classList.remove("hidden");

      sendWs({ type: "reset" });
      pumpFrames();
    } catch (err) {
      stopAll(true);
      alert("Kamera tidak dapat diakses: " + err.message + "\nSilakan coba Demo Otomatis atau Video (.mp4).");
    }
  }

  function startVideoUrl(url, fileObj = null) {
    stopAll(false);
    setModeUI("video");

    state.uploadedFile = fileObj;
    el.btnExportVideo.disabled = !fileObj;

    el.videoElement.classList.remove("mirrored");
    el.videoElement.src = url;
    el.videoElement.loop = true;
    el.videoElement.muted = true;
    el.videoElement.controls = true;

    el.welcomeOverlay.classList.add("hidden");
    el.feedbackPill.classList.remove("hidden");
    el.btnStopSource.classList.remove("hidden");

    sendWs({ type: "reset" });
    el.videoElement.play().then(pumpFrames).catch(pumpFrames);
  }

  function startDemo() {
    stopAll(false);
    setModeUI("simulate");

    state.simRunning = true;
    el.welcomeOverlay.classList.add("hidden");
    el.feedbackPill.classList.remove("hidden");
    el.btnStopSource.classList.remove("hidden");

    sendWs({ type: "reset" });
    state.simTimer = setInterval(() => {
      if (!state.wsConnected || state.awaitingReply) return;
      state.awaitingReply = true;
      state.lastSentAt = performance.now();
      sendWs({ type: "simulate_tick", fault_mode: state.faultMode });
    }, 36);
  }

  function pumpFrames() {
    const loop = () => {
      if (state.mode === "webcam" && !state.webcamRunning) return;
      if (state.mode === "simulate") return;

      const vid = el.videoElement;
      const now = performance.now();
      if (state.awaitingReply && now - state.lastSentAt > 450) {
        state.awaitingReply = false;
      }

      if (
        state.wsConnected &&
        !state.awaitingReply &&
        vid.readyState >= 2 &&
        !vid.paused &&
        !vid.ended &&
        vid.videoWidth > 0
      ) {
        const scale = Math.min(1, 560 / Math.max(vid.videoWidth, vid.videoHeight));
        const cw = Math.max(160, Math.round(vid.videoWidth * scale));
        const ch = Math.max(120, Math.round(vid.videoHeight * scale));

        if (el.captureCanvas.width !== cw || el.captureCanvas.height !== ch) {
          el.captureCanvas.width = cw;
          el.captureCanvas.height = ch;
        }

        const cctx = el.captureCanvas.getContext("2d");
        cctx.save();
        if (state.mode === "webcam" && state.mirrorWebcam) {
          cctx.translate(cw, 0);
          cctx.scale(-1, 1);
        }
        cctx.drawImage(vid, 0, 0, cw, ch);
        cctx.restore();

        state.awaitingReply = true;
        state.lastSentAt = now;
        sendWs({ type: "frame", image: el.captureCanvas.toDataURL("image/jpeg", 0.72) });
      }
      state.rafId = requestAnimationFrame(loop);
    };
    state.rafId = requestAnimationFrame(loop);
  }

  // -------------------------------------------------------------------
  // RENDER SKELETON & ANGKA UTAMA
  // -------------------------------------------------------------------
  function getContentBox(canvasW, canvasH, mediaW, mediaH) {
    if (!mediaW || !mediaH) return { x: 0, y: 0, w: canvasW, h: canvasH };
    const cRatio = canvasW / canvasH;
    const mRatio = mediaW / mediaH;
    if (mRatio > cRatio) {
      const w = canvasW;
      const h = canvasW / mRatio;
      return { x: 0, y: (canvasH - h) * 0.5, w, h };
    }
    const h = canvasH;
    const w = canvasH * mRatio;
    return { x: (canvasW - w) * 0.5, y: 0, w, h };
  }

  function handleCvResult(msg) {
    state.latestKeypoints = msg.keypoints || [];
    state.latestAnalysis = msg.analysis || null;

    state.frameCounter += 1;
    const now = performance.now();
    if (now - state.fpsLastCheck >= 700) {
      const fps = Math.round((state.frameCounter * 1000) / (now - state.fpsLastCheck));
      state.frameCounter = 0;
      state.fpsLastCheck = now;
      el.fpsInfo.textContent = `${fps} FPS • ${msg.inference_ms ?? 0} ms`;
    }

    drawSkeleton(state.latestKeypoints, state.latestAnalysis, Boolean(msg.simulated));
    if (state.latestAnalysis) {
      updateUI(state.latestAnalysis);
      if (!el.drawerContent.classList.contains("hidden")) {
        drawAngleChart(state.latestAnalysis.angle_history || []);
      }
      speakFeedback(state.latestAnalysis);
    }
  }

  function drawSkeleton(keypoints, analysis, isSimulated) {
    const canvas = el.overlayCanvas;
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || 640;
    const cssH = canvas.clientHeight || 400;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssW, cssH);

    if (isSimulated) {
      ctx.fillStyle = "#080d1a";
      ctx.fillRect(0, 0, cssW, cssH);
    }

    const mediaW = isSimulated ? 640 : el.videoElement.videoWidth;
    const mediaH = isSimulated ? 480 : el.videoElement.videoHeight;
    const box = getContentBox(cssW, cssH, mediaW, mediaH);

    const kpMap = new Map();
    keypoints.forEach((k) => {
      kpMap.set(k.id, { x: box.x + k.x * box.w, y: box.y + k.y * box.h, v: k.v });
    });

    if (!kpMap.size) {
      ctx.restore();
      return;
    }

    const status = analysis ? analysis.feedback_status : "info";
    const accent =
      status === "good" ? "#34d399" : status === "warning" ? "#f59e0b" : status === "error" ? "#f43f5e" : "#38bdf8";

    if (isSimulated && kpMap.has(0)) {
      const head = kpMap.get(0);
      ctx.beginPath();
      ctx.arc(head.x, head.y, 19, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
      ctx.lineWidth = 2.2;
      ctx.stroke();
    }

    ctx.lineCap = "round";
    state.connections.forEach(([ia, ib]) => {
      const a = kpMap.get(ia);
      const b = kpMap.get(ib);
      if (!a || !b || a.v < 0.3 || b.v < 0.3) return;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(226, 232, 240, 0.6)";
      ctx.stroke();
    });

    const activeJoints = (analysis && analysis.active_joints) || [];
    if (activeJoints.length === 3) {
      const [ia, ib, ic] = activeJoints;
      const a = kpMap.get(ia);
      const b = kpMap.get(ib);
      const c = kpMap.get(ic);
      if (a && b && c) {
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.lineTo(c.x, c.y);
        ctx.lineWidth = 5;
        ctx.strokeStyle = accent;
        ctx.stroke();

        // Busur sudut bersih pada titik sendi B
        const ang1 = Math.atan2(a.y - b.y, a.x - b.x);
        const ang2 = Math.atan2(c.y - b.y, c.x - b.x);
        let diff = ang2 - ang1;
        while (diff <= -Math.PI) diff += Math.PI * 2;
        while (diff > Math.PI) diff -= Math.PI * 2;

        ctx.beginPath();
        ctx.moveTo(b.x, b.y);
        ctx.arc(b.x, b.y, 26, ang1, ang1 + diff, diff < 0);
        ctx.closePath();
        ctx.fillStyle = status === "error" ? "rgba(244, 63, 94, 0.25)" : "rgba(52, 211, 153, 0.24)";
        ctx.fill();

        const degText = `${Math.round(analysis.primary_angle)}°`;
        ctx.font = "bold 13px 'Segoe UI', sans-serif";
        const tw = ctx.measureText(degText).width;
        const lx = Math.min(cssW - tw - 20, Math.max(10, b.x + 14));
        const ly = Math.max(26, b.y - 12);
        ctx.fillStyle = "rgba(11, 17, 32, 0.88)";
        ctx.beginPath();
        ctx.roundRect(lx - 6, ly - 15, tw + 12, 20, 6);
        ctx.fill();
        ctx.fillStyle = accent;
        ctx.fillText(degText, lx, ly);
      }
    }

    const activeSet = new Set(activeJoints);
    kpMap.forEach((pt, idx) => {
      if (idx < 11 && idx !== 0) return;
      if (pt.v < 0.3) return;
      const isAct = activeSet.has(idx);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, isAct ? 6 : 3.8, 0, Math.PI * 2);
      ctx.fillStyle = isAct ? accent : "#f8fafc";
      ctx.fill();
    });

    ctx.restore();
  }

  function updateUI(a) {
    el.activeStage.textContent = simplifyStage(a.stage);
    el.feedbackText.textContent = a.feedback || "";
    el.feedbackPill.className = `feedback-pill ${a.feedback_status || "info"}`;

    if (a.is_isometric) {
      el.repValue.textContent = a.hold_seconds.toFixed(1);
    } else {
      el.repValue.textContent = a.rep_count;
    }

    const rom = Math.round(a.rom_percent || 0);
    el.romText.textContent = `${rom}%`;
    el.romBar.style.width = `${rom}%`;

    el.angleVal.textContent = Math.round(a.primary_angle || 0);
    el.scoreVal.textContent = a.form_score || 0;
    el.calVal.textContent = Number(a.calories || 0).toFixed(1);

    // Data teknis laci bawah
    el.telJoints.textContent = (a.active_joint_names || []).join(" - ") || "-";
    el.telConf.textContent = `${a.confidence ?? 0}%`;
    const vm = a.vector_math || {};
    el.telMath.textContent = `${vm.dot ?? 0} | ${vm.cos_theta ?? 1}`;
  }

  function drawAngleChart(values) {
    const canvas = el.angleChartCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.fillStyle = "#64748b";
    ctx.font = "10px sans-serif";
    [60, 120, 180].forEach((deg) => {
      const y = h - (deg / 185) * (h - 16) - 6;
      ctx.beginPath();
      ctx.moveTo(26, y);
      ctx.lineTo(w - 6, y);
      ctx.stroke();
      ctx.fillText(`${deg}°`, 2, y + 3);
    });

    if (!values || values.length < 2) return;
    const plotW = w - 34;
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = 28 + (i / Math.max(1, values.length - 1)) * plotW;
      const y = h - (Math.min(185, Math.max(0, v)) / 185) * (h - 16) - 6;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 2.2;
    ctx.stroke();
  }

  function speakFeedback(a) {
    if (!state.voiceEnabled || !("speechSynthesis" in window)) return;
    if (a.voice_cue) {
      speakId(a.voice_cue);
      return;
    }
    const now = performance.now();
    if (a.feedback_status === "error" && now - state.lastSpokenWarningAt > 6500 && a.feedback) {
      state.lastSpokenWarningAt = now;
      speakId(a.feedback);
    }
  }

  function speakId(txt) {
    try {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(txt);
      u.lang = "id-ID";
      u.rate = 1.08;
      window.speechSynthesis.speak(u);
    } catch (_) {}
  }

  // -------------------------------------------------------------------
  // RIWAYAT & EKSPOR
  // -------------------------------------------------------------------
  async function fetchHistory() {
    try {
      const res = await fetch("/api/history");
      const data = await res.json();
      state.historyData = data.history || [];
      renderHistory();
    } catch (_) {}
  }

  function renderHistory() {
    if (!state.historyData.length) {
      el.historyBody.innerHTML = `<tr><td colspan="4" class="muted-center">Belum ada riwayat</td></tr>`;
      return;
    }
    el.historyBody.innerHTML = state.historyData
      .map((r) => {
        const hasil = r.is_isometric ? `${r.hold_seconds} dtk` : `${r.rep_count} rep`;
        return `<tr>
          <td><strong>${r.exercise_name}</strong></td>
          <td>${hasil}</td>
          <td>${r.avg_form_score}%</td>
          <td>${Number(r.calories).toFixed(1)}</td>
        </tr>`;
      })
      .join("");
  }

  async function saveSession() {
    const a = state.latestAnalysis;
    if (!a) return;
    const modeName = state.mode === "webcam" ? "Kamera" : state.mode === "video" ? "Video" : "Demo";
    const res = await fetch("/api/history", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "add",
        exercise_name: a.exercise_name,
        mode: modeName,
        rep_count: a.rep_count,
        hold_seconds: a.hold_seconds,
        is_isometric: a.is_isometric,
        avg_form_score: a.avg_form_score,
        calories: a.calories,
        duration_sec: a.elapsed_sec,
      }),
    });
    const data = await res.json();
    state.historyData = data.history || [];
    renderHistory();
    el.btnSave.textContent = "Tersimpan!";
    setTimeout(() => {
      el.btnSave.textContent = "Simpan Hasil";
    }, 1200);
  }

  function takeScreenshot() {
    const out = document.createElement("canvas");
    const w = el.overlayCanvas.width || 960;
    const h = el.overlayCanvas.height || 540;
    out.width = w;
    out.height = h;
    const ctx = out.getContext("2d");
    ctx.fillStyle = "#060a14";
    ctx.fillRect(0, 0, w, h);

    if (state.mode !== "simulate" && el.videoElement.readyState >= 2) {
      const box = getContentBox(w, h, el.videoElement.videoWidth, el.videoElement.videoHeight);
      ctx.save();
      if (state.mode === "webcam" && state.mirrorWebcam) {
        ctx.translate(box.x * 2 + box.w, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(el.videoElement, box.x, box.y, box.w, box.h);
      ctx.restore();
    }
    ctx.drawImage(el.overlayCanvas, 0, 0, w, h);

    const link = document.createElement("a");
    link.download = `fitness_trainer_${state.currentExerciseId}.png`;
    link.href = out.toDataURL("image/png");
    link.click();
  }

  async function exportVideo() {
    if (!state.uploadedFile) return;
    el.btnExportVideo.disabled = true;
    el.exportStatus.classList.remove("hidden");
    el.exportStatus.textContent = "Memproses video dengan Computer Vision...";

    const form = new FormData();
    form.append("video", state.uploadedFile);
    form.append("exercise", state.currentExerciseId);
    form.append("model", state.modelVariant);

    try {
      const res = await fetch("/api/export_video", { method: "POST", body: form });
      const data = await res.json();
      if (data.download_url) {
        el.exportStatus.innerHTML = `Selesai! <a href="${data.download_url}" download style="color:#34d399;font-weight:700;">Klik Unduh Video (.mp4)</a>`;
      } else {
        el.exportStatus.textContent = data.error || "Gagal memproses video";
      }
    } catch (e) {
      el.exportStatus.textContent = "Gagal: " + e.message;
    } finally {
      el.btnExportVideo.disabled = false;
    }
  }

  function exportCsv() {
    if (!state.historyData.length) return;
    const rows = [
      ["Waktu", "Gerakan", "Repetisi", "Detik_Plank", "Skor_Postur", "Kalori"],
      ...state.historyData.map((r) => [
        r.timestamp,
        r.exercise_name,
        r.rep_count,
        r.hold_seconds,
        r.avg_form_score,
        r.calories,
      ]),
    ];
    const blob = new Blob([rows.map((r) => r.join(",")).join("\n")], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "riwayat_fitness_trainer.csv";
    a.click();
  }

  async function loadSelectedSample() {
    const url = el.sampleSelect.value;
    if (!url) return;
    state.exercises.forEach((ex) => {
      if (url.toLowerCase().includes(ex.id)) selectExercise(ex.id);
    });
    try {
      const resp = await fetch(url);
      const blob = await resp.blob();
      const fileObj = new File([blob], url.split("/").pop() || "sample.mp4", { type: "video/mp4" });
      startVideoUrl(url, fileObj);
    } catch (_) {
      startVideoUrl(url, null);
    }
  }

  // -------------------------------------------------------------------
  // BIND EVENTS
  // -------------------------------------------------------------------
  function bindEvents() {
    el.btnModeWebcam.addEventListener("click", () => {
      stopAll(true);
      setModeUI("webcam");
    });

    el.btnModeVideo.addEventListener("click", () => {
      stopAll(true);
      setModeUI("video");
      loadSelectedSample();
    });

    el.btnModeSim.addEventListener("click", () => startDemo());

    el.btnStartMain.addEventListener("click", () => startWebcam());
    el.btnTryDemo.addEventListener("click", () => startDemo());
    el.btnStopSource.addEventListener("click", () => stopAll(true));

    el.chkMirror.addEventListener("change", () => {
      state.mirrorWebcam = el.chkMirror.checked;
      if (state.mode === "webcam") {
        el.videoElement.classList.toggle("mirrored", state.mirrorWebcam);
      }
    });

    el.videoFileInput.addEventListener("change", (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) startVideoUrl(URL.createObjectURL(f), f);
    });

    el.btnLoadSample.addEventListener("click", loadSelectedSample);

    el.chkFaultMode.addEventListener("change", () => {
      state.faultMode = el.chkFaultMode.checked;
    });

    el.btnVoice.addEventListener("click", () => {
      state.voiceEnabled = !state.voiceEnabled;
      el.btnVoice.classList.toggle("active", state.voiceEnabled);
      el.btnVoice.textContent = `Suara: ${state.voiceEnabled ? "ON" : "OFF"}`;
    });

    el.btnReset.addEventListener("click", () => sendWs({ type: "reset" }));
    el.btnSave.addEventListener("click", saveSession);

    el.btnToggleDrawer.addEventListener("click", () => {
      const isHidden = el.drawerContent.classList.toggle("hidden");
      el.drawerArrow.innerHTML = isHidden ? "&#9662;" : "&#9652;";
      if (!isHidden && state.latestAnalysis) {
        drawAngleChart(state.latestAnalysis.angle_history || []);
      }
    });

    el.modelSelect.addEventListener("change", () => {
      state.modelVariant = el.modelSelect.value;
      sendWs({ type: "config", exercise: state.currentExerciseId, model: state.modelVariant });
    });

    el.btnScreenshot.addEventListener("click", takeScreenshot);
    el.btnExportVideo.addEventListener("click", exportVideo);
    el.btnExportCsv.addEventListener("click", exportCsv);
    el.btnClearHistory.addEventListener("click", async () => {
      await fetch("/api/history", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "clear" }),
      });
      state.historyData = [];
      renderHistory();
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
