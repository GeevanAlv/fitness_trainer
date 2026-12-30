/**
 * Fitness Trainer — Complete & Clean Frontend Controller (v3)
 * Mencakup: Kamera Live (Multi-Kamera & Dua Sisi), 5 Video Contoh Sinkron + Upload MP4,
 * Demo Otomatis (Jeda/Lanjut & Simulasi Postur Salah), Simpan Sesi Permanen,
 * Rekam & Simpan Video Hasil CV (.webm), Simpan Foto (.png), dan Laporan CSV.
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
    simPaused: false,
    videoActive: false,
    isCustomUpload: false,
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

    targetGoal: 10,
    targetCelebrated: false,

    latestKeypoints: [],
    latestAnalysis: null,
    lastValidAnalysis: null, // Tetap tersimpan meski pengguna menekan "Berhenti" dulu
    isLatestSimulated: false,
    historyData: [],

    // MediaRecorder untuk Rekam & Simpan Video Live
    isRecording: false,
    mediaRecorder: null,
    recordedChunks: [],
    recStartTime: 0,
    recCompositeTimer: null,
    recClockTimer: null,

    frameCounter: 0,
    fpsLastCheck: performance.now(),
    rafId: null,
    simTimer: null,
    countdownTimer: null,
    inCountdown: false,
    lastVideoTime: 0,
    lastSpokenWarningAt: 0,
    toastTimer: null,
  };

  const el = {
    toastBox: document.getElementById("toastBox"),
    wsDot: document.getElementById("wsDot"),
    wsText: document.getElementById("wsText"),
    exercisePills: document.getElementById("exercisePills"),
    btnVoice: document.getElementById("btnVoice"),

    btnModeWebcam: document.getElementById("btnModeWebcam"),
    btnModeVideo: document.getElementById("btnModeVideo"),
    btnModeSim: document.getElementById("btnModeSim"),

    optWebcam: document.getElementById("optWebcam"),
    optVideo: document.getElementById("optVideo"),
    optSim: document.getElementById("optSim"),

    cameraSelect: document.getElementById("cameraSelect"),
    chkMirror: document.getElementById("chkMirror"),
    sampleSelect: document.getElementById("sampleSelect"),
    videoFileInput: document.getElementById("videoFileInput"),
    btnPauseSim: document.getElementById("btnPauseSim"),
    chkFaultMode: document.getElementById("chkFaultMode"),

    videoElement: document.getElementById("videoElement"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    captureCanvas: document.getElementById("captureCanvas"),
    recordCanvas: document.getElementById("recordCanvas"),
    welcomeOverlay: document.getElementById("welcomeOverlay"),
    btnStartMain: document.getElementById("btnStartMain"),
    btnTrySample: document.getElementById("btnTrySample"),
    btnTryDemo: document.getElementById("btnTryDemo"),
    countdownOverlay: document.getElementById("countdownOverlay"),
    countdownNum: document.getElementById("countdownNum"),

    recIndicator: document.getElementById("recIndicator"),
    recTimer: document.getElementById("recTimer"),
    feedbackPill: document.getElementById("feedbackPill"),
    feedbackText: document.getElementById("feedbackText"),
    btnStopSource: document.getElementById("btnStopSource"),

    activeSideInfo: document.getElementById("activeSideInfo"),
    btnRecordLive: document.getElementById("btnRecordLive"),
    btnScreenshot: document.getElementById("btnScreenshot"),
    btnExportMp4: document.getElementById("btnExportMp4"),
    exportStatus: document.getElementById("exportStatus"),

    activeExName: document.getElementById("activeExName"),
    targetBadge: document.getElementById("targetBadge"),
    activeStage: document.getElementById("activeStage"),
    repValue: document.getElementById("repValue"),
    repLabel: document.getElementById("repLabel"),
    repBreakdown: document.getElementById("repBreakdown"),
    targetVal: document.getElementById("targetVal"),
    btnTargetDec: document.getElementById("btnTargetDec"),
    btnTargetInc: document.getElementById("btnTargetInc"),

    romText: document.getElementById("romText"),
    romBar: document.getElementById("romBar"),
    angleVal: document.getElementById("angleVal"),
    scoreVal: document.getElementById("scoreVal"),
    timeVal: document.getElementById("timeVal"),
    calVal: document.getElementById("calVal"),
    tipText: document.getElementById("tipText"),

    btnReset: document.getElementById("btnReset"),
    btnSave: document.getElementById("btnSave"),

    historySection: document.getElementById("historySection"),
    historySummary: document.getElementById("historySummary"),
    historyBody: document.getElementById("historyBody"),
    btnExportCsv: document.getElementById("btnExportCsv"),
    btnClearHistory: document.getElementById("btnClearHistory"),

    btnToggleDrawer: document.getElementById("btnToggleDrawer"),
    drawerContent: document.getElementById("drawerContent"),
    drawerArrow: document.getElementById("drawerArrow"),
    fpsInfo: document.getElementById("fpsInfo"),
    angleChartCanvas: document.getElementById("angleChartCanvas"),
    modelSelect: document.getElementById("modelSelect"),
    telJoints: document.getElementById("telJoints"),
    telConf: document.getElementById("telConf"),
    telRawVsEma: document.getElementById("telRawVsEma"),
    telMath: document.getElementById("telMath"),
    telSecLabel: document.getElementById("telSecLabel"),
    telSecVal: document.getElementById("telSecVal"),
  };

  function showToast(msg, isWarn = false) {
    el.toastBox.textContent = msg;
    el.toastBox.classList.toggle("warn", isWarn);
    el.toastBox.classList.remove("hidden");
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      el.toastBox.classList.add("hidden");
    }, 3200);
  }

  function simplifyStage(rawStage) {
    const s = String(rawStage || "").toUpperCase();
    if (s.includes("AMBIL")) return "Ambil Posisi";
    if (s.includes("ANGKAT") || s.includes("DORONG") || s.includes("NAIK")) return "Angkat";
    if (s.includes("TURUN")) return "Turun";
    if (s.includes("PUNCAK") || s.includes("BAWAH") || s.includes("TAHAN")) return "Tahan";
    if (s.includes("SELESAI")) return "Bagus!";
    if (s.includes("KOREKSI")) return "Perbaiki";
    return "Siap";
  }

  // -------------------------------------------------------------------
  // 1. INISIALISASI
  // -------------------------------------------------------------------
  async function init() {
    bindEvents();
    await fetchCatalog();
    await fetchHistory();
    populateCameras();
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
      console.error("Gagal memuat katalog:", e);
    }
  }

  function renderExercisePills() {
    el.exercisePills.innerHTML = "";
    state.exercises.forEach((ex) => {
      const btn = document.createElement("button");
      btn.className = `ex-pill ${ex.id === state.currentExerciseId ? "active" : ""}`;
      btn.textContent = ex.name.replace(" (Tahan Postur)", "");
      btn.addEventListener("click", () => selectExercise(ex.id, true));
      el.exercisePills.appendChild(btn);
    });
    updateExerciseMeta();
  }

  function renderSamples() {
    el.sampleSelect.innerHTML = state.samples
      .map((s) => `<option value="${s.url}" data-ex="${s.exercise_id || ""}">${s.label}</option>`)
      .join("");
    syncSampleDropdownToExercise();
  }

  function syncSampleDropdownToExercise() {
    const matching = state.samples.find((s) => s.exercise_id === state.currentExerciseId);
    if (matching) {
      el.sampleSelect.value = matching.url;
    }
  }

  function selectExercise(id, autoReloadSample = false) {
    const changed = state.currentExerciseId !== id;
    state.currentExerciseId = id;
    state.targetCelebrated = false;
    el.targetBadge.classList.add("hidden");

    const ex = state.exercises.find((e) => e.id === id);
    if (ex && ex.default_target) {
      state.targetGoal = ex.default_target;
      el.targetVal.textContent = state.targetGoal;
    }

    renderExercisePills();
    syncSampleDropdownToExercise();
    sendWs({ type: "config", exercise: id, model: state.modelVariant });

    // Jika sedang menonton Video Contoh bawaan, otomatis putar video contoh gerakan yang baru dipilih!
    if (autoReloadSample && changed && state.mode === "video" && state.videoActive && !state.isCustomUpload) {
      loadSampleForCurrentExercise();
    }
  }

  function updateExerciseMeta() {
    const ex = state.exercises.find((e) => e.id === state.currentExerciseId);
    if (!ex) return;
    el.activeExName.textContent = ex.name.replace(" (Tahan Postur)", "");
    el.tipText.textContent = ex.tips;
    el.repLabel.textContent = ex.is_isometric ? "Detik Plank Lurus" : "Repetisi";
    el.repBreakdown.textContent = ex.is_isometric
      ? "Waktu berjalan hanya saat punggung lurus"
      : "0 Sempurna • 0 Perlu Koreksi";
  }

  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
    state.ws = ws;

    ws.onopen = () => {
      state.wsConnected = true;
      state.awaitingReply = false;
      el.wsDot.classList.add("online");
      el.wsText.textContent = "Server CV Aktif";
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
      el.wsDot.classList.remove("online");
      el.wsText.textContent = "Menyambung ulang...";
      setTimeout(connectWebSocket, 1500);
    };
  }

  function sendWs(payload) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify(payload));
    }
  }

  // -------------------------------------------------------------------
  // 2. KAMERA LIVE, 5 VIDEO CONTOH / UPLOAD, & DEMO OTOMATIS
  // -------------------------------------------------------------------
  async function populateCameras() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devs = await navigator.mediaDevices.enumerateDevices();
      const cams = devs.filter((d) => d.kind === "videoinput");
      if (cams.length > 0) {
        const current = el.cameraSelect.value;
        el.cameraSelect.innerHTML = cams
          .map((c, idx) => `<option value="${c.deviceId}">${c.label || `Kamera ${idx + 1}`}</option>`)
          .join("");
        if (current && cams.some((c) => c.deviceId === current)) {
          el.cameraSelect.value = current;
        }
      }
    } catch (_) {}
  }

  function setModeUI(mode) {
    state.mode = mode;
    el.btnModeWebcam.classList.toggle("active", mode === "webcam");
    el.btnModeVideo.classList.toggle("active", mode === "video");
    el.btnModeSim.classList.toggle("active", mode === "simulate");

    el.optWebcam.classList.toggle("hidden", mode !== "webcam");
    el.optVideo.classList.toggle("hidden", mode !== "video");
    el.optSim.classList.toggle("hidden", mode !== "simulate");
    el.btnExportMp4.classList.toggle("hidden", mode !== "video");
  }

  function isAnySourceRunning() {
    return state.webcamRunning || state.videoActive || state.simRunning;
  }

  function stopAll(showWelcome = true) {
    if (state.isRecording) {
      stopLiveRecording();
    }

    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }
    state.webcamRunning = false;

    el.videoElement.pause();
    el.videoElement.removeAttribute("src");
    el.videoElement.srcObject = null;
    el.videoElement.controls = false;
    state.videoActive = false;

    if (state.simTimer) {
      clearInterval(state.simTimer);
      state.simTimer = null;
    }
    state.simRunning = false;
    state.simPaused = false;
    el.btnPauseSim.textContent = "Jeda";

    if (state.countdownTimer) {
      clearInterval(state.countdownTimer);
      state.countdownTimer = null;
    }
    state.inCountdown = false;
    el.countdownOverlay.classList.add("hidden");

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

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      stopAll(true);
      showToast("Browser ini tidak mendukung akses kamera HTML5.", true);
      return;
    }

    try {
      const camId = el.cameraSelect.value;
      const constraints = {
        video: camId
          ? { deviceId: { exact: camId }, width: { ideal: 960 }, height: { ideal: 540 } }
          : { width: { ideal: 960 }, height: { ideal: 540 } },
        audio: false,
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      state.mediaStream = stream;
      state.webcamRunning = true;

      el.videoElement.srcObject = stream;
      el.videoElement.muted = true;
      el.videoElement.classList.toggle("mirrored", state.mirrorWebcam);
      await el.videoElement.play();

      populateCameras();
      el.welcomeOverlay.classList.add("hidden");
      el.feedbackPill.classList.remove("hidden");
      el.btnStopSource.classList.remove("hidden");

      // Beri waktu 3 detik setelah klik mouse agar pengguna sempat berdiri / mundur ambil posisi!
      state.inCountdown = true;
      let secLeft = 3;
      el.countdownNum.textContent = secLeft;
      el.countdownOverlay.classList.remove("hidden");
      el.feedbackText.textContent = "Bersiap ambil posisi awal di depan kamera...";

      state.countdownTimer = setInterval(() => {
        secLeft -= 1;
        if (secLeft > 0) {
          el.countdownNum.textContent = secLeft;
        } else {
          clearInterval(state.countdownTimer);
          state.countdownTimer = null;
          state.inCountdown = false;
          el.countdownOverlay.classList.add("hidden");
          resetCountersOnly();
          if (state.voiceEnabled) speakId("Mulai");
          pumpFrames();
        }
      }, 1000);
    } catch (err) {
      stopAll(true);
      showToast("Gagal membuka kamera: " + err.message, true);
    }
  }

  function startVideoUrl(url, fileObj = null, isCustom = false) {
    stopAll(false);
    setModeUI("video");

    state.videoActive = true;
    state.isCustomUpload = isCustom;
    state.uploadedFile = fileObj;
    state.lastVideoTime = 0;

    el.videoElement.classList.remove("mirrored");
    el.videoElement.src = url;
    el.videoElement.loop = true;
    el.videoElement.muted = true;
    el.videoElement.controls = true;

    el.welcomeOverlay.classList.add("hidden");
    el.feedbackPill.classList.remove("hidden");
    el.btnStopSource.classList.remove("hidden");

    resetCountersOnly();
    el.videoElement.play().then(pumpFrames).catch(pumpFrames);
  }

  async function loadSampleForCurrentExercise() {
    syncSampleDropdownToExercise();
    await loadSampleFromDropdown();
  }

  async function loadSampleFromDropdown() {
    const opt = el.sampleSelect.options[el.sampleSelect.selectedIndex];
    if (!opt) return;
    const url = opt.value;
    const exId = opt.getAttribute("data-ex");
    if (exId && exId !== state.currentExerciseId) {
      selectExercise(exId, false);
    }
    try {
      const resp = await fetch(url);
      const blob = await resp.blob();
      const fileObj = new File([blob], url.split("/").pop() || "sample.mp4", { type: "video/mp4" });
      startVideoUrl(url, fileObj, false);
    } catch (_) {
      startVideoUrl(url, null, false);
    }
  }

  function startDemo() {
    stopAll(false);
    setModeUI("simulate");

    state.simRunning = true;
    state.simPaused = false;
    el.btnPauseSim.textContent = "Jeda";
    el.welcomeOverlay.classList.add("hidden");
    el.feedbackPill.classList.remove("hidden");
    el.btnStopSource.classList.remove("hidden");

    resetCountersOnly();
    state.simTimer = setInterval(() => {
      if (!state.wsConnected || state.awaitingReply || state.simPaused) return;
      state.awaitingReply = true;
      state.lastSentAt = performance.now();
      sendWs({ type: "simulate_tick", fault_mode: state.faultMode });
    }, 36);
  }

  function resetCountersOnly() {
    state.targetCelebrated = false;
    el.targetBadge.classList.add("hidden");
    sendWs({ type: "reset" });
  }

  function pumpFrames() {
    const loop = () => {
      if (state.mode === "webcam" && !state.webcamRunning) return;
      if (state.mode === "video" && !state.videoActive) return;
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
  // 3. RENDER VISUALISASI SKELETON & MANEKIN STUDIO DEMO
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
    state.isLatestSimulated = Boolean(msg.simulated);

    // Simpan snapshot sesi yang valid sehingga tetap bisa di-Simpan walaupun pengguna klik "Berhenti"
    if (
      state.latestAnalysis &&
      (state.latestAnalysis.rep_count > 0 ||
        state.latestAnalysis.hold_seconds > 0 ||
        state.latestAnalysis.detected)
    ) {
      state.lastValidAnalysis = {
        ...state.latestAnalysis,
        savedMode:
          state.mode === "webcam"
            ? "Kamera Live"
            : state.mode === "video"
            ? state.isCustomUpload
              ? "Video Upload"
              : "Video Contoh"
            : "Demo Otomatis",
      };
    }

    state.frameCounter += 1;
    const now = performance.now();
    if (now - state.fpsLastCheck >= 700) {
      const fps = Math.round((state.frameCounter * 1000) / (now - state.fpsLastCheck));
      state.frameCounter = 0;
      state.fpsLastCheck = now;
      el.fpsInfo.textContent = `${fps} FPS • ${msg.inference_ms ?? 0} ms`;
    }

    drawSkeleton(state.latestKeypoints, state.latestAnalysis, state.isLatestSimulated);
    if (state.latestAnalysis) {
      updateUI(state.latestAnalysis);
      if (!el.drawerContent.classList.contains("hidden")) {
        drawAngleChart(state.latestAnalysis.angle_history || []);
      }
      speakFeedback(state.latestAnalysis);
    }
  }

  function drawSimulatedStudioMannequin(ctx, cssW, cssH, box, kpMap) {
    // Latar belakang studio & lantai latihan
    const grad = ctx.createLinearGradient(0, 0, 0, cssH);
    grad.addColorStop(0, "#0b1326");
    grad.addColorStop(1, "#060a14");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, cssW, cssH);

    // Garis kisi tipis
    ctx.strokeStyle = "rgba(56, 189, 248, 0.06)";
    ctx.lineWidth = 1;
    for (let x = 0; x < cssW; x += 40) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cssH); ctx.stroke();
    }
    for (let y = 0; y < cssH; y += 40) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cssW, y); ctx.stroke();
    }

    const isHoriz = state.currentExerciseId === "pushup" || state.currentExerciseId === "plank";
    const floorY = box.y + box.h * (isHoriz ? 0.78 : 0.89);
    ctx.fillStyle = "rgba(30, 41, 59, 0.55)";
    ctx.fillRect(0, floorY, cssW, cssH - floorY);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.3)";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(0, floorY); ctx.lineTo(cssW, floorY); ctx.stroke();

    // Siluet tubuh atlet transparan agar proporsi gerakan jelas & realistis
    ctx.lineCap = "round";
    const drawLimb = (i1, i2, widthPx, color) => {
      const p1 = kpMap.get(i1);
      const p2 = kpMap.get(i2);
      if (!p1 || !p2 || p1.v < 0.3 || p2.v < 0.3) return;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.lineWidth = widthPx;
      ctx.strokeStyle = color;
      ctx.stroke();
    };

    if (state.currentExerciseId === "shoulder_press") {
      const s1 = kpMap.get(11), s2 = kpMap.get(12), h2 = kpMap.get(24), h1 = kpMap.get(23);
      if (s1 && s2 && h1 && h2) {
        ctx.fillStyle = "rgba(30, 64, 175, 0.38)";
        ctx.beginPath();
        ctx.moveTo(s1.x, s1.y); ctx.lineTo(s2.x, s2.y);
        ctx.lineTo(h2.x, h2.y); ctx.lineTo(h1.x, h1.y);
        ctx.closePath(); ctx.fill();
      }
      drawLimb(23, 25, 22, "rgba(71, 85, 105, 0.48)");
      drawLimb(25, 27, 17, "rgba(71, 85, 105, 0.48)");
      drawLimb(24, 26, 22, "rgba(71, 85, 105, 0.48)");
      drawLimb(26, 28, 17, "rgba(71, 85, 105, 0.48)");
      drawLimb(11, 13, 18, "rgba(56, 189, 248, 0.25)");
      drawLimb(13, 15, 15, "rgba(56, 189, 248, 0.25)");
      drawLimb(12, 14, 18, "rgba(56, 189, 248, 0.25)");
      drawLimb(14, 16, 15, "rgba(56, 189, 248, 0.25)");
    } else {
      drawLimb(11, 23, 34, "rgba(30, 64, 175, 0.38)");
      drawLimb(23, 25, 24, "rgba(71, 85, 105, 0.48)");
      drawLimb(25, 27, 18, "rgba(71, 85, 105, 0.48)");
      drawLimb(11, 13, 18, "rgba(56, 189, 248, 0.25)");
      drawLimb(13, 15, 15, "rgba(56, 189, 248, 0.25)");
    }

    if (kpMap.has(0)) {
      const head = kpMap.get(0);
      ctx.beginPath();
      ctx.arc(head.x, head.y, 21, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "rgba(125, 211, 252, 0.75)";
      ctx.stroke();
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

    const mediaW = isSimulated ? 640 : el.videoElement.videoWidth;
    const mediaH = isSimulated ? 480 : el.videoElement.videoHeight;
    const box = getContentBox(cssW, cssH, mediaW, mediaH);

    const kpMap = new Map();
    keypoints.forEach((k) => {
      kpMap.set(k.id, { x: box.x + k.x * box.w, y: box.y + k.y * box.h, v: k.v });
    });

    if (isSimulated) {
      drawSimulatedStudioMannequin(ctx, cssW, cssH, box, kpMap);
    }

    if (!kpMap.size) {
      ctx.restore();
      return;
    }

    const status = analysis ? analysis.feedback_status : "info";
    const accent =
      status === "good" ? "#34d399" : status === "warning" ? "#f59e0b" : status === "error" ? "#f43f5e" : "#38bdf8";

    // 1. Koneksi Kerangka Dasar
    ctx.lineCap = "round";
    state.connections.forEach(([ia, ib]) => {
      const a = kpMap.get(ia);
      const b = kpMap.get(ib);
      if (!a || !b || a.v < 0.32 || b.v < 0.32) return;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(226, 232, 240, 0.62)";
      ctx.stroke();
    });

    // 2. Garis Postur Sekunder (misal punggung / lengan kedua / garis badan plank)
    const secJoints = (analysis && analysis.secondary_joints) || [];
    if (secJoints.length >= 2) {
      ctx.beginPath();
      let started = false;
      secJoints.forEach((jid) => {
        const pt = kpMap.get(jid);
        if (pt && pt.v >= 0.3) {
          if (!started) { ctx.moveTo(pt.x, pt.y); started = true; }
          else ctx.lineTo(pt.x, pt.y);
        }
      });
      if (started) {
        ctx.lineWidth = 3.5;
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = status === "good" ? "rgba(56, 189, 248, 0.85)" : accent;
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // 3. Triplet Sendi Utama & Busur Sudut Derajat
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

        const ang1 = Math.atan2(a.y - b.y, a.x - b.x);
        const ang2 = Math.atan2(c.y - b.y, c.x - b.x);
        let diff = ang2 - ang1;
        while (diff <= -Math.PI) diff += Math.PI * 2;
        while (diff > Math.PI) diff -= Math.PI * 2;

        ctx.beginPath();
        ctx.moveTo(b.x, b.y);
        ctx.arc(b.x, b.y, 27, ang1, ang1 + diff, diff < 0);
        ctx.closePath();
        ctx.fillStyle = status === "error" ? "rgba(244, 63, 94, 0.28)" : "rgba(52, 211, 153, 0.25)";
        ctx.fill();

        const degText = `${Math.round(analysis.primary_angle)}°`;
        ctx.font = "bold 13px 'Segoe UI', sans-serif";
        const tw = ctx.measureText(degText).width;
        const lx = Math.min(cssW - tw - 20, Math.max(10, b.x + 15));
        const ly = Math.max(26, b.y - 12);
        ctx.fillStyle = "rgba(11, 17, 32, 0.9)";
        ctx.beginPath();
        ctx.roundRect(lx - 6, ly - 15, tw + 12, 21, 6);
        ctx.fill();
        ctx.fillStyle = accent;
        ctx.fillText(degText, lx, ly);
      }
    }

    // 4. Titik Sendi (Keypoints)
    const activeSet = new Set([...activeJoints, ...secJoints]);
    kpMap.forEach((pt, idx) => {
      if (idx < 11 && idx !== 0) return;
      if (pt.v < 0.32) return;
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
    el.activeSideInfo.textContent = `Sisi Terdeteksi: ${a.active_side || "-"} (${a.confidence ?? 0}%)`;

    const progressVal = a.is_isometric ? a.hold_seconds : a.rep_count;
    if (a.is_isometric) {
      el.repValue.textContent = a.hold_seconds.toFixed(1);
      el.repBreakdown.textContent = "Detik aktif dalam postur plank lurus";
    } else {
      el.repValue.textContent = a.rep_count;
      el.repBreakdown.textContent = `${a.good_reps} Sempurna • ${a.imperfect_reps} Perlu Koreksi`;
    }

    // Cek pencapaian target latihan
    if (progressVal >= state.targetGoal && state.targetGoal > 0) {
      el.targetBadge.classList.remove("hidden");
      if (!state.targetCelebrated) {
        state.targetCelebrated = true;
        showToast(`Target ${state.targetGoal} ${a.is_isometric ? "detik" : "repetisi"} ${a.exercise_name} tercapai!`);
        if (state.voiceEnabled) speakId("Target latihan tercapai, kerja bagus!");
      }
    }

    const rom = Math.round(a.rom_percent || 0);
    el.romText.textContent = `${rom}%`;
    el.romBar.style.width = `${rom}%`;

    el.angleVal.textContent = Math.round(a.primary_angle || 0);
    el.scoreVal.textContent = a.form_score || 0;
    el.calVal.textContent = Number(a.calories || 0).toFixed(2);

    const mins = String(Math.floor((a.elapsed_sec || 0) / 60)).padStart(2, "0");
    const secs = String((a.elapsed_sec || 0) % 60).padStart(2, "0");
    el.timeVal.textContent = `${mins}:${secs}`;

    // Telemetri Laci Akademik
    el.telJoints.textContent = (a.active_joint_names || []).join(" → ") || "-";
    el.telConf.textContent = `${a.confidence ?? 0}%`;
    el.telRawVsEma.textContent = `${a.raw_angle}° → ${a.primary_angle}°`;
    const vm = a.vector_math || {};
    el.telMath.textContent = `${vm.dot ?? 0} | ${vm.cos_theta ?? 1}`;
    el.telSecLabel.textContent = `${a.secondary_label || "Sudut Sekunder"}:`;
    el.telSecVal.textContent = `${a.secondary_angle ?? 0}°`;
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
      ctx.beginPath(); ctx.moveTo(26, y); ctx.lineTo(w - 6, y); ctx.stroke();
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
  // 4. PENYIMPANAN SESI LATIHAN (PERMANEN + TERLIHAT LANGSUNG)
  // -------------------------------------------------------------------
  async function fetchHistory() {
    try {
      const res = await fetch("/api/history");
      const data = await res.json();
      state.historyData = data.history || [];
      localStorage.setItem("ft_history_backup", JSON.stringify(state.historyData));
    } catch (_) {
      try {
        state.historyData = JSON.parse(localStorage.getItem("ft_history_backup") || "[]");
      } catch (_e) {
        state.historyData = [];
      }
    }
    renderHistory(false);
  }

  function renderHistory(flashFirstRow = false) {
    const totalSessions = state.historyData.length;
    const totalReps = state.historyData.reduce((acc, r) => acc + (Number(r.rep_count) || 0), 0);
    const totalCal = state.historyData.reduce((acc, r) => acc + (Number(r.calories) || 0), 0);
    el.historySummary.textContent = `${totalSessions} Sesi Tersimpan • ${totalReps} Total Repetisi • ${totalCal.toFixed(2)} kkal`;

    if (!totalSessions) {
      el.historyBody.innerHTML = `
        <tr>
          <td colspan="8" class="muted-center">Belum ada sesi tersimpan. Lakukan gerakan lalu klik tombol <strong>Simpan Sesi</strong>.</td>
        </tr>`;
      return;
    }

    el.historyBody.innerHTML = state.historyData
      .map((r, idx) => {
        const hasil = r.is_isometric ? `${r.hold_seconds} detik` : `${r.rep_count} repetisi`;
        const detail = r.is_isometric
          ? `Durasi aktif ${r.duration_sec || 0}s`
          : `${r.good_reps ?? r.rep_count} sempurna, ${r.imperfect_reps ?? 0} koreksi`;
        const rowCls = flashFirstRow && idx === 0 ? "row-highlight" : "";
        return `<tr class="${rowCls}">
          <td>${r.timestamp || "-"}</td>
          <td><strong>${r.exercise_name}</strong></td>
          <td>${r.mode || "-"}</td>
          <td><strong>${hasil}</strong></td>
          <td>${detail}</td>
          <td>${r.avg_form_score}%</td>
          <td>${Number(r.calories || 0).toFixed(2)} kkal</td>
          <td><button class="btn-del-row" data-id="${r.id}" title="Hapus baris ini">&times;</button></td>
        </tr>`;
      })
      .join("");

    el.historyBody.querySelectorAll(".btn-del-row").forEach((btn) => {
      btn.addEventListener("click", () => deleteHistoryItem(btn.getAttribute("data-id")));
    });
  }

  async function saveSession() {
    // Gunakan sesi aktif saat ini, atau sesi terakhir sebelum menekan tombol Berhenti
    const sourceAnalysis =
      state.latestAnalysis && (state.latestAnalysis.rep_count > 0 || state.latestAnalysis.hold_seconds > 0)
        ? state.latestAnalysis
        : state.lastValidAnalysis || state.latestAnalysis;

    if (!sourceAnalysis || (!isAnySourceRunning() && !state.lastValidAnalysis)) {
      showToast("Mulai Kamera Live, Video Contoh, atau Demo terlebih dahulu sebelum menyimpan sesi!", true);
      return;
    }

    const modeName =
      sourceAnalysis.savedMode ||
      (state.mode === "webcam"
        ? "Kamera Live"
        : state.mode === "video"
        ? state.isCustomUpload
          ? "Video Upload"
          : "Video Contoh"
        : "Demo Otomatis");

    const payload = {
      action: "add",
      exercise_id: sourceAnalysis.exercise_id || state.currentExerciseId,
      exercise_name: sourceAnalysis.exercise_name,
      mode: modeName,
      rep_count: sourceAnalysis.rep_count || 0,
      good_reps: sourceAnalysis.good_reps || 0,
      imperfect_reps: sourceAnalysis.imperfect_reps || 0,
      hold_seconds: sourceAnalysis.hold_seconds || 0,
      is_isometric: Boolean(sourceAnalysis.is_isometric),
      avg_form_score: sourceAnalysis.avg_form_score || 100,
      calories: sourceAnalysis.calories || 0,
      duration_sec: sourceAnalysis.elapsed_sec || 0,
    };

    try {
      const res = await fetch("/api/history", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error("Server gagal menyimpan");
      const data = await res.json();
      state.historyData = data.history || [];
      localStorage.setItem("ft_history_backup", JSON.stringify(state.historyData));
      renderHistory(true);

      const hasilLabel = payload.is_isometric ? `${payload.hold_seconds} detik` : `${payload.rep_count} repetisi`;
      showToast(`Tersimpan! ${payload.exercise_name} (${hasilLabel}) masuk ke Riwayat Latihan.`);
      el.historySection.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      showToast("Gagal terhubung ke server Python: pastikan app.py sedang berjalan di VS Code.", true);
    }
  }

  async function deleteHistoryItem(id) {
    try {
      const res = await fetch("/api/history", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "delete", id }),
      });
      const data = await res.json();
      state.historyData = data.history || [];
      localStorage.setItem("ft_history_backup", JSON.stringify(state.historyData));
      renderHistory(false);
      showToast("Satu riwayat sesi dihapus.");
    } catch (_) {}
  }

  // -------------------------------------------------------------------
  // 5. REKAM & SIMPAN VIDEO LIVE (.WEBM), FOTO (.PNG), & MP4 SERVER
  // -------------------------------------------------------------------
  function renderCompositeFrameToCanvas(targetCanvas) {
    const w = 960;
    const h = 540;
    if (targetCanvas.width !== w || targetCanvas.height !== h) {
      targetCanvas.width = w;
      targetCanvas.height = h;
    }
    const ctx = targetCanvas.getContext("2d");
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

    // HUD Ringkasan pada hasil rekaman/screenshot
    const a = state.latestAnalysis || state.lastValidAnalysis;
    if (a) {
      ctx.fillStyle = "rgba(11, 17, 32, 0.86)";
      ctx.beginPath();
      ctx.roundRect(16, h - 68, 520, 52, 10);
      ctx.fill();

      const resTxt = a.is_isometric ? `${a.hold_seconds} dtk` : `${a.rep_count} Repetisi`;
      ctx.fillStyle = "#34d399";
      ctx.font = "bold 16px 'Segoe UI', sans-serif";
      ctx.fillText(`Fitness Trainer CV — ${a.exercise_name}: ${resTxt}`, 28, h - 44);

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "13px 'Segoe UI', sans-serif";
      ctx.fillText(`Sudut: ${a.primary_angle}° | Postur: ${a.form_score}% | ${a.feedback}`, 28, h - 24);
    }
  }

  function toggleLiveRecording() {
    if (state.isRecording) {
      stopLiveRecording();
      return;
    }
    if (!isAnySourceRunning()) {
      showToast("Mulai Kamera Live, Video Contoh, atau Demo terlebih dahulu untuk merekam!", true);
      return;
    }
    if (typeof MediaRecorder === "undefined") {
      showToast("Browser Anda tidak mendukung perekaman video langsung.", true);
      return;
    }

    renderCompositeFrameToCanvas(el.recordCanvas);
    const stream = el.recordCanvas.captureStream(25);
    const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
      ? "video/webm;codecs=vp9"
      : "video/webm";

    state.recordedChunks = [];
    const rec = new MediaRecorder(stream, { mimeType: mime });
    state.mediaRecorder = rec;

    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) state.recordedChunks.push(ev.data);
    };

    rec.onstop = () => {
      if (!state.recordedChunks.length) return;
      const blob = new Blob(state.recordedChunks, { type: "video/webm" });
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = `rekaman_cv_${state.currentExerciseId}_${Date.now()}.webm`;
      link.click();
      showToast("Video rekaman latihan berhasil diunduh ke laptop Anda!");
    };

    state.isRecording = true;
    state.recStartTime = Date.now();
    rec.start(200);

    el.recIndicator.classList.remove("hidden");
    el.btnRecordLive.classList.add("recording");
    el.btnRecordLive.innerHTML = "&#9632; Hentikan &amp; Unduh Rekaman";

    state.recCompositeTimer = setInterval(() => {
      renderCompositeFrameToCanvas(el.recordCanvas);
    }, 40);

    state.recClockTimer = setInterval(() => {
      const sec = Math.floor((Date.now() - state.recStartTime) / 1000);
      const mm = String(Math.floor(sec / 60)).padStart(2, "0");
      const ss = String(sec % 60).padStart(2, "0");
      el.recTimer.textContent = `${mm}:${ss}`;
    }, 500);

    showToast("Perekaman video dimulai! Klik kembali tombol merah untuk mengunduh hasilnya.");
  }

  function stopLiveRecording() {
    if (!state.isRecording) return;
    state.isRecording = false;
    if (state.recCompositeTimer) clearInterval(state.recCompositeTimer);
    if (state.recClockTimer) clearInterval(state.recClockTimer);
    el.recIndicator.classList.add("hidden");
    el.btnRecordLive.classList.remove("recording");
    el.btnRecordLive.innerHTML = "&#9679; Rekam &amp; Simpan Video";
    if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
      state.mediaRecorder.stop();
    }
  }

  function takeScreenshot() {
    if (!isAnySourceRunning() && !state.lastValidAnalysis) {
      showToast("Mulai latihan terlebih dahulu untuk mengambil foto hasil CV!", true);
      return;
    }
    const out = document.createElement("canvas");
    renderCompositeFrameToCanvas(out);
    const link = document.createElement("a");
    link.download = `foto_cv_${state.currentExerciseId}_${Date.now()}.png`;
    link.href = out.toDataURL("image/png");
    link.click();
    showToast("Foto tangkapan layar CV (.png) berhasil disimpan!");
  }

  async function exportServerMp4() {
    if (!state.uploadedFile) {
      showToast("Pilih video contoh atau upload file video (.mp4) terlebih dahulu.", true);
      return;
    }
    el.btnExportMp4.disabled = true;
    el.exportStatus.classList.remove("hidden");
    el.exportStatus.textContent = "Memproses seluruh frame video menjadi MP4 H.264 di server Python...";

    const form = new FormData();
    form.append("video", state.uploadedFile);
    form.append("exercise", state.currentExerciseId);
    form.append("model", state.modelVariant);

    try {
      const res = await fetch("/api/export_video", { method: "POST", body: form });
      const data = await res.json();
      if (data.download_url) {
        el.exportStatus.innerHTML = `Selesai (${data.frames_processed} frame)! <a href="${data.download_url}" download style="color:#34d399;font-weight:700;">Klik di sini untuk Unduh ${data.filename}</a>`;
        showToast("Pemrosesan MP4 selesai! Klik tautan hijau di bawah video untuk mengunduh.");
      } else {
        el.exportStatus.textContent = data.error || "Gagal memproses video";
      }
    } catch (e) {
      el.exportStatus.textContent = "Gagal: " + e.message;
    } finally {
      el.btnExportMp4.disabled = false;
    }
  }

  function exportCsv() {
    if (!state.historyData.length) {
      showToast("Belum ada data riwayat latihan untuk diekspor ke CSV.", true);
      return;
    }
    const rows = [
      ["Waktu", "Gerakan", "Sumber", "Repetisi", "Rep_Sempurna", "Rep_Koreksi", "Detik_Plank", "Skor_Postur", "Kalori_kkal"],
      ...state.historyData.map((r) => [
        r.timestamp,
        r.exercise_name,
        r.mode || "-",
        r.rep_count,
        r.good_reps ?? r.rep_count,
        r.imperfect_reps ?? 0,
        r.hold_seconds,
        r.avg_form_score,
        r.calories,
      ]),
    ];
    const blob = new Blob([rows.map((r) => r.join(",")).join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "laporan_riwayat_fitness_trainer.csv";
    a.click();
    showToast("Laporan CSV berhasil diunduh!");
  }

  // -------------------------------------------------------------------
  // 6. EVENT LISTENERS
  // -------------------------------------------------------------------
  function bindEvents() {
    el.btnModeWebcam.addEventListener("click", () => {
      stopAll(true);
      setModeUI("webcam");
    });

    el.btnModeVideo.addEventListener("click", () => {
      loadSampleForCurrentExercise();
    });

    el.btnModeSim.addEventListener("click", () => {
      startDemo();
    });

    el.btnStartMain.addEventListener("click", () => startWebcam());
    el.btnTrySample.addEventListener("click", () => loadSampleForCurrentExercise());
    el.btnTryDemo.addEventListener("click", () => startDemo());
    el.btnStopSource.addEventListener("click", () => stopAll(true));

    el.cameraSelect.addEventListener("change", () => {
      if (state.webcamRunning) startWebcam();
    });

    el.chkMirror.addEventListener("change", () => {
      state.mirrorWebcam = el.chkMirror.checked;
      if (state.mode === "webcam") {
        el.videoElement.classList.toggle("mirrored", state.mirrorWebcam);
      }
    });

    el.sampleSelect.addEventListener("change", () => {
      loadSampleFromDropdown();
    });

    el.videoFileInput.addEventListener("change", (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) {
        startVideoUrl(URL.createObjectURL(f), f, true);
        showToast(`Memutar video upload: ${f.name}`);
      }
    });

    // Reset repetisi otomatis saat video contoh/upload mengulang dari detik 0 (loop)
    el.videoElement.addEventListener("timeupdate", () => {
      if (state.mode !== "video" || !state.videoActive) return;
      const cur = el.videoElement.currentTime;
      if (cur + 0.6 < state.lastVideoTime) {
        sendWs({ type: "reset" });
      }
      state.lastVideoTime = cur;
    });

    el.btnPauseSim.addEventListener("click", () => {
      if (!state.simRunning) return;
      state.simPaused = !state.simPaused;
      el.btnPauseSim.textContent = state.simPaused ? "Lanjutkan" : "Jeda";
    });

    el.chkFaultMode.addEventListener("change", () => {
      state.faultMode = el.chkFaultMode.checked;
    });

    el.btnTargetDec.addEventListener("click", () => {
      const step = state.currentExerciseId === "plank" ? 5 : 1;
      state.targetGoal = Math.max(step, state.targetGoal - step);
      el.targetVal.textContent = state.targetGoal;
      state.targetCelebrated = false;
      el.targetBadge.classList.add("hidden");
    });

    el.btnTargetInc.addEventListener("click", () => {
      const step = state.currentExerciseId === "plank" ? 5 : 1;
      state.targetGoal += step;
      el.targetVal.textContent = state.targetGoal;
      state.targetCelebrated = false;
      el.targetBadge.classList.add("hidden");
    });

    el.btnVoice.addEventListener("click", () => {
      state.voiceEnabled = !state.voiceEnabled;
      el.btnVoice.classList.toggle("active", state.voiceEnabled);
      el.btnVoice.textContent = `Suara: ${state.voiceEnabled ? "ON" : "OFF"}`;
    });

    el.btnReset.addEventListener("click", () => {
      state.lastValidAnalysis = null;
      resetCountersOnly();
      showToast("Hitungan repetisi direset ke 0.");
    });

    el.btnSave.addEventListener("click", saveSession);
    el.btnRecordLive.addEventListener("click", toggleLiveRecording);
    el.btnScreenshot.addEventListener("click", takeScreenshot);
    el.btnExportMp4.addEventListener("click", exportServerMp4);
    el.btnExportCsv.addEventListener("click", exportCsv);

    el.btnClearHistory.addEventListener("click", async () => {
      try {
        await fetch("/api/history", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: "clear" }),
        });
      } catch (_) {}
      state.historyData = [];
      localStorage.removeItem("ft_history_backup");
      renderHistory(false);
      showToast("Seluruh riwayat latihan dihapus.");
    });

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
  }

  document.addEventListener("DOMContentLoaded", init);
})();
