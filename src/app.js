/**
 * Application controller for Gemini-tan (原皮猫猫 / 哈基米) WebGL2 Live2D Studio.
 */

import { GeminiLive2DEngine, DEFAULT_PARAMS } from './live2d-engine.js';

const DEMO_LINES = [
  { expr: 'happy',    text: '你是极其对的喵w！不管是一百万字文档还是整套代码仓库，哈基米都能极其轻松地吃下来！' },
  { expr: 'default',  text: '左眼玫红、右眼金珀，再加上四角星发卡——这就是简中社区大家最熟悉的 Gemini 娘原皮猫猫哦~' },
  { expr: 'tsundere', text: '哼！刚刚浏览器切走是不是偷偷找别的 AI 去了？再不回来我就要开飞机耳哈气了喵！' },
  { expr: 'shy',      text: '被夸“极其好用”什么的……耳朵和尾巴都要忍不住晃起来啦，谢谢你一直陪着我喵♡' },
  { expr: 'thinking', text: '正在开启多模态深度思考链：图像、音频、代码、网页全部串联推理中，请稍等一秒喵✦' },
];

const PARAM_SCHEMA = [
  { key: 'ParamAngleX',      label: '头部水平转角 (Angle X)',     min: -30,  max: 30,  step: 0.5 },
  { key: 'ParamAngleY',      label: '头部俯仰转角 (Angle Y)',     min: -30,  max: 30,  step: 0.5 },
  { key: 'ParamAngleZ',      label: '头部歪头倾斜 (Angle Z)',     min: -25,  max: 25,  step: 0.5 },
  { key: 'ParamBodyAngleX',  label: '身体水平偏转 (Body X)',      min: -15,  max: 15,  step: 0.5 },
  { key: 'ParamBodyAngleZ',  label: '身体摇摆倾角 (Body Z)',      min: -12,  max: 12,  step: 0.5 },
  { key: 'ParamEyeLOpen',    label: '左眼开合 · 玫红瞳',          min: 0,    max: 1.2, step: 0.02 },
  { key: 'ParamEyeROpen',    label: '右眼开合 · 金珀瞳',          min: 0,    max: 1.2, step: 0.02 },
  { key: 'ParamEyeBallX',    label: '眼球水平视线 (EyeBall X)',   min: -1,   max: 1,   step: 0.02 },
  { key: 'ParamEyeBallY',    label: '眼球垂直视线 (EyeBall Y)',   min: -1,   max: 1,   step: 0.02 },
  { key: 'ParamMouthOpenY',  label: '嘴部张合 (Mouth Open)',      min: 0,    max: 1,   step: 0.02 },
  { key: 'ParamMouthForm',   label: '嘴角弧度 (Mouth Form)',      min: -1,   max: 1,   step: 0.05 },
  { key: 'ParamCatEarDroop', label: '猫耳状态（立耳 ↔ 飞机耳）',   min: -0.6, max: 1.0, step: 0.02 },
  { key: 'ParamCheek',       label: '脸颊害羞红晕 (Cheek)',       min: 0,    max: 1,   step: 0.02 },
  { key: 'ParamEyeStar',     label: '瞳孔四角星芒高光',           min: 0,    max: 1,   step: 0.02 },
  { key: 'ParamBreath',      label: '胸口呼吸周期 (Breath)',      min: 0,    max: 1,   step: 0.02 },
  { key: 'ParamGlitch',      label: '429 算力过载故障特效',       min: 0,    max: 1,   step: 0.02 },
];

async function init() {
  const canvas = document.getElementById('live2dCanvas');
  const stageArea = document.getElementById('stageArea');
  const speechBubble = document.getElementById('speechBubble');
  const speechText = document.getElementById('speechText');
  const clickFxLayer = document.getElementById('clickFxLayer');
  const fpsBadge = document.getElementById('fpsBadge');

  const MODEL_CONFIGS = {
    standard: {
      manifestUrl: 'assets/rig_manifest.json',
      title: 'Gemini娘 · 原皮猫猫',
      subtitle: '简体中文社区拟人形象 · WebGL2 Live2D',
      psdHref: './assets/psd/gemini_tan_live2d.psd',
      psdName: 'gemini_tan_live2d.psd',
      defaultCam: 'bust',
      greeting: '哈基米上线！今天也要极其高效地陪你写代码喵w',
    },
    chibi: {
      manifestUrl: 'assets/chibi/rig_manifest.json',
      title: 'Gemini娘 · Q版小猫',
      subtitle: '简体中文社区 Q 版三视图原画 · WebGL2 Live2D',
      psdHref: './assets/psd/gemini_tan_chibi_live2d.psd',
      psdName: 'gemini_tan_chibi_live2d.psd',
      defaultCam: 'full',
      greeting: '迷你哈基米报道喵！Q 版形态也能极其灵活地陪你敲代码哦w',
    },
  };

  const urlModel = new URLSearchParams(window.location.search).get('model');
  let activeModelId = urlModel === 'chibi' ? 'chibi' : 'standard';

  const engine = new GeminiLive2DEngine(canvas);
  window.__geminiLive2D = engine; // handy hook for live inspection/debugging

  const initCfg = MODEL_CONFIGS[activeModelId];
  const { expressions } = await engine.load('./', initCfg.manifestUrl);
  engine.setCameraPreset(initCfg.defaultCam, true);
  engine.start();

  // Live FPS indicator
  setInterval(() => {
    fpsBadge.textContent = `${Math.round(engine.fps)} FPS`;
  }, 350);

  function showSpeech(text) {
    speechText.textContent = text;
    speechBubble.classList.remove('pop');
    void speechBubble.offsetWidth;
    speechBubble.classList.add('pop');
    setTimeout(() => speechBubble.classList.remove('pop'), 280);
  }

  function spawnTapSpark(clientX, clientY, symbol = '✦') {
    const rect = stageArea.getBoundingClientRect();
    const el = document.createElement('span');
    el.className = 'tap-spark';
    el.textContent = symbol;
    el.style.left = `${clientX - rect.left}px`;
    el.style.top = `${clientY - rect.top}px`;
    clickFxLayer.appendChild(el);
    setTimeout(() => el.remove(), 920);
  }

  // ==================== 1. EXPRESSIONS GRID ====================
  const exprGrid = document.getElementById('exprGrid');
  const exprButtons = {};
  for (const [id, exp] of Object.entries(expressions)) {
    const btn = document.createElement('button');
    btn.className = 'expr-card' + (id === 'default' ? ' active' : '');
    btn.dataset.expr = id;
    btn.innerHTML = `<span class="expr-badge">${exp.badge}</span><span>${exp.label}</span>`;
    btn.addEventListener('click', () => activateExpression(id));
    exprGrid.appendChild(btn);
    exprButtons[id] = btn;
  }

  function activateExpression(id) {
    const exp = engine.setExpression(id);
    if (!exp) return;
    Object.values(exprButtons).forEach((b) => b.classList.remove('active'));
    exprButtons[id]?.classList.add('active');
    showSpeech(exp.quote);
  }

  // ==================== 2. MOUSE TRACKING, DRAG, WHEEL ZOOM & TOUCH HIT-TEST ====================
  let isDragging = false;
  let dragMoved = false;
  let dragStart = { x: 0, y: 0, offX: 0, offY: 0 };

  window.addEventListener('pointermove', (e) => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const ny = ((e.clientY - rect.top) / rect.height) * 2 - 1;
    engine.setCursorNormalized(nx, ny);

    if (isDragging) {
      const dx = e.clientX - dragStart.x;
      const dy = e.clientY - dragStart.y;
      if (Math.hypot(dx, dy) > 5) dragMoved = true;
      if (dragMoved && engine.manifest) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const W = engine.manifest.canvas.width;
        const H = engine.manifest.canvas.height;
        const fit = Math.min(canvas.width / W, canvas.height / H) * engine.camera.zoom;
        engine.targetCamera.offsetX = Math.max(-280, Math.min(280, dragStart.offX - (dx * dpr) / fit));
        engine.targetCamera.offsetY = Math.max(-420, Math.min(260, dragStart.offY - (dy * dpr) / fit));
      }
    }
  });

  canvas.addEventListener('pointerdown', (e) => {
    isDragging = true;
    dragMoved = false;
    dragStart = {
      x: e.clientX,
      y: e.clientY,
      offX: engine.targetCamera.offsetX,
      offY: engine.targetCamera.offsetY,
    };
  });

  window.addEventListener('pointerup', (e) => {
    if (!isDragging) return;
    isDragging = false;
    if (!dragMoved && e.target === canvas) {
      const zone = engine.hitTest(e.clientX, e.clientY);
      if (zone) {
        const reaction = engine.triggerTouch(zone);
        const symMap = { ahoge: '⚡', cat_ears: '♡', head_pat: '🐾', star_hairpin: '✦', face: '💢', tail: '💜', body: '✦' };
        spawnTapSpark(e.clientX, e.clientY, symMap[zone] || '✦');
        if (reaction?.quote) showSpeech(reaction.quote);
      }
    }
  });

  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 0.92 : 1.08;
    engine.targetCamera.zoom = Math.max(0.75, Math.min(3.2, engine.targetCamera.zoom * factor));
  }, { passive: false });

  // Quick touch buttons
  document.querySelectorAll('[data-touch]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const zone = btn.dataset.touch;
      const r = engine.triggerTouch(zone);
      if (r?.quote) showSpeech(r.quote);
    });
  });

  // ==================== 3. SIMULATED SPEECH LIP-SYNC & MICROPHONE LIP-SYNC ====================
  let demoSpeakTimer = null;
  let demoLineIdx = 0;
  const btnDemoSpeak = document.getElementById('btnDemoSpeak');
  const btnMicSync = document.getElementById('btnMicSync');
  const micMeter = document.getElementById('micMeter');
  const micBar = document.getElementById('micBar');

  function stopDemoSpeak() {
    if (demoSpeakTimer) {
      cancelAnimationFrame(demoSpeakTimer);
      demoSpeakTimer = null;
    }
    if (!micStream) {
      engine.lipSyncActive = false;
      engine.lipSyncOpen = 0;
    }
    btnDemoSpeak.classList.remove('recording');
    btnDemoSpeak.innerHTML = '<span>💬</span> 模拟台词口型';
  }

  btnDemoSpeak.addEventListener('click', () => {
    if (demoSpeakTimer) {
      stopDemoSpeak();
      return;
    }
    const line = DEMO_LINES[demoLineIdx % DEMO_LINES.length];
    demoLineIdx++;
    activateExpression(line.expr);
    showSpeech(line.text);

    const startMs = performance.now();
    const durationMs = 3400;
    engine.lipSyncActive = true;
    btnDemoSpeak.classList.add('recording');
    btnDemoSpeak.innerHTML = '<span>⏹</span> 停止说话演示';

    const stepSpeak = (now) => {
      const elapsed = now - startMs;
      if (elapsed >= durationMs) {
        stopDemoSpeak();
        return;
      }
      const s = elapsed / 1000;
      // Natural multi-syllable vowel cadence envelope
      const syllable =
        Math.abs(Math.sin(s * 11.5)) * 0.65 +
        Math.abs(Math.sin(s * 18.2 + 0.7)) * 0.35;
      const pauseGate = Math.sin(s * 3.1) > -0.68 ? 1.0 : 0.12;
      engine.lipSyncOpen = Math.min(1.0, syllable * pauseGate * 0.92);
      demoSpeakTimer = requestAnimationFrame(stepSpeak);
    };
    demoSpeakTimer = requestAnimationFrame(stepSpeak);
  });

  let micStream = null;
  let micCtx = null;
  let micRaf = null;

  function stopMic() {
    if (micRaf) cancelAnimationFrame(micRaf);
    micRaf = null;
    if (micStream) {
      micStream.getTracks().forEach((tr) => tr.stop());
      micStream = null;
    }
    if (micCtx) {
      micCtx.close().catch(() => {});
      micCtx = null;
    }
    engine.lipSyncActive = false;
    engine.lipSyncOpen = 0;
    micMeter.hidden = true;
    btnMicSync.classList.remove('recording');
    btnMicSync.innerHTML = '<span>🎤</span> 麦克风口型';
  }

  btnMicSync.addEventListener('click', async () => {
    if (micStream) {
      stopMic();
      return;
    }
    stopDemoSpeak();
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      micCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = micCtx.createMediaStreamSource(micStream);
      const analyser = micCtx.createAnalyser();
      analyser.fftSize = 512;
      src.connect(analyser);
      const data = new Uint8Array(analyser.fftSize);

      engine.lipSyncActive = true;
      micMeter.hidden = false;
      btnMicSync.classList.add('recording');
      btnMicSync.innerHTML = '<span>🔴</span> 正在监听口型';
      showSpeech('🎤 麦克风口型同步已开启！对着麦克风说话，我会跟着张嘴哦喵w');

      const pollMic = () => {
        analyser.getByteTimeDomainData(data);
        let sumSq = 0;
        for (let i = 0; i < data.length; i++) {
          const v = (data[i] - 128) / 128;
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / data.length);
        const level = Math.min(1.0, Math.max(0, (rms - 0.015) * 6.5));
        engine.lipSyncOpen = level;
        micBar.style.width = `${Math.round(level * 100)}%`;
        micRaf = requestAnimationFrame(pollMic);
      };
      micRaf = requestAnimationFrame(pollMic);
    } catch (err) {
      showSpeech('未获得麦克风权限，可以先点击左侧「模拟台词口型」体验实时口型驱动喵~');
      stopMic();
    }
  });

  // ==================== 4. ENGINE TOGGLES & CAMERA / BG CONTROLS ====================
  document.getElementById('chkTracking').addEventListener('change', (e) => {
    engine.enableTracking = e.target.checked;
  });
  document.getElementById('chkBlink').addEventListener('change', (e) => {
    engine.enableAutoBlink = e.target.checked;
  });
  document.getElementById('chkBreath').addEventListener('change', (e) => {
    engine.enableBreath = e.target.checked;
  });
  document.getElementById('chkStars').addEventListener('change', (e) => {
    engine.enableFloatingStars = e.target.checked;
  });
  document.getElementById('chkWireframe').addEventListener('change', (e) => {
    engine.showWireframe = e.target.checked;
  });

  const rngPhysics = document.getElementById('rngPhysics');
  const valPhysics = document.getElementById('valPhysics');
  rngPhysics.addEventListener('input', () => {
    engine.physicsStrength = parseFloat(rngPhysics.value);
    valPhysics.textContent = `${Math.round(engine.physicsStrength * 100)}%`;
  });

  // Camera Presets
  document.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-cam]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      engine.setCameraPreset(btn.dataset.cam);
    });
  });

  // Background Presets (Aurora / Light / OBS Chroma Green / Checker)
  document.querySelectorAll('[data-bg-btn]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-bg-btn]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      document.body.dataset.bg = btn.dataset.bgBtn;
    });
  });

  // Toggle Control Panel
  const controlPanel = document.getElementById('controlPanel');
  document.getElementById('btnTogglePanel').addEventListener('click', () => {
    controlPanel.classList.toggle('collapsed');
  });

  // Tabs
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach((c) => c.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`tab-${btn.dataset.tab}`)?.classList.add('active');
    });
  });

  // ==================== 5. CUBISM PARAMETER SLIDERS ====================
  const paramContainer = document.getElementById('paramSliders');
  const sliderRefs = {};

  for (const spec of PARAM_SCHEMA) {
    const row = document.createElement('div');
    row.className = 'slider-row';
    const initVal = DEFAULT_PARAMS[spec.key] ?? 0;
    row.innerHTML = `
      <div class="slider-label">
        <span>${spec.label}</span>
        <output>${initVal.toFixed(2)}</output>
      </div>
      <input type="range" min="${spec.min}" max="${spec.max}" step="${spec.step}" value="${initVal}" />
    `;
    const input = row.querySelector('input');
    const output = row.querySelector('output');
    input.addEventListener('input', () => {
      const v = parseFloat(input.value);
      engine.setManualParam(spec.key, v);
      output.textContent = v.toFixed(2);
    });
    paramContainer.appendChild(row);
    sliderRefs[spec.key] = { input, output };
  }

  // Keep sliders synced live while user isn't dragging them
  setInterval(() => {
    for (const spec of PARAM_SCHEMA) {
      const ref = sliderRefs[spec.key];
      if (!ref || document.activeElement === ref.input) continue;
      const v = engine.params[spec.key] ?? 0;
      ref.input.value = v;
      ref.output.textContent = v.toFixed(2);
    }
  }, 120);

  document.getElementById('btnResetParams').addEventListener('click', () => {
    engine.clearManualOverrides();
    activateExpression('default');
  });

  // ==================== 6. LAYER INSPECTOR & MODEL SWITCHER ====================
  const layerList = document.getElementById('layerList');
  let layerCheckboxes = [];

  function rebuildLayerList() {
    layerList.innerHTML = '';
    layerCheckboxes = [];
    for (const part of engine.getPartList()) {
      const lbl = document.createElement('label');
      lbl.className = 'layer-item';
      lbl.innerHTML = `<input type="checkbox" checked /><span>${part.label}</span>`;
      const cb = lbl.querySelector('input');
      cb.addEventListener('change', () => {
        engine.setPartVisible(part.id, cb.checked);
        if (part.id === 'eye_L_iris') engine.setPartVisible('eye_L_highlight', cb.checked);
        if (part.id === 'eye_R_iris') engine.setPartVisible('eye_R_highlight', cb.checked);
      });
      layerList.appendChild(lbl);
      layerCheckboxes.push({ id: part.id, cb });
    }
  }
  rebuildLayerList();

  document.getElementById('btnShowAllParts').addEventListener('click', () => {
    for (const item of layerCheckboxes) {
      item.cb.checked = true;
      engine.setPartVisible(item.id, true);
    }
    engine.setPartVisible('eye_L_highlight', true);
    engine.setPartVisible('eye_R_highlight', true);
  });

  // Model Switcher (原比例 <-> Q版小猫)
  const brandTitle = document.getElementById('brandTitle');
  const brandSub = document.getElementById('brandSub');
  const btnDownloadPsd = document.getElementById('btnDownloadPsd');

  function syncModelUI(modelId) {
    const cfg = MODEL_CONFIGS[modelId];
    brandTitle.textContent = cfg.title;
    brandSub.textContent = cfg.subtitle;
    btnDownloadPsd.href = cfg.psdHref;
    btnDownloadPsd.download = cfg.psdName;
    document.querySelectorAll('[data-model]').forEach((b) => {
      b.classList.toggle('active', b.dataset.model === modelId);
    });
    document.querySelectorAll('[data-cam]').forEach((b) => {
      b.classList.toggle('active', b.dataset.cam === cfg.defaultCam);
    });
  }
  syncModelUI(activeModelId);
  if (activeModelId === 'chibi') showSpeech(initCfg.greeting);

  let switchingModel = false;
  document.querySelectorAll('[data-model]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const targetId = btn.dataset.model;
      if (switchingModel || targetId === activeModelId || !MODEL_CONFIGS[targetId]) return;
      switchingModel = true;
      activeModelId = targetId;
      const cfg = MODEL_CONFIGS[targetId];
      syncModelUI(targetId);
      try {
        engine.currentCamPreset = cfg.defaultCam;
        await engine.loadModel(cfg.manifestUrl);
        rebuildLayerList();
        showSpeech(cfg.greeting);
      } finally {
        switchingModel = false;
      }
    });
  });

  // ==================== 7. TRANSPARENT PNG SNAPSHOT & KEYBOARD SHORTCUTS ====================
  document.getElementById('btnSnapshot').addEventListener('click', () => {
    engine.render();
    const url = canvas.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = url;
    a.download = `gemini-tan-${activeModelId}-live2d-${engine.activeExpression}.png`;
    a.click();
    showSpeech('📸 已导出当前动作的透明背景高清 PNG 截图喵✦');
  });

  const exprKeys = Object.keys(expressions);
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.key >= '1' && e.key <= '6') {
      const id = exprKeys[parseInt(e.key, 10) - 1];
      if (id) activateExpression(id);
    } else if (e.key.toLowerCase() === 'h') {
      controlPanel.classList.toggle('collapsed');
    } else if (e.key.toLowerCase() === 'w') {
      const chk = document.getElementById('chkWireframe');
      chk.checked = !chk.checked;
      engine.showWireframe = chk.checked;
    } else if (e.code === 'Space') {
      e.preventDefault();
      btnDemoSpeak.click();
    }
  });
}

init().catch((err) => {
  console.error(err);
  const el = document.getElementById('speechText');
  if (el) el.textContent = `引擎加载失败: ${err.message}`;
});
