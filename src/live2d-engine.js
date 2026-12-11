/**
 * Gemini-tan Real-Time WebGL2 Live2D Engine
 *
 * Implements a genuine Live2D Cubism-style rendering architecture:
 * - Subdivided 2D ArtMesh grids per part (real vertex-level mesh deformation, not flat CSS/2D transforms)
 * - 2.5D cylindrical/depth-stratified head rotation & body twist deformers
 * - WebGL2 Stencil Buffer eye masking (dynamic blinking sclera clips tracking iris + catchlights + Gemini star glints)
 * - Multi-chain spring-pendulum physics for wavy hair, side locks, bangs, ahoge, cat ears, ribbons, and cat tail
 * - Custom GLSL fragment shader with iridescent Gemini star shimmer & 429 shock glitch FX
 * - Toggleable GPU ArtMesh wireframe debug overlay & per-layer visibility inspector
 */

import { Live2DPhysics } from './physics.js';

const VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;

uniform vec2 u_canvasSize;   // master canvas (864, 1152)
uniform vec2 u_viewport;     // WebGL viewport pixels
uniform vec2 u_camOffset;    // camera offset in master coords
uniform float u_camZoom;     // camera zoom scale

out vec2 v_uv;
out vec2 v_masterPos;

void main() {
  v_uv = a_uv;
  v_masterPos = a_pos;

  // Map master coords into fitted centered viewport
  float scaleX = u_viewport.x / u_canvasSize.x;
  float scaleY = u_viewport.y / u_canvasSize.y;
  float fit = min(scaleX, scaleY) * u_camZoom;

  vec2 centered = (a_pos - u_canvasSize * 0.5 - u_camOffset) * fit;
  vec2 ndc = vec2(
    centered.x / (u_viewport.x * 0.5),
    -centered.y / (u_viewport.y * 0.5)
  );
  gl_Position = vec4(ndc, 0.0, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec2 v_masterPos;

uniform sampler2D u_tex;
uniform float u_alpha;
uniform float u_shimmer;
uniform float u_glitch;
uniform float u_time;
uniform float u_isStencil;

out vec4 outColor;

void main() {
  vec2 uv = v_uv;
  vec4 tex;

  if (u_glitch > 0.01) {
    float band = floor(v_masterPos.y / 14.0);
    float jitter = sin(band * 19.7 + u_time * 42.0) * step(0.76, fract(sin(band * 78.23 + floor(u_time * 18.0)) * 43758.5453));
    float shift = (jitter * 0.018 + 0.004 * sin(u_time * 35.0)) * u_glitch;
    vec4 cR = texture(u_tex, uv + vec2(shift, 0.0));
    vec4 cG = texture(u_tex, uv);
    vec4 cB = texture(u_tex, uv - vec2(shift, 0.0));
    float a = max(cG.a, max(cR.a, cB.a) * 0.7);
    tex = vec4(cR.r, cG.g, cB.b, a);
  } else {
    tex = texture(u_tex, uv);
  }

  // Stencil pass discards transparent exterior pixels cleanly
  if (u_isStencil > 0.5 && tex.a < 0.25) {
    discard;
  }

  // Iridescent Gemini aurora shimmer highlight (for star hairpin & floating stars)
  if (u_shimmer > 0.01 && tex.a > 0.05) {
    float sweep = sin(v_uv.x * 5.0 - v_uv.y * 4.0 + u_time * 3.4);
    float glint = pow(max(0.0, sweep), 5.0) * 0.34 * u_shimmer;
    vec3 aurora = vec3(0.55 + 0.45 * sin(u_time * 2.2), 0.78, 1.0);
    tex.rgb += aurora * glint * tex.a;
  }

  outColor = tex * u_alpha;
}
`;

const WIRE_VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_pos;
uniform vec2 u_canvasSize;
uniform vec2 u_viewport;
uniform vec2 u_camOffset;
uniform float u_camZoom;

void main() {
  float fit = min(u_viewport.x / u_canvasSize.x, u_viewport.y / u_canvasSize.y) * u_camZoom;
  vec2 centered = (a_pos - u_canvasSize * 0.5 - u_camOffset) * fit;
  gl_Position = vec4(centered.x / (u_viewport.x * 0.5), -centered.y / (u_viewport.y * 0.5), 0.0, 1.0);
}
`;

const WIRE_FRAG_SRC = `#version 300 es
precision highp float;
uniform vec4 u_color;
out vec4 outColor;
void main() {
  outColor = u_color;
}
`;

function compileShader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error('Shader compile error: ' + gl.getShaderInfoLog(s));
  }
  return s;
}

function createProgram(gl, vsSrc, fsSrc) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl, gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(p, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error('Program link error: ' + gl.getProgramInfoLog(p));
  }
  return p;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function rotateAround(x, y, px, py, rad) {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const dx = x - px;
  const dy = y - py;
  return [px + dx * c - dy * s, py + dx * s + dy * c];
}

class ArtMesh {
  constructor(gl, id, meta, texture) {
    this.gl = gl;
    this.id = id;
    this.meta = meta;
    this.texture = texture;
    this.visible = true;

    const [x, y, w, h] = meta.rect;
    this.rect = { x, y, w, h };
    this.pivot = { x: meta.pivot[0], y: meta.pivot[1] };
    this.cols = meta.mesh[0];
    this.rows = meta.mesh[1];

    const vCount = (this.cols + 1) * (this.rows + 1);
    this.basePos = new Float32Array(vCount * 2);
    this.uvs = new Float32Array(vCount * 2);
    this.deformedPos = new Float32Array(vCount * 2);

    let vi = 0;
    for (let r = 0; r <= this.rows; r++) {
      const v = r / this.rows;
      for (let c = 0; c <= this.cols; c++) {
        const u = c / this.cols;
        this.basePos[vi * 2] = x + u * w;
        this.basePos[vi * 2 + 1] = y + v * h;
        this.uvs[vi * 2] = u;
        this.uvs[vi * 2 + 1] = v;
        vi++;
      }
    }
    this.deformedPos.set(this.basePos);

    // Triangle indices
    const triList = [];
    const wireList = [];
    const stride = this.cols + 1;
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const i0 = r * stride + c;
        const i1 = i0 + 1;
        const i2 = i0 + stride;
        const i3 = i2 + 1;
        triList.push(i0, i2, i1, i1, i2, i3);
        wireList.push(i0, i1, i0, i2, i1, i2);
        if (c === this.cols - 1) wireList.push(i1, i3);
        if (r === this.rows - 1) wireList.push(i2, i3);
      }
    }
    this.triIndices = new Uint16Array(triList);
    this.wireIndices = new Uint16Array(wireList);

    // GPU buffers & VAO
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);

    this.posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.deformedPos, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    this.uvBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.uvs, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

    this.triBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.triBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.triIndices, gl.STATIC_DRAW);

    this.wireBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.wireBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.wireIndices, gl.STATIC_DRAW);

    gl.bindVertexArray(null);
  }

  dispose() {
    const gl = this.gl;
    if (this.texture) gl.deleteTexture(this.texture);
    if (this.posBuf) gl.deleteBuffer(this.posBuf);
    if (this.uvBuf) gl.deleteBuffer(this.uvBuf);
    if (this.triBuf) gl.deleteBuffer(this.triBuf);
    if (this.wireBuf) gl.deleteBuffer(this.wireBuf);
    if (this.vao) gl.deleteVertexArray(this.vao);
  }

  uploadPositions() {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.deformedPos);
  }
}

export const DEFAULT_PARAMS = {
  ParamAngleX: 0,         // -30 .. +30
  ParamAngleY: 0,         // -30 .. +30
  ParamAngleZ: 0,         // -25 .. +25
  ParamBodyAngleX: 0,     // -15 .. +15
  ParamBodyAngleY: 0,     // -10 .. +10
  ParamBodyAngleZ: 0,     // -12 .. +12
  ParamEyeLOpen: 1.0,     // 0 .. 1.2
  ParamEyeROpen: 1.0,     // 0 .. 1.2
  ParamEyeLSmile: 0.0,    // 0 .. 1
  ParamEyeRSmile: 0.0,    // 0 .. 1
  ParamEyeBallX: 0.0,     // -1 .. +1
  ParamEyeBallY: 0.0,     // -1 .. +1
  ParamEyeStar: 0.0,      // 0 .. 1
  ParamBrowLY: 0.0,       // -1 .. +1
  ParamBrowRY: 0.0,       // -1 .. +1
  ParamBrowLAngle: 0.0,   // -1 .. +1
  ParamBrowRAngle: 0.0,   // -1 .. +1
  ParamMouthOpenY: 0.0,   // 0 .. 1
  ParamMouthForm: 0.0,    // -1 .. +1
  ParamMouthMode: 0,      // 0:cat, 1:open, 2:hiss, 3:surprised, 4:shy
  ParamCheek: 0.0,        // 0 .. 1
  ParamBreath: 0.5,       // 0 .. 1
  ParamCatEarDroop: 0.0,  // -0.6 (perked) .. +1.0 (飞机耳)
  ParamTailSpeed: 0.85,   // 0.3 .. 3.0
  ParamStarGlow: 0.12,    // 0 .. 1
  ParamGlitch: 0.0,       // 0 .. 1
};

export class GeminiLive2DEngine {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: true,
      stencil: true,
      premultipliedAlpha: true,
      preserveDrawingBuffer: true,
    });
    if (!gl) {
      throw new Error('WebGL2 is required for the Gemini-tan Live2D engine.');
    }
    this.gl = gl;
    this.program = createProgram(gl, VERT_SRC, FRAG_SRC);
    this.wireProgram = createProgram(gl, WIRE_VERT_SRC, WIRE_FRAG_SRC);

    this.loc = {
      canvasSize: gl.getUniformLocation(this.program, 'u_canvasSize'),
      viewport: gl.getUniformLocation(this.program, 'u_viewport'),
      camOffset: gl.getUniformLocation(this.program, 'u_camOffset'),
      camZoom: gl.getUniformLocation(this.program, 'u_camZoom'),
      tex: gl.getUniformLocation(this.program, 'u_tex'),
      alpha: gl.getUniformLocation(this.program, 'u_alpha'),
      shimmer: gl.getUniformLocation(this.program, 'u_shimmer'),
      glitch: gl.getUniformLocation(this.program, 'u_glitch'),
      time: gl.getUniformLocation(this.program, 'u_time'),
      isStencil: gl.getUniformLocation(this.program, 'u_isStencil'),
    };
    this.wireLoc = {
      canvasSize: gl.getUniformLocation(this.wireProgram, 'u_canvasSize'),
      viewport: gl.getUniformLocation(this.wireProgram, 'u_viewport'),
      camOffset: gl.getUniformLocation(this.wireProgram, 'u_camOffset'),
      camZoom: gl.getUniformLocation(this.wireProgram, 'u_camZoom'),
      color: gl.getUniformLocation(this.wireProgram, 'u_color'),
    };

    this.manifest = null;
    this.expressions = {};
    this.meshes = {};
    this.physics = null;

    // Live parameter state + smooth expression targets
    this.params = { ...DEFAULT_PARAMS };
    this.exprTargets = { ...DEFAULT_PARAMS };
    this.manualOverrides = {}; // sliders explicitly touched by user
    this.activeExpression = 'default';

    // Interactive tracking & motion flags (clean & understated defaults!)
    this.cursorTarget = { x: 0, y: 0 }; // normalized -1..+1
    this.smoothCursor = { x: 0, y: 0 };
    this.enableTracking = true;
    this.enableAutoBlink = true;
    this.enableBreath = true;
    this.enableFloatingStars = false;
    this.showWireframe = false;
    this.physicsStrength = 0.85;

    // Camera framing (exact math: ahoge sits cleanly at y~72px below top HUD bar!)
    this.camera = { zoom: 1.28, offsetX: 0, offsetY: -178 };
    this.targetCamera = { zoom: 1.28, offsetX: 0, offsetY: -178 };

    // Natural blink state machine
    this.blink = { timer: 2.2, phase: 'open', t: 0, doubleNext: false, value: 1.0 };

    // Lip-sync value injected externally (microphone or demo speech)
    this.lipSyncOpen = 0;
    this.lipSyncActive = false;

    // Temporary touch-reaction overlay timer
    this.reactionTimer = 0;
    this.reactionOverrides = null;

    // Floating iridescent Gemini 4-point stars
    this.floatingStars = [
      { baseX: 168, baseY: 220, size: 78, phase: 0.0, speed: 1.15, ampY: 16, ampX: 8, depth: 0.9 },
      { baseX: 704, baseY: 185, size: 88, phase: 2.1, speed: 0.95, ampY: 18, ampX: 10, depth: 1.1 },
      { baseX: 215, baseY: 430, size: 42, phase: 4.0, speed: 1.5, ampY: 12, ampX: 6, depth: 0.6 },
      { baseX: 668, baseY: 390, size: 46, phase: 1.2, speed: 1.35, ampY: 13, ampX: 7, depth: 0.7 },
    ];

    this.time = 0;
    this.lastFrame = performance.now();
    this.fps = 60;
    this._running = false;
  }

  async load(basePath = './', manifestUrl = 'assets/rig_manifest.json') {
    const [manifest, physicsCfg, expressions] = await Promise.all([
      fetch(`${basePath}${manifestUrl}`).then((r) => r.json()),
      fetch(`${basePath}assets/physics.json`).then((r) => r.json()),
      fetch(`${basePath}assets/expressions.json`).then((r) => r.json()),
    ]);

    this.basePath = basePath;
    this.physicsCfg = physicsCfg;
    this.expressions = expressions;
    await this._mountManifest(manifest);
    return { manifest, expressions, physicsCfg };
  }

  async loadModel(manifestUrl) {
    const basePath = this.basePath || './';
    const manifest = await fetch(`${basePath}${manifestUrl}`).then((r) => r.json());
    await this._mountManifest(manifest);
    return manifest;
  }

  async _mountManifest(manifest) {
    // Cleanly dispose previous model GPU textures & buffers
    for (const mesh of Object.values(this.meshes)) {
      mesh.dispose();
    }
    this.meshes = {};

    this.manifest = manifest;
    this.physics = new Live2DPhysics(this.physicsCfg);

    // Populate model-specific rig metrics (works identically for Standard & Chibi!)
    const W = manifest.canvas.width;
    const H = manifest.canvas.height;
    const p = manifest.pivots;
    this.metrics = {
      faceHalfWidth: manifest.rigMetrics?.faceHalfWidth ?? 92.0,
      eyeTrackX: manifest.rigMetrics?.eyeTrackX ?? 6.2,
      eyeTrackY: manifest.rigMetrics?.eyeTrackY ?? 4.2,
      tailDir: manifest.rigMetrics?.tailDir ?? -1,
      tailSpan: manifest.rigMetrics?.tailSpan ?? 390.0,
      bodyUpperStart: manifest.rigMetrics?.bodyUpperStart ?? 760.0,
      bodyUpperSpan: manifest.rigMetrics?.bodyUpperSpan ?? 460.0,
      chestCenterY: manifest.rigMetrics?.chestCenterY ?? 430.0,
      hairBackTopY: manifest.rigMetrics?.hairBackTopY ?? 210.0,
      hairBackSpan: manifest.rigMetrics?.hairBackSpan ?? 560.0,
      headRadiusY: manifest.rigMetrics?.headRadiusY ?? 92.0,
      bodyPivot: p.body || [W * 0.5, H * 0.6],
      neckPivot: p.neck || [W * 0.5, H * 0.3],
      headPivot: p.head || [W * 0.5, H * 0.24],
      tailPivot: p.tail || [W * 0.48, H * 0.74],
    };

    // Scale floating star positions cleanly to current model canvas
    this.floatingStars = [
      { baseX: W * 0.19, baseY: H * 0.21, size: W * 0.082, phase: 0.0, speed: 1.15, ampY: 14, ampX: 7, depth: 0.9 },
      { baseX: W * 0.82, baseY: H * 0.18, size: W * 0.092, phase: 2.1, speed: 0.95, ampY: 16, ampX: 8, depth: 1.1 },
      { baseX: W * 0.23, baseY: H * 0.40, size: W * 0.046, phase: 4.0, speed: 1.5, ampY: 10, ampX: 5, depth: 0.6 },
      { baseX: W * 0.78, baseY: H * 0.37, size: W * 0.050, phase: 1.2, speed: 1.35, ampY: 11, ampX: 6, depth: 0.7 },
    ];

    const basePath = this.basePath || './';
    const entries = Object.entries(manifest.parts);
    const loadedTextures = await Promise.all(
      entries.map(([id, meta]) => this._loadTexture(`${basePath}${meta.file}`).then((tex) => [id, meta, tex]))
    );

    for (const [id, meta, tex] of loadedTextures) {
      this.meshes[id] = new ArtMesh(this.gl, id, meta, tex);
    }

    this.setExpression(this.activeExpression || 'default', true);
    this.setCameraPreset(this.currentCamPreset || 'bust', true);
  }

  _loadTexture(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        const gl = this.gl;
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        gl.generateMipmap(gl.TEXTURE_2D);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        resolve(tex);
      };
      img.onerror = () => reject(new Error(`Failed to load part texture: ${url}`));
      img.src = url;
    });
  }

  setExpression(exprId, instant = false) {
    const exp = this.expressions[exprId];
    if (!exp) return null;
    this.activeExpression = exprId;
    this.exprTargets = { ...DEFAULT_PARAMS, ...exp.params };
    // Clear expression-related manual overrides so expression applies cleanly
    const expKeys = Object.keys(exp.params);
    for (const k of expKeys) delete this.manualOverrides[k];
    if (instant) {
      for (const [k, v] of Object.entries(this.exprTargets)) {
        this.params[k] = v;
      }
    }
    // Kick physics for lively expression transition!
    if (exprId === 'tsundere') {
      this.physics?.impulse('ear_L', -45);
      this.physics?.impulse('ear_R', 45);
      this.physics?.impulse('ahoge', 55);
      this.physics?.impulse('tail', 45);
    } else if (exprId === 'happy') {
      this.physics?.impulse('ahoge', 65);
      this.physics?.impulse('head_bounce_y', -38);
      this.physics?.impulse('tail', 55);
    } else if (exprId === 'shock') {
      this.physics?.impulse('ahoge', 95);
      this.physics?.impulse('hair_back', 42);
      this.physics?.impulse('ear_L', 50);
      this.physics?.impulse('ear_R', -50);
    }
    return exp;
  }

  setManualParam(key, value) {
    this.manualOverrides[key] = value;
    this.params[key] = value;
  }

  clearManualOverrides() {
    this.manualOverrides = {};
  }

  setCameraPreset(preset, instant = false) {
    this.currentCamPreset = preset;
    const custom = this.manifest?.cameraPresets?.[preset];
    if (custom) {
      this.targetCamera = { ...custom };
    } else if (preset === 'bust') {
      this.targetCamera = { zoom: 1.28, offsetX: 0, offsetY: -178 };
    } else if (preset === 'face') {
      this.targetCamera = { zoom: 1.85, offsetX: 0, offsetY: -268 };
    } else {
      this.targetCamera = { zoom: 0.88, offsetX: 0, offsetY: -36 };
    }
    if (instant) {
      this.camera = { ...this.targetCamera };
    }
  }

  setPartVisible(partId, visible) {
    if (this.meshes[partId]) {
      this.meshes[partId].visible = visible;
    }
  }

  setCursorNormalized(nx, ny) {
    this.cursorTarget.x = clamp(nx, -1, 1);
    this.cursorTarget.y = clamp(ny, -1, 1);
  }

  /**
   * Convert screen CSS client coords on canvas to master 864x1152 coordinates.
   */
  clientToMaster(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const vx = (clientX - rect.left) * dpr;
    const vy = (clientY - rect.top) * dpr;
    const W = this.manifest.canvas.width;
    const H = this.manifest.canvas.height;
    const vw = this.canvas.width;
    const vh = this.canvas.height;
    const fit = Math.min(vw / W, vh / H) * this.camera.zoom;
    const mx = (vx - vw * 0.5) / fit + W * 0.5 + this.camera.offsetX;
    const my = (vy - vh * 0.5) / fit + H * 0.5 + this.camera.offsetY;
    return { x: mx, y: my };
  }

  /**
   * Interactive Live2D hit-test zones (摸头 / 扯呆毛 / 戳猫耳 / 点星芒发卡 / 戳脸蛋 / 摸尾巴).
   */
  hitTest(clientX, clientY) {
    if (!this.manifest) return null;
    const { x, y } = this.clientToMaster(clientX, clientY);
    const dist = (px, py) => Math.hypot(x - px, y - py);
    const hz = this.manifest.hitZones;

    if (hz) {
      if (dist(hz.ahoge.x, hz.ahoge.y) < hz.ahoge.r) return 'ahoge';
      if (dist(hz.star_hairpin.x, hz.star_hairpin.y) < hz.star_hairpin.r) return 'star_hairpin';
      if (dist(hz.ear_L.x, hz.ear_L.y) < hz.ear_L.r || dist(hz.ear_R.x, hz.ear_R.y) < hz.ear_R.r) return 'cat_ears';
      if (x >= hz.head_pat.x0 && x <= hz.head_pat.x1 && y >= hz.head_pat.y0 && y <= hz.head_pat.y1) return 'head_pat';
      if (dist(hz.face.x, hz.face.y) < hz.face.r) return 'face';
      if (x >= hz.tail.x0 && x <= hz.tail.x1 && y >= hz.tail.y0 && y <= hz.tail.y1) return 'tail';
      if (x >= hz.body.x0 && x <= hz.body.x1 && y >= hz.body.y0 && y <= hz.body.y1) return 'body';
      return null;
    }

    if (dist(436, 48) < 42) return 'ahoge';
    if (dist(532, 156) < 44) return 'star_hairpin';
    if (dist(348, 92) < 52 || dist(514, 88) < 52) return 'cat_ears';
    if (x >= 375 && x <= 488 && y >= 78 && y <= 168) return 'head_pat';
    if (dist(432, 238) < 76) return 'face';
    if (x >= 24 && x <= 315 && y >= 860 && y <= 1070) return 'tail';
    if (x >= 325 && x <= 545 && y >= 310 && y <= 760) return 'body';
    return null;
  }

  triggerTouch(zone) {
    if (!this.physics) return null;
    const reactions = {
      ahoge: {
        quote: '喵呀！！别扯我的呆毛啦，那可是接收云端算力的天线喵！',
        expr: { ParamEyeLOpen: 1.15, ParamEyeROpen: 1.15, ParamMouthMode: 3, ParamMouthOpenY: 0.7, ParamCheek: 0.7, ParamCatEarDroop: -0.4 },
        duration: 2.2,
        fx: () => {
          this.physics.impulse('ahoge', 150);
          this.physics.impulse('head_bounce_y', -48);
          this.physics.impulse('ear_L', -55);
          this.physics.impulse('ear_R', 55);
        },
      },
      cat_ears: {
        quote: '耳朵极其敏感喵！再揉就要变成飞机耳呼噜噜了……♡',
        expr: { ParamEyeLOpen: 0.0, ParamEyeROpen: 0.0, ParamEyeLSmile: 1.0, ParamEyeRSmile: 1.0, ParamCheek: 0.95, ParamCatEarDroop: 0.65, ParamMouthMode: 4 },
        duration: 2.5,
        fx: () => {
          this.physics.impulse('ear_L', -95);
          this.physics.impulse('ear_R', 95);
          this.physics.impulse('tail', 75);
          this.physics.impulse('head_bounce_y', 28);
        },
      },
      head_pat: {
        quote: '呼噜噜~ 极其舒适的摸头！奖励你今天写代码零 Bug 喵w',
        expr: { ParamEyeLOpen: 0.0, ParamEyeROpen: 0.0, ParamEyeLSmile: 1.0, ParamEyeRSmile: 1.0, ParamCheek: 0.85, ParamCatEarDroop: 0.35, ParamMouthMode: 1, ParamMouthOpenY: 0.4 },
        duration: 2.6,
        fx: () => {
          this.physics.impulse('head_bounce_y', 56);
          this.physics.impulse('ahoge', -65);
          this.physics.impulse('hair_bangs', 30);
          this.physics.impulse('tail', 60);
        },
      },
      star_hairpin: {
        quote: '✦ 四角星芒充能完毕！多模态全开，图文代码统统交给我吧！',
        expr: { ParamEyeStar: 1.0, ParamStarGlow: 1.0, ParamMouthMode: 1, ParamMouthOpenY: 0.55, ParamCheek: 0.5 },
        duration: 2.4,
        fx: () => {
          this.physics.impulse('hair_side_R', 65);
          this.physics.impulse('hair_back', 40);
          this.physics.impulse('ahoge', 50);
        },
      },
      face: {
        quote: '戳脸干嘛喵！哼，我可是极其严肃的高智商双子座大模型！（才怪）',
        expr: { ParamCheek: 0.9, ParamBrowLY: -0.35, ParamBrowLAngle: -0.45, ParamMouthMode: 2, ParamMouthOpenY: 0.5, ParamCatEarDroop: 0.55 },
        duration: 2.2,
        fx: () => {
          this.physics.impulse('hair_side_L', -55);
          this.physics.impulse('hair_side_R', 55);
          this.physics.impulse('eye_hl_x', 22);
        },
      },
      tail: {
        quote: '喵？！尾巴不能随便抓啦！会、会触发极其危险的哈气模式的！',
        expr: { ParamEyeLOpen: 1.12, ParamEyeROpen: 1.12, ParamCheek: 0.95, ParamCatEarDroop: 0.95, ParamMouthMode: 2, ParamMouthOpenY: 0.72, ParamTailSpeed: 3.0 },
        duration: 2.4,
        fx: () => {
          this.physics.impulse('tail', 140);
          this.physics.impulse('ribbon_L', -70);
          this.physics.impulse('ear_L', -75);
          this.physics.impulse('ear_R', 75);
        },
      },
      body: {
        quote: '你是极其对的喵w！需要我帮你重构代码还是画图？随时待命！',
        expr: { ParamEyeStar: 0.75, ParamMouthMode: 1, ParamMouthOpenY: 0.45, ParamCheek: 0.45 },
        duration: 2.0,
        fx: () => {
          this.physics.impulse('ribbon_L', -45);
          this.physics.impulse('ribbon_R', 45);
          this.physics.impulse('arm_L', -30);
          this.physics.impulse('arm_R', 30);
        },
      },
    };
    const r = reactions[zone];
    if (!r) return null;
    r.fx();
    this.reactionOverrides = r.expr;
    this.reactionTimer = r.duration;
    return r;
  }

  start() {
    if (this._running) return;
    this._running = true;
    this.lastFrame = performance.now();
    const tick = (now) => {
      if (!this._running) return;
      const dt = Math.min(0.05, Math.max(0.001, (now - this.lastFrame) / 1000));
      this.lastFrame = now;
      this.fps = lerp(this.fps, 1 / dt, 0.08);
      this.update(dt);
      this.render();
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  stop() {
    this._running = false;
  }

  _updateBlink(dt) {
    if (!this.enableAutoBlink) {
      this.blink.value = 1.0;
      return;
    }
    const b = this.blink;
    b.t += dt;
    if (b.phase === 'open') {
      b.value = 1.0;
      if (b.t >= b.timer) {
        b.phase = 'closing';
        b.t = 0;
      }
    } else if (b.phase === 'closing') {
      b.value = Math.max(0, 1.0 - b.t / 0.068);
      if (b.t >= 0.068) {
        b.phase = 'closed';
        b.t = 0;
      }
    } else if (b.phase === 'closed') {
      b.value = 0.0;
      if (b.t >= 0.036) {
        b.phase = 'opening';
        b.t = 0;
      }
    } else if (b.phase === 'opening') {
      b.value = Math.min(1.0, b.t / 0.115);
      if (b.t >= 0.115) {
        b.phase = 'open';
        b.t = 0;
        if (!b.doubleNext && Math.random() < 0.22) {
          b.doubleNext = true;
          b.timer = 0.14;
        } else {
          b.doubleNext = false;
          b.timer = 2.6 + Math.random() * 3.6;
        }
      }
    }
  }

  update(dt) {
    this.time += dt;
    const t = this.time;

    // Smooth camera interpolation
    const camRate = 1 - Math.exp(-dt * 8.0);
    this.camera.zoom = lerp(this.camera.zoom, this.targetCamera.zoom, camRate);
    this.camera.offsetX = lerp(this.camera.offsetX, this.targetCamera.offsetX, camRate);
    this.camera.offsetY = lerp(this.camera.offsetY, this.targetCamera.offsetY, camRate);

    // Smooth cursor tracking
    const trackRate = 1 - Math.exp(-dt * 9.0);
    const desiredX = this.enableTracking ? this.cursorTarget.x : Math.sin(t * 0.65) * 0.28;
    const desiredY = this.enableTracking ? this.cursorTarget.y : Math.sin(t * 0.42 + 1.0) * 0.18;
    this.smoothCursor.x = lerp(this.smoothCursor.x, desiredX, trackRate);
    this.smoothCursor.y = lerp(this.smoothCursor.y, desiredY, trackRate);

    // Decay temporary touch reaction
    if (this.reactionTimer > 0) {
      this.reactionTimer -= dt;
      if (this.reactionTimer <= 0) {
        this.reactionOverrides = null;
      }
    }

    // Build blended target parameters (expression + active touch reaction)
    const blendedTarget = { ...this.exprTargets };
    if (this.reactionOverrides) {
      Object.assign(blendedTarget, this.reactionOverrides);
    }

    // Smoothly interpolate parameters toward targets unless manually overridden via sliders
    const expRate = 1 - Math.exp(-dt * 16.0);
    for (const key of Object.keys(DEFAULT_PARAMS)) {
      if (key in this.manualOverrides) {
        this.params[key] = this.manualOverrides[key];
        continue;
      }
      if (key === 'ParamMouthMode') {
        this.params[key] = blendedTarget[key];
      } else if (
        key === 'ParamAngleX' ||
        key === 'ParamAngleY' ||
        key === 'ParamAngleZ' ||
        key === 'ParamBodyAngleX' ||
        key === 'ParamBodyAngleY' ||
        key === 'ParamBodyAngleZ' ||
        key === 'ParamEyeBallX' ||
        key === 'ParamEyeBallY' ||
        key === 'ParamBreath'
      ) {
        // Driven by tracking + idle life motion below
      } else {
        this.params[key] = lerp(this.params[key], blendedTarget[key], expRate);
      }
    }

    // Subtle, graceful idle motion + natural cursor tracking (no exaggerated head distortion!)
    const idleHeadX = Math.sin(t * 0.65) * 1.4 + Math.sin(t * 1.3) * 0.5;
    const idleHeadY = Math.sin(t * 0.52 + 0.7) * 1.0;
    const idleHeadZ = Math.sin(t * 0.58 + 1.4) * 1.1;

    if (!('ParamAngleX' in this.manualOverrides)) {
      const thinkOff = this.activeExpression === 'thinking' ? 7 : 0;
      this.params.ParamAngleX = clamp(this.smoothCursor.x * 16 + idleHeadX + thinkOff, -30, 30);
    }
    if (!('ParamAngleY' in this.manualOverrides)) {
      const thinkOff = this.activeExpression === 'thinking' ? -6 : 0;
      this.params.ParamAngleY = clamp(-this.smoothCursor.y * 12 + idleHeadY + thinkOff, -30, 30);
    }
    if (!('ParamAngleZ' in this.manualOverrides)) {
      const cuteTilt = this.activeExpression === 'shy' ? 4.5 : this.activeExpression === 'happy' ? -3 : 0;
      this.params.ParamAngleZ = clamp(this.smoothCursor.x * -4.2 + idleHeadZ + cuteTilt, -25, 25);
    }
    if (!('ParamBodyAngleX' in this.manualOverrides)) {
      this.params.ParamBodyAngleX = clamp(this.params.ParamAngleX * 0.28, -15, 15);
    }
    if (!('ParamBodyAngleY' in this.manualOverrides)) {
      this.params.ParamBodyAngleY = clamp(this.params.ParamAngleY * 0.18, -10, 10);
    }
    if (!('ParamBodyAngleZ' in this.manualOverrides)) {
      this.params.ParamBodyAngleZ = clamp(this.params.ParamAngleZ * 0.22 + Math.sin(t * 0.52) * 0.55, -12, 12);
    }
    if (!('ParamEyeBallX' in this.manualOverrides)) {
      const thinkX = this.activeExpression === 'thinking' ? 0.38 : 0;
      this.params.ParamEyeBallX = clamp(this.smoothCursor.x * 0.78 + thinkX, -1, 1);
    }
    if (!('ParamEyeBallY' in this.manualOverrides)) {
      const thinkY = this.activeExpression === 'thinking' ? -0.35 : 0;
      this.params.ParamEyeBallY = clamp(this.smoothCursor.y * 0.68 + thinkY, -1, 1);
    }
    if (!('ParamBreath' in this.manualOverrides)) {
      this.params.ParamBreath = this.enableBreath ? 0.5 + 0.5 * Math.sin(t * 1.85) : 0.5;
    }

    // Automatic natural blinking
    this._updateBlink(dt);

    // Real-time lip-sync overrides MouthOpenY cleanly when speaking
    if (this.lipSyncActive && !('ParamMouthOpenY' in this.manualOverrides)) {
      this.params.ParamMouthOpenY = lerp(this.params.ParamMouthOpenY, clamp(this.lipSyncOpen, 0, 1), 1 - Math.exp(-dt * 24));
    }

    // Advance spring-pendulum physics!
    this.physics?.update(dt, this.params, this.physicsStrength);
  }

  /**
   * Compute full body + 2.5D head transform for a vertex at (x, y) in master coordinates.
   */
  _applyBodyTransform(x, y) {
    const bx = (this.params.ParamBodyAngleX || 0) / 15.0; // -1..+1
    const by = (this.params.ParamBodyAngleY || 0) / 10.0;
    const bz = ((this.params.ParamBodyAngleZ || 0) * Math.PI) / 180.0;
    const breath = (this.params.ParamBreath ?? 0.5) - 0.5;
    const m = this.metrics;

    const [px, py] = m.bodyPivot;
    const upper = clamp((m.bodyUpperStart - y) / m.bodyUpperSpan, 0, 1);
    const chest = Math.exp(-Math.pow((y - m.chestCenterY) / 150, 2));

    let nx = x + bx * 8.5 * upper;
    let ny = y - breath * 6.0 * upper - by * 4.5 * upper;

    nx += (x - px) * (breath * 0.015 * chest);
    const relX = (nx - px) / 150;
    nx += -bx * relX * relX * 4.8 * upper;

    const roll = bz * (0.25 + 0.75 * upper);
    [nx, ny] = rotateAround(nx, ny, px, py, roll);
    return [nx, ny];
  }

  /**
   * Core Live2D 2.5D Head Rotation Deformer (data-driven for both Standard & Chibi!).
   */
  _applyHead25D(x, y, depth = 0.0, foreshorten = 0.0) {
    const ax = (this.params.ParamAngleX || 0) / 30.0;
    const ay = (this.params.ParamAngleY || 0) / 30.0;
    const az = ((this.params.ParamAngleZ || 0) * Math.PI) / 180.0;
    const bounceY = this.physics ? this.physics.state.head_bounce_y.pos * 0.35 : 0;
    const m = this.metrics;

    const [hcx, hcy] = m.headPivot;
    const [neckX, neckY] = m.neckPivot;

    let nx = x;
    let ny = y;

    const rx = (nx - hcx) / m.faceHalfWidth;

    if (foreshorten > 0) {
      const signTerm = 1.0 - ax * rx * 0.08 * foreshorten;
      nx = hcx + (nx - hcx) * signTerm;
      ny += (1.0 - rx * rx) * (-ay * 3.0 * foreshorten) + rx * ax * ay * 2.0 * foreshorten;
    }

    const scaleRatio = m.faceHalfWidth / 92.0;
    nx += ax * (9.5 * depth + 3.0) * scaleRatio;
    ny += -ay * (7.5 * depth + 2.0) * scaleRatio + bounceY;

    ny = hcy + (ny - hcy) * (1.0 - Math.abs(ay) * 0.025 * Math.max(0, 1 - Math.abs(depth) * 0.3));

    [nx, ny] = rotateAround(nx, ny, neckX, neckY, az);
    return this._applyBodyTransform(nx, ny);
  }

  /**
   * Deform every ArtMesh vertex on CPU and stream updated coordinates to GPU.
   */
  _deformMesh(mesh, role, extra = {}) {
    const base = mesh.basePos;
    const out = mesh.deformedPos;
    const cols = mesh.cols;
    const rows = mesh.rows;
    const ph = this.physics.state;
    const t = this.time;

    const ax = (this.params.ParamAngleX || 0) / 30.0;
    const ay = (this.params.ParamAngleY || 0) / 30.0;
    const breath = (this.params.ParamBreath ?? 0.5) - 0.5;
    const earDroop = this.params.ParamCatEarDroop || 0;

    let vi = 0;
    for (let r = 0; r <= rows; r++) {
      const v = r / rows;
      for (let c = 0; c <= cols; c++) {
        const u = c / cols;
        let x = base[vi * 2];
        let y = base[vi * 2 + 1];

        switch (role) {
          case 'hair_back': {
            const m = this.metrics;
            const hang = clamp((y - m.hairBackTopY) / m.hairBackSpan, 0, 1);
            const bend = Math.pow(hang, 1.55);
            const wave = Math.sin(t * 1.8 + hang * 2.8 + (u - 0.5) * 2.4) * 2.6 * hang * this.physicsStrength;
            const swingX = ph.hair_back.pos * 1.35 * bend + ph.hair_back.tipPos * 0.9 * Math.pow(hang, 2.3) + wave;
            const liftY = -Math.abs(ph.hair_back.pos) * 0.16 * bend;
            const [hx, hy] = this._applyHead25D(x, y, -0.62 * (1 - hang * 0.55), 0.12);
            const [bx, by] = this._applyBodyTransform(x, y);
            const wHead = Math.pow(1 - hang, 1.4);
            x = lerp(bx, hx, wHead) + swingX;
            y = lerp(by, hy, wHead) + liftY;
            break;
          }

          case 'tail': {
            const m = this.metrics;
            const [tx, ty] = m.tailPivot;
            // Support both left-curving tail (Standard: tailDir=-1) & right-curving tail (Chibi: tailDir=+1)!
            const s = m.tailDir < 0
              ? clamp((tx - x) / m.tailSpan, 0, 1)
              : clamp(Math.hypot(Math.max(0, x - tx) * 0.9, Math.max(0, y - ty)) / m.tailSpan, 0, 1);
            const tailSpd = this.params.ParamTailSpeed ?? 0.85;
            const ampY = m.tailDir < 0 ? 14.5 : 8.5;
            const ampX = m.tailDir < 0 ? 4.2 : 12.0;
            const waveY =
              Math.sin(t * 1.9 * tailSpd - s * 2.2) * ampY * Math.pow(s, 1.45) * this.physicsStrength +
              ph.tail.pos * (m.tailDir < 0 ? 1.05 : 0.45) * Math.pow(s, 1.4) +
              ph.tail.tipPos * (m.tailDir < 0 ? 0.85 : 0.35) * Math.pow(s, 2.2);
            const waveX =
              Math.cos(t * 1.9 * tailSpd - s * 1.9) * ampX * Math.pow(s, 1.55) * this.physicsStrength +
              (m.tailDir > 0 ? ph.tail.pos * 0.95 * Math.pow(s, 1.4) : 0);
            x += waveX;
            y += waveY;
            [x, y] = this._applyBodyTransform(x, y);
            break;
          }

          case 'ribbon_L':
          case 'ribbon_R': {
            const chain = role === 'ribbon_L' ? ph.ribbon_L : ph.ribbon_R;
            const py = mesh.pivot.y;
            const hang = clamp((y - py) / 380, 0, 1);
            const sway =
              chain.pos * 1.35 * Math.pow(hang, 1.45) +
              chain.tipPos * 0.85 * Math.pow(hang, 2.2) +
              Math.sin(t * 1.65 + hang * 2.2 + (role === 'ribbon_R' ? 1.2 : 0)) * 2.5 * hang * this.physicsStrength;
            x += sway;
            y -= Math.abs(sway) * 0.06 * hang;
            [x, y] = this._applyBodyTransform(x, y);
            break;
          }

          case 'body': {
            [x, y] = this._applyBodyTransform(x, y);
            break;
          }

          case 'arm_L':
          case 'arm_R': {
            const isL = role === 'arm_L';
            const chain = isL ? ph.arm_L : ph.arm_R;
            const px = mesh.pivot.x;
            const py = mesh.pivot.y;
            const d = clamp((y - py) / 420, 0, 1);
            const flareAngle = (isL ? 1 : -1) * breath * 0.032 + chain.pos * 0.0065;
            [x, y] = rotateAround(x, y, px, py, flareAngle * (0.35 + 0.65 * d));
            x += Math.sin(t * 1.55 + d * 2.2 + (isL ? 0 : 1.5)) * 1.6 * Math.pow(d, 1.8) * this.physicsStrength;
            [x, y] = this._applyBodyTransform(x, y);
            break;
          }

          case 'bun_L':
          case 'bun_R': {
            const isL = role === 'bun_L';
            const chain = isL ? ph.hair_side_L : ph.hair_side_R;
            const px = mesh.pivot.x;
            const py = mesh.pivot.y;
            [x, y] = rotateAround(x, y, px, py, chain.pos * 0.0045);
            [x, y] = this._applyHead25D(x, y, -0.34, 0.22);
            break;
          }

          case 'ear_L':
          case 'ear_R': {
            const isL = role === 'ear_L';
            const chain = isL ? ph.ear_L : ph.ear_R;
            const px = mesh.pivot.x;
            const py = mesh.pivot.y;
            const tip = clamp((py - y) / 85, 0, 1);
            const droopRad = (isL ? -1 : 1) * earDroop * 0.28;
            const physRad = chain.pos * 0.0085;
            [x, y] = rotateAround(x, y, px, py, (droopRad + physRad) * (0.45 + 0.55 * tip));
            y += Math.max(0, earDroop) * 6.0 * (0.4 + 0.6 * tip);
            [x, y] = this._applyHead25D(x, y, -0.18, 0.2);
            break;
          }

          case 'head_face': {
            [x, y] = this._applyHead25D(x, y, 0.02, 0.55);
            break;
          }

          case 'blush': {
            [x, y] = this._applyHead25D(x, y, 0.3, 0.48);
            break;
          }

          case 'eye_sclera': {
            const cy = mesh.pivot.y;
            const cx = mesh.pivot.x;
            const open = clamp(extra.open ?? 1.0, 0.02, 1.15);
            const midY = cy + 3.0;
            if (y < midY) {
              y = midY - (midY - y) * open;
            } else {
              y = midY + (y - midY) * (0.4 + 0.6 * open);
            }
            const eyeScaleX = 1.0 - ax * (extra.isL ? -0.045 : 0.045);
            x = cx + (x - cx) * eyeScaleX;
            [x, y] = this._applyHead25D(x, y, 0.36, 0.45);
            break;
          }

          case 'eye_iris': {
            const cx = mesh.pivot.x;
            const cy = mesh.pivot.y;
            const ex = this.params.ParamEyeBallX || 0;
            const ey = this.params.ParamEyeBallY || 0;
            const glitchShrink = 1.0 - (this.params.ParamGlitch || 0) * 0.1;
            const happyBoost = 1.0 + (this.params.ParamEyeStar || 0) * 0.025;
            const sc = glitchShrink * happyBoost;
            x = cx + (x - cx) * sc + ex * this.metrics.eyeTrackX + (extra.jiggleX || 0);
            y = cy + (y - cy) * sc + ey * this.metrics.eyeTrackY + (extra.jiggleY || 0);
            const eyeScaleX = 1.0 - ax * (extra.isL ? -0.045 : 0.045);
            x = cx + (x - cx) * eyeScaleX;
            [x, y] = this._applyHead25D(x, y, 0.37, 0.45);
            break;
          }

          case 'eye_lash': {
            const cx = mesh.pivot.x;
            const cy = mesh.pivot.y;
            const open = clamp(extra.open ?? 1.0, 0.0, 1.15);
            const mode = extra.lashMode || 'open';
            if (mode === 'open') {
              const midY = cy + 3.0;
              const lidScale = 0.24 + 0.76 * open;
              y = midY + (y - midY) * lidScale;
            } else if (mode === 'closed') {
              y += (1.0 - open) * 1.5;
            } else if (mode === 'smile') {
              y -= 1.0;
            }
            const eyeScaleX = 1.0 - ax * (extra.isL ? -0.045 : 0.045);
            x = cx + (x - cx) * eyeScaleX;
            [x, y] = this._applyHead25D(x, y, 0.39, 0.45);
            break;
          }

          case 'mouth': {
            const cx = mesh.pivot.x;
            const cy = mesh.pivot.y;
            const openY = clamp(extra.openY ?? 0.0, 0, 1.1);
            const form = clamp(this.params.ParamMouthForm || 0, -1, 1);
            const sx = extra.scaleX ?? (1.0 + form * 0.08);
            const sy = extra.scaleY ?? 1.0;
            x = cx + (x - cx) * sx;
            y = cy + (y - cy) * sy + openY * 1.2;
            [x, y] = this._applyHead25D(x, y, 0.40, 0.48);
            break;
          }

          case 'hair_side_L':
          case 'hair_side_R': {
            const chain = role === 'hair_side_L' ? ph.hair_side_L : ph.hair_side_R;
            const py = mesh.pivot.y;
            const hang = clamp((y - py) / 230, 0, 1);
            const swayX = chain.pos * 1.05 * Math.pow(hang, 1.55) + chain.tipPos * 0.7 * Math.pow(hang, 2.4);
            const [hx, hy] = this._applyHead25D(x, y, 0.34 * (1 - hang * 0.3), 0.38);
            x = hx + swayX;
            y = hy - Math.abs(swayX) * 0.06 * hang;
            break;
          }

          case 'hair_bangs': {
            const py = mesh.pivot.y;
            const hang = clamp((y - py) / 130, 0, 1);
            const swayX = ph.hair_bangs.pos * 0.65 * Math.pow(hang, 1.65) + ph.hair_bangs.tipPos * 0.35 * Math.pow(hang, 2.3);
            [x, y] = this._applyHead25D(x + swayX, y, 0.48, 0.42);
            break;
          }

          case 'brow_L':
          case 'brow_R': {
            const isL = role === 'brow_L';
            const by = isL ? (this.params.ParamBrowLY || 0) : (this.params.ParamBrowRY || 0);
            const bang = isL ? (this.params.ParamBrowLAngle || 0) : (this.params.ParamBrowRAngle || 0);
            const cx = mesh.pivot.x;
            const cy = mesh.pivot.y;
            const rad = (isL ? -1 : 1) * bang * 0.22;
            [x, y] = rotateAround(x, y, cx, cy, rad);
            y -= by * 5.0;
            [x, y] = this._applyHead25D(x, y, 0.49, 0.44);
            break;
          }

          case 'star_hairpin': {
            const px = mesh.pivot.x;
            const py = mesh.pivot.y;
            [x, y] = rotateAround(x, y, px, py, ph.hair_side_R.pos * 0.005);
            [x, y] = this._applyHead25D(x, y, 0.54, 0.35);
            break;
          }

          case 'ahoge': {
            const px = mesh.pivot.x;
            const py = mesh.pivot.y;
            const up = clamp((py - y) / 56, 0, 1);
            const rad = ph.ahoge.pos * 0.014 * (0.3 + 0.7 * Math.pow(up, 1.4));
            [x, y] = rotateAround(x, y, px, py, rad);
            x += ph.ahoge.tipPos * 0.3 * Math.pow(up, 2.0);
            [x, y] = this._applyHead25D(x, y, 0.22, 0.16);
            break;
          }

          case 'fx_star': {
            const st = extra.star;
            const cx = st.baseX + Math.sin(t * st.speed * 0.8 + st.phase) * st.ampX + ax * 18 * st.depth;
            const cy = st.baseY + Math.sin(t * st.speed + st.phase) * st.ampY - ay * 12 * st.depth;
            const pulse = 1.0 + 0.14 * Math.sin(t * 2.6 + st.phase) + (this.params.ParamStarGlow || 0) * 0.18;
            const spin = Math.sin(t * 1.1 + st.phase) * 0.16 + (this.activeExpression === 'thinking' ? t * 0.65 : 0);
            const lx = (u - 0.5) * st.size * pulse;
            const ly = (v - 0.5) * st.size * pulse;
            const cs = Math.cos(spin), sn = Math.sin(spin);
            x = cx + lx * cs - ly * sn;
            y = cy + lx * sn + ly * cs;
            break;
          }
        }

        out[vi * 2] = x;
        out[vi * 2 + 1] = y;
        vi++;
      }
    }

    mesh.uploadPositions();
  }

  _drawMesh(mesh, alpha = 1.0, shimmer = 0.0, glitch = 0.0, isStencil = false) {
    if (!mesh || !mesh.visible || alpha <= 0.004) return;
    const gl = this.gl;

    gl.useProgram(this.program);
    gl.uniform2f(this.loc.canvasSize, this.manifest.canvas.width, this.manifest.canvas.height);
    gl.uniform2f(this.loc.viewport, this.canvas.width, this.canvas.height);
    gl.uniform2f(this.loc.camOffset, this.camera.offsetX, this.camera.offsetY);
    gl.uniform1f(this.loc.camZoom, this.camera.zoom);
    gl.uniform1f(this.loc.alpha, alpha);
    gl.uniform1f(this.loc.shimmer, shimmer);
    gl.uniform1f(this.loc.glitch, glitch);
    gl.uniform1f(this.loc.time, this.time);
    gl.uniform1f(this.loc.isStencil, isStencil ? 1.0 : 0.0);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, mesh.texture);
    gl.uniform1i(this.loc.tex, 0);

    gl.bindVertexArray(mesh.vao);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.triBuf);
    gl.drawElements(gl.TRIANGLES, mesh.triIndices.length, gl.UNSIGNED_SHORT, 0);

    if (this.showWireframe && !isStencil) {
      this._wireQueue.push(mesh);
    }
  }

  _drawWireframes() {
    const gl = this.gl;
    gl.useProgram(this.wireProgram);
    gl.uniform2f(this.wireLoc.canvasSize, this.manifest.canvas.width, this.manifest.canvas.height);
    gl.uniform2f(this.wireLoc.viewport, this.canvas.width, this.canvas.height);
    gl.uniform2f(this.wireLoc.camOffset, this.camera.offsetX, this.camera.offsetY);
    gl.uniform1f(this.wireLoc.camZoom, this.camera.zoom);
    gl.uniform4f(this.wireLoc.color, 0.35, 0.88, 1.0, 0.42);

    for (const mesh of this._wireQueue) {
      gl.bindVertexArray(mesh.vao);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.wireBuf);
      gl.drawElements(gl.LINES, mesh.wireIndices.length, gl.UNSIGNED_SHORT, 0);
    }
    gl.bindVertexArray(null);
  }

  _renderEye(side, glitch) {
    const isL = side === 'L';
    const gl = this.gl;
    const baseOpen = isL ? this.params.ParamEyeLOpen : this.params.ParamEyeROpen;
    const smile = isL ? this.params.ParamEyeLSmile : this.params.ParamEyeRSmile;
    const manualEye = (isL ? 'ParamEyeLOpen' : 'ParamEyeROpen') in this.manualOverrides;
    const effectiveOpen = manualEye ? baseOpen : baseOpen * this.blink.value;

    const sclera = this.meshes[`eye_${side}_sclera`];
    const iris = this.meshes[`eye_${side}_iris`];
    const hl = this.meshes[`eye_${side}_highlight`];
    const star = this.meshes[`eye_${side}_star`];
    const lashOpen = this.meshes[`eye_${side}_lash_open`];
    const lashClosed = this.meshes[`eye_${side}_lash_closed`];
    const lashSmile = this.meshes[`eye_${side}_lash_smile`];

    const ph = this.physics.state;

    if (effectiveOpen > 0.08) {
      // 1. Stencil-write pass: render sclera & stamp stencil = 1
      gl.enable(gl.STENCIL_TEST);
      gl.clearStencil(0);
      gl.clear(gl.STENCIL_BUFFER_BIT);
      gl.stencilFunc(gl.ALWAYS, 1, 0xff);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);

      this._deformMesh(sclera, 'eye_sclera', { open: effectiveOpen, isL });
      this._drawMesh(sclera, 1.0, 0.0, glitch, true);

      // 2. Stencil-masked iris + catchlights + Gemini star glint
      gl.stencilFunc(gl.EQUAL, 1, 0xff);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);

      this._deformMesh(iris, 'eye_iris', { isL });
      this._drawMesh(iris, 1.0, 0.0, glitch, false);

      this._deformMesh(hl, 'eye_iris', { isL, jiggleX: ph.eye_hl_x.pos * 0.45, jiggleY: ph.eye_hl_y.pos * 0.45 });
      this._drawMesh(hl, 1.0, 0.0, glitch, false);

      const starAlpha = clamp(this.params.ParamEyeStar || 0, 0, 1);
      if (starAlpha > 0.02) {
        const pulse = 0.85 + 0.15 * Math.sin(this.time * 7.5 + (isL ? 0 : 1.1));
        this._deformMesh(star, 'eye_iris', { isL, jiggleX: ph.eye_hl_x.pos * 0.35, jiggleY: ph.eye_hl_y.pos * 0.35 });
        this._drawMesh(star, starAlpha * pulse, 0.9, glitch, false);
      }

      gl.disable(gl.STENCIL_TEST);

      // 3. Upper & lower eyelashes smoothly morphing as eye opens/closes
      const closedMix = clamp((0.26 - effectiveOpen) / 0.18, 0, 1);
      if (closedMix < 0.98) {
        this._deformMesh(lashOpen, 'eye_lash', { open: effectiveOpen, isL, lashMode: 'open' });
        this._drawMesh(lashOpen, 1.0 - closedMix, 0.0, glitch, false);
      }
      if (closedMix > 0.02) {
        const closedTarget = smile > 0.45 ? lashSmile : lashClosed;
        this._deformMesh(closedTarget, 'eye_lash', { open: effectiveOpen, isL, lashMode: smile > 0.45 ? 'smile' : 'closed' });
        this._drawMesh(closedTarget, closedMix, 0.0, glitch, false);
      }
    } else {
      // Fully closed eye -> crisp sleeping lash OR adorable happy ^ ^ smile lash!
      const useSmile = smile > 0.45;
      const target = useSmile ? lashSmile : lashClosed;
      this._deformMesh(target, 'eye_lash', { open: 0, isL, lashMode: useSmile ? 'smile' : 'closed' });
      this._drawMesh(target, 1.0, 0.0, glitch, false);
    }
  }

  _renderMouth(glitch) {
    const openY = clamp(this.params.ParamMouthOpenY || 0, 0, 1);
    const mode = Math.round(this.params.ParamMouthMode || 0);
    const form = clamp(this.params.ParamMouthForm || 0, -1, 1);

    // If real-time lip-sync or ParamMouthOpenY is actively open:
    if (mode === 2 && openY > 0.15) {
      // Hissing 哈气 double-fang cat mouth!
      const m = this.meshes.mouth_hiss;
      this._deformMesh(m, 'mouth', { openY, scaleX: 0.96 + openY * 0.12, scaleY: 0.55 + openY * 0.55 });
      this._drawMesh(m, 1.0, 0.0, glitch);
      return;
    }
    if (mode === 3 && openY > 0.15) {
      // Surprised 'o' mouth!
      const m = this.meshes.mouth_surprised;
      this._deformMesh(m, 'mouth', { openY, scaleX: 0.85 + openY * 0.25, scaleY: 0.5 + openY * 0.6 });
      this._drawMesh(m, 1.0, 0.0, glitch);
      return;
    }
    if (mode === 4 && openY < 0.14) {
      // Shy wavy mouth
      const m = this.meshes.mouth_shy;
      this._deformMesh(m, 'mouth', { openY: 0, scaleX: 1.0, scaleY: 1.0 });
      this._drawMesh(m, 1.0, 0.0, glitch);
      return;
    }

    // Smooth continuous blend between closed ":3" cat smile and open talking/smiling mouth!
    const openMix = clamp((openY - 0.06) / 0.16, 0, 1);
    if (openMix < 0.99) {
      const mCat = this.meshes.mouth_cat;
      this._deformMesh(mCat, 'mouth', { openY: 0, scaleX: 1.0 + form * 0.12, scaleY: 1.0 - openMix * 0.25 });
      this._drawMesh(mCat, 1.0 - openMix, 0.0, glitch);
    }
    if (openMix > 0.01) {
      const mOpen = this.meshes.mouth_open;
      const sx = 0.86 + form * 0.16 + (1.0 - openY) * 0.12;
      const sy = 0.28 + openY * 0.86;
      this._deformMesh(mOpen, 'mouth', { openY, scaleX: sx, scaleY: sy });
      this._drawMesh(mOpen, openMix, 0.0, glitch);
    }
  }

  render() {
    if (!this.manifest) return;
    const gl = this.gl;

    // Responsive high-DPI backing buffer resize
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const displayW = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const displayH = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== displayW || this.canvas.height !== displayH) {
      this.canvas.width = displayW;
      this.canvas.height = displayH;
    }

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    this._wireQueue = [];
    const glitch = clamp(this.params.ParamGlitch || 0, 0, 1);
    const starGlow = clamp(this.params.ParamStarGlow || 0.35, 0, 1);

    // 1. Background floating Gemini stars (subtle depth behind hair)
    if (this.enableFloatingStars && this.meshes.fx_gemini_star) {
      for (const st of this.floatingStars.slice(2)) {
        this._deformMesh(this.meshes.fx_gemini_star, 'fx_star', { star: st });
        this._drawMesh(this.meshes.fx_gemini_star, 0.65 + starGlow * 0.3, 1.0, glitch);
      }
    }

    // 2. Back hair, cat tail, coattail ribbons, body torso, detached flared sleeves
    const backAndBody = [
      ['hair_back', 'hair_back', 1.0, 0.0],
      ['tail', 'tail', 1.0, 0.0],
      ['ribbon_L', 'ribbon_L', 1.0, 0.15 * starGlow],
      ['ribbon_R', 'ribbon_R', 1.0, 0.15 * starGlow],
      ['body_torso', 'body', 1.0, 0.12 * starGlow],
      ['arm_L', 'arm_L', 1.0, 0.0],
      ['arm_R', 'arm_R', 1.0, 0.0],
      ['bun_L', 'bun_L', 1.0, 0.0],
      ['bun_R', 'bun_R', 1.0, 0.0],
      ['ear_L', 'ear_L', 1.0, 0.0],
      ['ear_R', 'ear_R', 1.0, 0.0],
      ['head_face', 'head_face', 1.0, 0.0],
    ];
    for (const [id, role, alpha, shim] of backAndBody) {
      const mesh = this.meshes[id];
      if (!mesh) continue;
      this._deformMesh(mesh, role);
      this._drawMesh(mesh, alpha, shim, glitch);
    }

    // 3. Rosy anime cheek blush
    const cheekA = clamp(this.params.ParamCheek || 0, 0, 1);
    if (cheekA > 0.01 && this.meshes.cheek_blush) {
      this._deformMesh(this.meshes.cheek_blush, 'blush');
      this._drawMesh(this.meshes.cheek_blush, cheekA * 0.88, 0.0, glitch);
    }

    // 4. Stencil-masked heterochromia eyes (Left = ruby magenta, Right = warm amber gold)
    this._renderEye('L', glitch);
    this._renderEye('R', glitch);

    // 5. Dynamic multi-form mouth
    this._renderMouth(glitch);

    // 6. Face-framing side hair locks & forehead bangs
    const frontHair = [
      ['hair_side_L', 'hair_side_L', 1.0, 0.0],
      ['hair_side_R', 'hair_side_R', 1.0, 0.0],
      ['hair_bangs', 'hair_bangs', 1.0, 0.0],
    ];
    for (const [id, role, alpha, shim] of frontHair) {
      const mesh = this.meshes[id];
      if (!mesh) continue;
      this._deformMesh(mesh, role);
      this._drawMesh(mesh, alpha, shim, glitch);
    }

    // 7. Anime eyebrows rendered cleanly above bangs with delicate 86% alpha translucency
    for (const side of ['L', 'R']) {
      const b = this.meshes[`brow_${side}`];
      if (b) {
        this._deformMesh(b, `brow_${side}`);
        this._drawMesh(b, 0.88, 0.0, glitch);
      }
    }

    // 8. Iconic Gemini 4-point star hairpin (delicate natural luster, not garish!) & bouncy ahoge
    if (this.meshes.star_hairpin) {
      this._deformMesh(this.meshes.star_hairpin, 'star_hairpin');
      this._drawMesh(this.meshes.star_hairpin, 1.0, 0.14 + starGlow * 0.24, glitch);
    }
    if (this.meshes.ahoge) {
      this._deformMesh(this.meshes.ahoge, 'ahoge');
      this._drawMesh(this.meshes.ahoge, 1.0, 0.0, glitch);
    }

    // 9. Foreground large floating Gemini 4-point stars
    if (this.enableFloatingStars && this.meshes.fx_gemini_star) {
      for (const st of this.floatingStars.slice(0, 2)) {
        this._deformMesh(this.meshes.fx_gemini_star, 'fx_star', { star: st });
        this._drawMesh(this.meshes.fx_gemini_star, 0.88, 1.0, glitch);
      }
    }

    // 10. Optional GPU ArtMesh wireframe debug pass!
    if (this.showWireframe && this._wireQueue.length > 0) {
      this._drawWireframes();
    }
  }

  getPartList() {
    if (!this.manifest) return [];
    const uniqueVisible = [
      ['hair_back', '后发（长卷发）'],
      ['tail', '渐层猫尾'],
      ['ribbon_L', '左星芒飘带'],
      ['ribbon_R', '右星芒飘带'],
      ['body_torso', '躯干与星纹短裙'],
      ['arm_L', '左宽袖手臂'],
      ['arm_R', '右宽袖手臂'],
      ['bun_L', '左丸子发髻'],
      ['bun_R', '右丸子发髻'],
      ['ear_L', '左猫耳'],
      ['ear_R', '右猫耳'],
      ['head_face', '面部底层'],
      ['cheek_blush', '脸颊红晕'],
      ['eye_L_iris', '左眼虹膜（玫红）'],
      ['eye_R_iris', '右眼虹膜（金珀）'],
      ['hair_side_L', '左侧鬓发'],
      ['hair_side_R', '右侧鬓发'],
      ['hair_bangs', '前额刘海'],
      ['brow_L', '左眉'],
      ['brow_R', '右眉'],
      ['star_hairpin', '四角星发卡'],
      ['ahoge', '呆毛'],
    ];
    return uniqueVisible.map(([id, label]) => ({
      id,
      label,
      visible: this.meshes[id]?.visible ?? true,
    }));
  }
}
