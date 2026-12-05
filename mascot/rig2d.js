/* LM-Runner Rig2D — Real-time interactive PIXI.js Live2D-style rig player for See-through auto-rigged characters.
 * Exposes a Cubism4-compatible facade (internalModel.coreModel, focusController, motionManager, update, motion, expression)
 * so every auto-rigged character works seamlessly inside LM Chat's #mascot canvas AND the interactive Review Studio.
 */
(function (global) {
  'use strict';

  const DEFAULT_PARAMS = {
    ParamAngleX: 0, ParamAngleY: 0, ParamAngleZ: 0,
    ParamBodyAngleX: 0, ParamBodyAngleY: 0, ParamBodyAngleZ: 0,
    ParamEyeBallX: 0, ParamEyeBallY: 0,
    ParamEyeLOpen: 1, ParamEyeROpen: 1,
    ParamEyeLSmile: 0, ParamEyeRSmile: 0,
    ParamBrowLY: 0, ParamBrowRY: 0,
    ParamBrowLAngle: 0, ParamBrowRAngle: 0,
    ParamBrowLForm: 0, ParamBrowRForm: 0,
    ParamMouthOpenY: 0, ParamMouthForm: 0,
    ParamBreath: 0, ParamCheek: 0, ParamTere: 0,
    ParamArmL: 0, ParamArmR: 0,
    ParamElbowL: 0, ParamElbowR: 0,
    ParamWristL: 0, ParamWristR: 0,
  };

  function smoothstep(u) {
    const c = Math.max(0, Math.min(1, u));
    return c * c * (3 - 2 * c);
  }

  // Build a 6x18 subdivided PIXI.SimpleMesh with precomputed spine projections for pinch-free 3-bone arm bending
  function buildArmMesh(tex, p, chain) {
    const COLS = 6, ROWS = 18;
    const verts = new Float32Array((COLS + 1) * (ROWS + 1) * 2);
    const uvs = new Float32Array((COLS + 1) * (ROWS + 1) * 2);
    const indices = new Uint16Array(COLS * ROWS * 6);

    const S = chain.shoulder, E = chain.elbow, W = chain.wrist, H = chain.hand;
    const dSE = Math.hypot(E.x - S.x, E.y - S.y) || 1;
    const dEW = Math.hypot(W.x - E.x, W.y - E.y) || 1;
    const dWH = Math.hypot(H.x - W.x, H.y - W.y) || 1;
    const totalL = dSE + dEW + dWH;
    const sE = dSE / totalL;
    const sW = (dSE + dEW) / totalL;

    const uSE = { x: (E.x - S.x) / dSE, y: (E.y - S.y) / dSE };
    const uEW = { x: (W.x - E.x) / dEW, y: (W.y - E.y) / dEW };
    const uWH = { x: (H.x - W.x) / dWH, y: (H.y - W.y) / dWH };
    const nSE = { x: -uSE.y, y: uSE.x };
    const nEW = { x: -uEW.y, y: uEW.x };
    const nWH = { x: -uWH.y, y: uWH.x };

    const metaVerts = [];
    let vi = 0;
    for (let r = 0; r <= ROWS; r++) {
      const v = r / ROWS;
      const py = p.y + v * p.h;
      for (let c = 0; c <= COLS; c++) {
        const u = c / COLS;
        const px = p.x + u * p.w;
        verts[vi * 2] = px;
        verts[vi * 2 + 1] = py;
        uvs[vi * 2] = u;
        uvs[vi * 2 + 1] = v;

        // Project rest vertex onto the 3-segment arm spine (shoulder->elbow->wrist->hand)
        const t0 = (px - S.x) * uSE.x + (py - S.y) * uSE.y;
        const t1 = (px - E.x) * uEW.x + (py - E.y) * uEW.y;
        const t2 = (px - W.x) * uWH.x + (py - W.y) * uWH.y;
        let s, perp;
        if (t0 <= dSE) {
          s = t0 / totalL;
          perp = (px - S.x) * nSE.x + (py - S.y) * nSE.y;
        } else if (t1 <= dEW) {
          s = (dSE + t1) / totalL;
          perp = (px - E.x) * nEW.x + (py - E.y) * nEW.y;
        } else {
          s = (dSE + dEW + t2) / totalL;
          perp = (px - W.x) * nWH.x + (py - W.y) * nWH.y;
        }
        // Smooth transition weights for elbow & wrist bending (wide enough for smooth curved anime sleeves!)
        const wEl = smoothstep((s - (sE - 0.13)) / 0.26);
        const wWr = smoothstep((s - (sW - 0.08)) / 0.16);
        metaVerts.push({ s, perp, wEl, wWr });
        vi++;
      }
    }

    let ii = 0;
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const a = r * (COLS + 1) + c;
        const b = a + 1;
        const d = a + (COLS + 1);
        const e = d + 1;
        indices[ii++] = a; indices[ii++] = b; indices[ii++] = d;
        indices[ii++] = b; indices[ii++] = e; indices[ii++] = d;
      }
    }

    const mesh = new PIXI.SimpleMesh(tex, verts, uvs, indices);
    return {
      mesh,
      metaVerts,
      chain: { S, E, W, H, dSE, dEW, dWH, totalL, sE, sW, uSE, uEW, uWH, side: chain.side },
    };
  }

  class Spring1D {
    constructor(stiffness = 100, damping = 9) {
      this.k = stiffness;
      this.d = damping;
      this.x = 0;
      this.v = 0;
    }
    step(target, dt) {
      const h = Math.min(0.05, Math.max(0.001, dt));
      const a = (target - this.x) * this.k - this.v * this.d;
      this.v += a * h;
      this.x += this.v * h;
      return this.x;
    }
  }

  class Rig2DModel extends PIXI.Container {
    constructor(rig, baseUrl, textures) {
      super();
      this.rig = rig;
      this.baseUrl = baseUrl;
      this._isRig2D = true;
      this._time = 0;
      this._blinkTimer = 1.6 + Math.random() * 2.8;
      this._blinkPhase = 0; // 0 = open, >0 closing/opening
      this._motionTimer = 0;
      this._motionKind = null;
      this._expName = null;
      this._showSkeleton = false;

      // Cubism-compatible parameter store
      const paramIds = Object.keys(DEFAULT_PARAMS);
      this._params = Object.assign({}, DEFAULT_PARAMS);
      this._defaults = Object.assign({}, DEFAULT_PARAMS);
      const paramValues = paramIds.map(k => this._params[k]);
      const paramDefaults = paramIds.map(k => this._defaults[k]);

      // Simple event emitter for beforeModelUpdate / afterMotionUpdate
      const listeners = {};
      const emit = (ev, arg) => { (listeners[ev] || []).forEach(fn => { try { fn(arg); } catch { } }); };
      const on = (ev, fn) => { (listeners[ev] = listeners[ev] || []).push(fn); };

      const focusController = {
        x: 0, y: 0, _tx: 0, _ty: 0,
        get targetX() { return this._tx; },
        get targetY() { return this._ty; },
        focus(nx, ny) { this._tx = Math.max(-1, Math.min(1, nx || 0)); this._ty = Math.max(-1, Math.min(1, ny || 0)); },
        update(dt) {
          const k = Math.min(1, dt * 8.5);
          this.x += (this._tx - this.x) * k;
          this.y += (this._ty - this.y) * k;
        },
      };

      const self = this;
      const coreModel = {
        getModel() {
          return {
            canvasinfo: { CanvasOriginX: 0, CanvasOriginY: 0, PixelsPerUnit: 1 },
            drawables: { count: 0, ids: [], parentPartIndices: [], opacities: [], vertexPositions: [] },
            parts: { ids: [] },
            parameters: { ids: paramIds, values: paramValues, defaultValues: paramDefaults },
          };
        },
        update() {},
        setParameterValueById(id, v) { if (id in self._params) self._params[id] = Number(v) || 0; },
        getParameterValueById(id) { return (id in self._params) ? self._params[id] : 0; },
        addParameterValueById(id, v) { if (id in self._params) self._params[id] += (Number(v) || 0); },
      };

      this.internalModel = {
        coreModel,
        focusController,
        settings: { json: { Groups: [{ Name: 'LipSync', Ids: ['ParamMouthOpenY'] }] } },
        motionManager: {
          definitions: { Idle: [{}], TapBody: [{}], Nod: [{}], Happy: [{}], Surprised: [{}], Shake: [{}] },
          isFinished: () => this._motionTimer <= 0,
          stopAllMotions: () => { this._motionTimer = 0; this._motionKind = null; },
        },
        on,
        emit,
        draw: () => {},
      };

      // Physics springs per group
      this._springs = {};
      const phys = rig.physics || {};
      for (const [k, cfg] of Object.entries(phys)) {
        this._springs[k] = new Spring1D(cfg.stiffness || 100, cfg.damping || 9);
      }

      // Build PIXI sprite layers in back-to-front draw order
      this._layerContainer = new PIXI.Container();
      this.addChild(this._layerContainer);

      this._pieces = [];
      this._armMeshes = [];
      for (const p of (rig.pieces || [])) {
        const tex = textures[p.file];
        if (!tex) continue;
        if (p.arm_chain && PIXI.SimpleMesh) {
          const am = buildArmMesh(tex, p, p.arm_chain);
          this._layerContainer.addChild(am.mesh);
          this._armMeshes.push({ meta: p, arm: am });
          continue;
        }
        const sp = new PIXI.Sprite(tex);
        // Set sprite pivot at its own local center for crisp rotation/scale without clipping
        sp.anchor.set(0.5, 0.5);
        const baseX = p.x + p.w * 0.5;
        const baseY = p.y + p.h * 0.5;
        sp.x = baseX;
        sp.y = baseY;
        this._layerContainer.addChild(sp);
        this._pieces.push({ meta: p, sprite: sp, baseX, baseY });
      }
      this._armJointsWorld = {};

      // Soft procedural blush overlay positioned under the detected eyes
      this._blushG = new PIXI.Graphics();
      this._blushG.alpha = 0;
      const eyeL = rig.anchors.eye_l, eyeR = rig.anchors.eye_r, head = rig.anchors.head;
      const bw = Math.max(18, (head.w || 180) * 0.14);
      const bh = bw * 0.55;
      this._blushG.beginFill(0xff6b8b, 0.45);
      this._blushG.drawEllipse(eyeL.x, eyeL.y + (eyeL.h || 24) * 0.95, bw, bh);
      this._blushG.drawEllipse(eyeR.x, eyeR.y + (eyeR.h || 24) * 0.95, bw, bh);
      this._blushG.endFill();
      // Insert blush right after Face_Skin if present
      const faceSprite = this._pieces.find(x => x.meta.role === 'face');
      const faceChildIdx = faceSprite ? this._layerContainer.getChildIndex(faceSprite.sprite) : -1;
      this._layerContainer.addChildAt(this._blushG, faceChildIdx >= 0 ? faceChildIdx + 1 : this._layerContainer.children.length);

      // Optional live animated skeleton overlay for inspection
      this._skelG = new PIXI.Graphics();
      this._skelG.visible = false;
      this.addChild(this._skelG);

      // Active hero pose / custom keyframe animation state + PIXI FX layer
      this._anim = null;
      this._animT = 0;
      this._fxLayer = (global.HeroPoses && global.HeroPoses.HeroFXLayer)
        ? new global.HeroPoses.HeroFXLayer(rig.canvas.width || 896, rig.canvas.height || 896)
        : null;
      if (this._fxLayer) this.addChild(this._fxLayer);

      // Anchor property shim for framing compatibility
      this.anchor = { set() {} };
      this._prevHeadX = 0;
      this._prevHeadY = 0;
      this._baseScale = 1;
      this._baseX = 0;
      this._baseY = 0;
      this.update(16);
    }

    static async from(rigUrl) {
      const r = await fetch(rigUrl);
      if (!r.ok) throw new Error('Failed to load rig.json: HTTP ' + r.status);
      const rig = await r.json();
      const baseUrl = rigUrl.slice(0, rigUrl.lastIndexOf('/') + 1);
      const textures = {};
      await Promise.all((rig.pieces || []).map(p => new Promise((resolve) => {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => { textures[p.file] = PIXI.Texture.from(img); resolve(); };
        img.onerror = () => resolve();
        img.src = baseUrl + p.file + '?v=' + (rig.created || Date.now());
      })));
      return new Rig2DModel(rig, baseUrl, textures);
    }

    setSkeletonVisible(on) {
      this._showSkeleton = !!on;
      this._skelG.visible = this._showSkeleton;
    }

    triggerBlink() {
      this._blinkPhase = 0.001;
    }

    motion(group) {
      this._motionKind = group || 'TapBody';
      this._motionDur = (group === 'Wave' || group === 'Happy' || group === 'Excited') ? 1.55 : 1.05;
      this._motionTimer = this._motionDur;
    }

    playPose(poseOrSpec) {
      if (!global.HeroPoses) return null;
      const anim = global.HeroPoses.normalizeAnim(poseOrSpec);
      if (!anim) return null;
      this._anim = anim;
      this._animT = 0;
      if (this._fxLayer) this._fxLayer.trigger(anim.fx, anim.fxColor || this.rig.accent || '#19e6ff', anim.duration);
      return anim;
    }

    expression(name) {
      this._expName = name || null;
    }

    frameToCanvas(canvasW = 220, canvasH = 300) {
      const b = this.rig.bounds || { x0: 0, y0: 0, x1: 1024, y1: 1024 };
      const A = this.rig.anchors || {};
      // Center horizontally on true anatomical spine (head/body) and fit symmetrically with clean side & top margins
      const spineX = (A.head && A.head.x) || (A.body && A.body.x) || ((b.x0 + b.x1) * 0.5);
      const halfW = Math.max(60, spineX - b.x0, b.x1 - spineX);
      const fw = halfW * 2;
      const fh = Math.max(100, b.y1 - b.y0);
      const topPad = Math.round(canvasH * 0.08);
      const availH = canvasH - topPad;
      const s = Math.min((canvasW * 0.90) / fw, (availH * 0.97) / fh);
      this._baseScale = s;
      this.scale.set(s);
      this._baseX = canvasW * 0.5 - spineX * s;
      const bottomAlignedY = canvasH - b.y1 * s;
      const minTopY = topPad - b.y0 * s;
      this._baseY = Math.max(minTopY, bottomAlignedY);
      this.x = this._baseX;
      this.y = this._baseY;
    }

    update(dtMs) {
      const dt = Math.min(0.06, Math.max(0.001, (dtMs || 16) / 1000));
      this._time += dt;

      // Reset parameters to resting defaults before applying idle + external controllers
      for (const k in this._params) this._params[k] = this._defaults[k];

      const fc = this.internalModel.focusController;
      fc.update(dt);

      // Natural organic idle sway, breathing, and living articulated arm idle poise
      const t = this._time;
      const breath = 0.5 + 0.5 * Math.sin(t * 1.85);
      this._params.ParamBreath = breath;
      this._params.ParamBodyAngleX = Math.sin(t * 0.72) * 3.2 + fc.x * 8.5;
      this._params.ParamBodyAngleZ = Math.sin(t * 0.55) * 1.6;
      this._params.ParamAngleX = Math.sin(t * 0.63 + 0.8) * 5.0 + fc.x * 26.0;
      this._params.ParamAngleY = Math.sin(t * 0.91 + 0.3) * 3.5 + fc.y * 22.0;
      this._params.ParamAngleZ = Math.sin(t * 0.52) * 3.0 + fc.x * fc.y * -14.0;
      this._params.ParamEyeBallX = fc.x * 0.95 + Math.sin(t * 0.41) * 0.12;
      this._params.ParamEyeBallY = fc.y * 0.85 + Math.cos(t * 0.37) * 0.08;
      // Subtle living articulated arm idle breathing (4-7 deg shoulder + 8-14 deg soft elbow bend)
      this._params.ParamArmL = 0.06 + Math.sin(t * 1.15) * 0.05 + breath * 0.04;
      this._params.ParamArmR = 0.06 + Math.sin(t * 1.15 + 0.7) * 0.05 + breath * 0.04;
      this._params.ParamElbowL = 0.16 + Math.sin(t * 1.15 - 0.5) * 0.09 + breath * 0.06;
      this._params.ParamElbowR = 0.16 + Math.sin(t * 1.15 + 0.2) * 0.09 + breath * 0.06;
      this._params.ParamWristL = Math.sin(t * 1.35) * 0.08;
      this._params.ParamWristR = Math.cos(t * 1.35) * 0.08;

      // Automatic natural blink cycle (occasional double blink!)
      if (this._blinkPhase > 0) {
        this._blinkPhase += dt * 7.2;
        if (this._blinkPhase >= Math.PI) {
          this._blinkPhase = 0;
          this._blinkTimer = (Math.random() < 0.18) ? 0.22 : (2.2 + Math.random() * 3.4);
        }
      } else {
        this._blinkTimer -= dt;
        if (this._blinkTimer <= 0) this._blinkPhase = 0.001;
      }
      const blinkOpen = this._blinkPhase > 0 ? Math.max(0.04, 1.0 - Math.sin(this._blinkPhase) * 0.96) : 1.0;
      this._params.ParamEyeLOpen = blinkOpen;
      this._params.ParamEyeROpen = blinkOpen;

      // Tap / wave / mood bounce motion impulse with articulated arms!
      let bounceY = 0;
      if (this._motionTimer > 0) {
        this._motionTimer = Math.max(0, this._motionTimer - dt);
        const dur = this._motionDur || 1.25;
        const p = 1 - this._motionTimer / dur;
        const env = Math.sin(p * Math.PI);
        if (this._motionKind === 'Shake' || this._motionKind === 'No') {
          this._params.ParamAngleX += Math.sin(p * Math.PI * 4) * 18 * (1 - p);
          this._params.ParamElbowL += 0.55 * env;
          this._params.ParamElbowR += 0.55 * env;
        } else if (this._motionKind === 'Nod') {
          this._params.ParamAngleY -= Math.sin(p * Math.PI * 2) * 16 * (1 - p);
          this._params.ParamElbowR += 0.45 * env;
        } else if (this._motionKind === 'Wave' || this._motionKind === 'Happy' || this._motionKind === 'Excited') {
          // Cheerful articulated hand wave!
          this._params.ParamArmR += 0.72 * env;
          this._params.ParamElbowR += (1.18 + Math.sin(p * Math.PI * 6) * 0.22) * env;
          this._params.ParamWristR += Math.sin(p * Math.PI * 6) * 0.48 * env;
          this._params.ParamArmL += 0.18 * env;
          this._params.ParamElbowL += 0.45 * env;
          this._params.ParamAngleZ += Math.sin(p * Math.PI * 2) * 6 * env;
        } else if (this._motionKind === 'Surprised') {
          this._params.ParamArmL += 0.48 * env;
          this._params.ParamArmR += 0.48 * env;
          this._params.ParamElbowL += 1.22 * env;
          this._params.ParamElbowR += 1.22 * env;
          bounceY = -Math.sin(p * Math.PI) * 16;
        } else {
          bounceY = -Math.abs(Math.sin(p * Math.PI * 2)) * 18 * (1 - p);
          this._params.ParamAngleZ += Math.sin(p * Math.PI * 2) * 8 * env;
          this._params.ParamArmR += 0.45 * env;
          this._params.ParamElbowR += (0.85 + Math.sin(p * Math.PI * 4) * 0.2) * env;
          this._params.ParamWristR += Math.sin(p * Math.PI * 4) * 0.35 * env;
        }
      }

      // Named expression presets (used by Review Studio and LM Chat moods — now with expressive articulated arm poses!)
      if (this._expName === 'happy') {
        this._params.ParamEyeLSmile = 0.85; this._params.ParamEyeRSmile = 0.85;
        this._params.ParamEyeLOpen *= 0.65; this._params.ParamEyeROpen *= 0.65;
        this._params.ParamMouthForm = 0.9; this._params.ParamMouthOpenY = Math.max(this._params.ParamMouthOpenY, 0.35);
        this._params.ParamBrowLY += 0.35; this._params.ParamBrowRY += 0.35;
        this._params.ParamCheek = 0.65;
        this._params.ParamArmR += 0.38; this._params.ParamElbowR += 0.82 + Math.sin(t * 4.5) * 0.14;
        this._params.ParamArmL += 0.22; this._params.ParamElbowL += 0.55;
      } else if (this._expName === 'surprised') {
        this._params.ParamEyeLOpen = 1.25; this._params.ParamEyeROpen = 1.25;
        this._params.ParamBrowLY += 0.9; this._params.ParamBrowRY += 0.9;
        this._params.ParamMouthOpenY = Math.max(this._params.ParamMouthOpenY, 0.72);
        this._params.ParamMouthForm = -0.5;
        this._params.ParamArmL += 0.42; this._params.ParamArmR += 0.42;
        this._params.ParamElbowL += 1.18; this._params.ParamElbowR += 1.18;
      } else if (this._expName === 'thinking') {
        this._params.ParamAngleZ += 9; this._params.ParamAngleX -= 8; this._params.ParamAngleY += 6;
        this._params.ParamEyeBallX = -0.6; this._params.ParamEyeBallY = 0.55;
        this._params.ParamBrowLY += 0.55; this._params.ParamBrowRY -= 0.3;
        // Classic anime hand-to-chin thinking bend!
        this._params.ParamArmR += 0.24; this._params.ParamElbowR += 1.48; this._params.ParamWristR -= 0.25;
        this._params.ParamElbowL += 0.45;
      } else if (this._expName === 'blushing') {
        this._params.ParamCheek = 1.0; this._params.ParamEyeLSmile = 0.55; this._params.ParamEyeRSmile = 0.55;
        this._params.ParamAngleZ -= 6;
        this._params.ParamElbowL += 0.95; this._params.ParamElbowR += 0.95;
      }

      // Evaluate active Hero Pose / Custom Keyframe Animation if playing
      let animF = null;
      if (this._anim && global.HeroPoses) {
        this._animT += dt;
        const p = this._animT / Math.max(0.2, this._anim.duration);
        if (p >= 1.0) {
          this._anim = null;
          this._animT = 0;
        } else {
          animF = global.HeroPoses.evalAnim(this._anim, p);
          this._params.ParamAngleX += animF.headX;
          this._params.ParamAngleY += animF.headY;
          this._params.ParamAngleZ += animF.headZ;
          this._params.ParamEyeLOpen = Math.min(1.3, this._params.ParamEyeLOpen * animF.eyeOpen * (1 - animF.wink * 0.92));
          this._params.ParamEyeROpen = Math.min(1.3, this._params.ParamEyeROpen * animF.eyeOpen);
          this._params.ParamEyeLSmile = Math.max(this._params.ParamEyeLSmile, animF.smile, animF.wink);
          this._params.ParamEyeRSmile = Math.max(this._params.ParamEyeRSmile, animF.smile);
          this._params.ParamBrowLY += animF.brow;
          this._params.ParamBrowRY += animF.brow;
          this._params.ParamMouthOpenY = Math.max(this._params.ParamMouthOpenY, animF.mouthOpen);
          if (Math.abs(animF.mouthForm) > 0.01) this._params.ParamMouthForm = animF.mouthForm;
          this._params.ParamCheek = Math.max(this._params.ParamCheek, animF.blush);
          this._params.ParamArmL = animF.armL;
          this._params.ParamArmR = animF.armR;
          this._params.ParamElbowL = animF.elbowL || 0;
          this._params.ParamElbowR = animF.elbowR || 0;
          this._params.ParamWristL = animF.wristL || 0;
          this._params.ParamWristR = animF.wristR || 0;
        }
      }
      if (this._fxLayer) this._fxLayer.update(dt);

      // Fire LM Chat's beforeModelUpdate hook (lip-sync, moods, cursor follow, blush, thinking!)
      this.internalModel.emit('beforeModelUpdate');

      // Expressive talking hand gestures automatically driven when mouth is speaking (if no hero pose active)
      if (!this._anim && this._params.ParamMouthOpenY > 0.12) {
        const talkW = Math.min(1, this._params.ParamMouthOpenY * 1.4);
        this._params.ParamArmL += (0.14 + 0.12 * Math.sin(t * 3.1)) * talkW;
        this._params.ParamArmR += (0.14 + 0.12 * Math.cos(t * 2.8)) * talkW;
        this._params.ParamElbowL += (0.48 + 0.24 * Math.sin(t * 3.6)) * talkW;
        this._params.ParamElbowR += (0.48 + 0.24 * Math.cos(t * 3.2)) * talkW;
        this._params.ParamWristL += 0.26 * Math.sin(t * 6.2) * talkW;
        this._params.ParamWristR += 0.26 * Math.cos(t * 5.8) * talkW;
      }

      // Apply computed parameters to the hierarchical piece rig + articulated arm meshes
      this._applyRig(dt, bounceY, animF);
    }

    _applyRig(dt, bounceY, animF) {
      const P = this._params;
      const A = this.rig.anchors;
      const bodyP = A.body;
      const neckP = A.neck;
      const headP = A.head;
      const crownP = A.crown;
      const eyeL = A.eye_l;
      const eyeR = A.eye_r;
      const mouthP = A.mouth;

      const af = animF || { x: 0, y: 0, rot: 0, scale: 1, scaleX: 1, scaleY: 1, armL: 0, armR: 0, wind: 0, shake: 0 };
      const shakeX = af.shake > 0 ? (Math.sin(this._time * 68) * af.shake * 2.2) : 0;
      const shakeY = af.shake > 0 ? (Math.cos(this._time * 57) * af.shake * 1.8) : 0;

      // Apply hero-pose stage scale/position/flip cleanly around character center
      const cw = (this.rig.canvas && this.rig.canvas.width) || 896;
      const ch = (this.rig.canvas && this.rig.canvas.height) || 896;
      const cx0 = bodyP.x || cw * 0.5;
      const cy0 = (bodyP.y + headP.y) * 0.5 || ch * 0.5;
      this._layerContainer.pivot.set(cx0, cy0);
      this._layerContainer.position.set(cx0 + af.x * 2.4 + shakeX, cy0 + af.y * 2.4 + shakeY);
      this._layerContainer.scale.set(af.scale * af.scaleX, af.scale * af.scaleY);
      this._layerContainer.rotation = (af.rot * Math.PI) / 180;

      // Subtle unified torso sway so Cloth_Top, Neck, Arms, and the neck-hinge stay 100% locked together (zero shear/gap!)
      const bodyAng = (P.ParamBodyAngleZ + P.ParamBodyAngleX * 0.22) * 0.42 * Math.PI / 180;
      const bodyDx = P.ParamBodyAngleX * 0.30;
      const breathDy = -P.ParamBreath * 5.5 + bounceY;
      const breathScaleY = 1.0 + P.ParamBreath * 0.010;
      const breathScaleX = 1.0 - P.ParamBreath * 0.004;

      const headAx = P.ParamAngleX / 30.0; // -1..1
      const headAy = P.ParamAngleY / 30.0; // -1..1
      const headRot = (P.ParamAngleZ * 0.65 + P.ParamAngleX * 0.14) * Math.PI / 180;

      // Velocity impulse + wind gust for spring-damper hair/accessory physics
      const velX = (headAx - this._prevHeadX) / Math.max(0.01, dt);
      const velY = (headAy - this._prevHeadY) / Math.max(0.01, dt);
      this._prevHeadX = headAx;
      this._prevHeadY = headAy;

      const physVal = {};
      for (const [pk, sp] of Object.entries(this._springs)) {
        const windGust = (af.wind || 0) * (0.65 + 0.35 * Math.sin(this._time * 9.5 + pk.length));
        const target = -headAx * 0.6 - velX * 0.08 + windGust + Math.sin(this._time * 1.4 + pk.length) * 0.18;
        physVal[pk] = sp.step(target, dt);
      }

      const rotPt = (px, py, ox, oy, ang) => {
        const dx = px - ox, dy = py - oy;
        const c = Math.cos(ang), s = Math.sin(ang);
        return [ox + dx * c - dy * s, oy + dx * s + dy * c];
      };

      // World neck position after body breathing & sway
      const [wnx0, wny0] = rotPt(neckP.x, neckP.y, bodyP.x, bodyP.y, bodyAng);
      const wnx = wnx0 + bodyDx;
      const wny = wny0 + breathDy;

      const eyeTravelX = Math.max(4, (eyeL.w || 34) * 0.14);
      const eyeTravelY = Math.max(3, (eyeL.h || 24) * 0.13);
      const browTravel = Math.max(5, (headP.h || 180) * 0.045);

      const headW = headP.w || 180;
      const parallaxAmpX = headW * 0.095;
      const parallaxAmpY = (headP.h || 180) * 0.065;

      for (const item of this._pieces) {
        const m = item.meta;
        const sp = item.sprite;
        const bone = m.bone;
        const isHeadBone = ['head', 'hair_front', 'hair_back', 'eye_l', 'eye_r', 'iris_l', 'iris_r', 'iris_both', 'brow_l', 'brow_r', 'mouth'].includes(bone);

        let x = item.baseX;
        let y = item.baseY;
        let rot = 0;
        let sx = 1.0;
        let sy = 1.0;

        if (isHeadBone) {
          // Follow neck joint + head rotation around neck pivot
          const [rx, ry] = rotPt(x, y, neckP.x, neckP.y, bodyAng + headRot * (m.rot || 1));
          x = rx + (wnx - neckP.x) + headAx * parallaxAmpX * (m.px || 0);
          y = ry + (wny - neckP.y) - headAy * parallaxAmpY * (m.py || 0);
          rot = bodyAng + headRot * (m.rot || 1);

          // 2.5D head perspective foreshortening
          sx = 1.0 - Math.abs(headAx) * 0.035;

          // Eye blink / smile / gaze
          if (bone === 'eye_l' || bone === 'iris_l') {
            const open = Math.max(0.05, Math.min(1.25, P.ParamEyeLOpen));
            sy *= open;
            y += (eyeL.y - item.baseY) * (1 - open) * 0.85;
            if (bone === 'iris_l') {
              x += P.ParamEyeBallX * eyeTravelX;
              y -= P.ParamEyeBallY * eyeTravelY;
            }
          } else if (bone === 'eye_r' || bone === 'iris_r') {
            const open = Math.max(0.05, Math.min(1.25, P.ParamEyeROpen));
            sy *= open;
            y += (eyeR.y - item.baseY) * (1 - open) * 0.85;
            if (bone === 'iris_r') {
              x += P.ParamEyeBallX * eyeTravelX;
              y -= P.ParamEyeBallY * eyeTravelY;
            }
          } else if (bone === 'iris_both') {
            const open = Math.max(0.05, Math.min(1.25, (P.ParamEyeLOpen + P.ParamEyeROpen) * 0.5));
            sy *= open;
            x += P.ParamEyeBallX * eyeTravelX;
            y -= P.ParamEyeBallY * eyeTravelY;
          } else if (bone === 'brow_l') {
            y -= P.ParamBrowLY * browTravel;
            rot += P.ParamBrowLAngle * 0.16;
          } else if (bone === 'brow_r') {
            y -= P.ParamBrowRY * browTravel;
            rot -= P.ParamBrowRAngle * 0.16;
          } else if (bone === 'mouth') {
            const mo = Math.max(0, Math.min(1.2, P.ParamMouthOpenY));
            const mf = Math.max(-1, Math.min(1, P.ParamMouthForm));
            sy *= (1.0 + mo * 0.85);
            sx *= (1.0 + mf * 0.14 - mo * 0.08);
            y += mo * (mouthP.h || 14) * 0.18;
          }
        } else if (bone === 'neck') {
          // Locked cleanly to the unified torso transform at the collar, leaning softly with head at the chin
          const [rx, ry] = rotPt(x, y, bodyP.x, bodyP.y, bodyAng);
          const neckBaseY = neckP.y + (headP.h || 160) * 0.16;
          const [nx, ny] = rotPt(rx, ry, neckP.x, neckBaseY, headRot * 0.28);
          x = nx + bodyDx + headAx * parallaxAmpX * 0.12;
          y = ny + breathDy - headAy * parallaxAmpY * 0.06;
          rot = bodyAng + headRot * 0.28;
          sx = breathScaleX;
          sy = breathScaleY;
        } else {
          // Body / arms / wings / tail — ALL share the exact same unified torso transform so collar & neck never drift apart
          const [rx, ry] = rotPt(x, y, bodyP.x, bodyP.y, bodyAng);
          x = rx + bodyDx + headAx * parallaxAmpX * (m.px || 0) * 0.22;
          y = ry + breathDy;
          rot = bodyAng;
          sx = breathScaleX;
          sy = breathScaleY;
          if (bone === 'arm_l' && A.arm_l) {
            const [salx, saly] = rotPt(A.arm_l.x, A.arm_l.y, bodyP.x, bodyP.y, bodyAng);
            const sway = Math.sin(this._time * 1.45) * 0.025 + P.ParamBreath * 0.02 + (af.armL || 0);
            const [ax, ay] = rotPt(x, y, salx + bodyDx, saly + breathDy, sway);
            x = ax; y = ay; rot += sway;
          } else if (bone === 'arm_r' && A.arm_r) {
            const [sarx, sary] = rotPt(A.arm_r.x, A.arm_r.y, bodyP.x, bodyP.y, bodyAng);
            const sway = -Math.sin(this._time * 1.45) * 0.025 - P.ParamBreath * 0.02 + (af.armR || 0);
            const [ax, ay] = rotPt(x, y, sarx + bodyDx, sary + breathDy, sway);
            x = ax; y = ay; rot += sway;
          }
        }

        // Apply secondary spring physics (hair, ribbons, wings, tail)
        if (m.physics && physVal[m.physics] != null) {
          const pv = physVal[m.physics];
          const pcfg = (this.rig.physics || {})[m.physics] || {};
          const pivX = (m.physics.startsWith('hair')) ? (crownP.x + (wnx - neckP.x)) : (wnx);
          const pivY = (m.physics.startsWith('hair')) ? (crownP.y + (wny - neckP.y)) : (wny);
          const dRot = pv * (pcfg.sway_rot || 0.08);
          const [px2, py2] = rotPt(x, y, pivX, pivY, dRot);
          x = px2 + pv * (pcfg.sway_x || 12) * 0.45;
          y = py2 + Math.abs(velY) * 0.02;
          rot += dRot;
        }

        sp.x = x;
        sp.y = y;
        sp.rotation = rot;
        sp.scale.set(sx, sy);
      }

      // Deform articulated 3-bone PIXI.SimpleMesh arms (Shoulder -> Elbow -> Wrist) with zero elbow pinching!
      for (const entry of this._armMeshes) {
        const ch = entry.arm.chain;
        const isL = ch.side === 'l';
        // Convention: positive arm = raise outward/up; positive elbow = bend inward/up toward chest & face
        const shDelta = isL ? -(P.ParamArmL || 0) : (P.ParamArmR || 0);
        const elDelta = isL ? (P.ParamElbowL || 0) : -(P.ParamElbowR || 0);
        const wrDelta = isL ? -(P.ParamWristL || 0) : (P.ParamWristR || 0);

        const [sx0, sy0] = rotPt(ch.S.x, ch.S.y, bodyP.x, bodyP.y, bodyAng);
        const Sx = sx0 + bodyDx, Sy = sy0 + breathDy;

        const a0 = bodyAng + shDelta;
        const a1 = a0 + elDelta;
        const a2 = a1 + wrDelta;

        const rotVec = (vx, vy, ang) => {
          const c = Math.cos(ang), s = Math.sin(ang);
          return [vx * c - vy * s, vx * s + vy * c];
        };

        const [u0x, u0y] = rotVec(ch.uSE.x, ch.uSE.y, a0);
        const [u1x, u1y] = rotVec(ch.uEW.x, ch.uEW.y, a1);
        const [u2x, u2y] = rotVec(ch.uWH.x, ch.uWH.y, a2);

        const Ex = Sx + u0x * ch.dSE, Ey = Sy + u0y * ch.dSE;
        const Wx = Ex + u1x * ch.dEW, Wy = Ey + u1y * ch.dEW;
        const Hx = Wx + u2x * ch.dWH, Hy = Wy + u2y * ch.dWH;
        this._armJointsWorld[ch.side] = { Sx, Sy, Ex, Ey, Wx, Wy, Hx, Hy };

        const buf = entry.arm.mesh.geometry.getBuffer('aVertexPosition');
        const data = buf.data;
        const mv = entry.arm.metaVerts;
        for (let i = 0; i < mv.length; i++) {
          const v = mv[i];
          // Spine point along bent 3-bone chain (smoothly rounded across elbow & wrist!)
          let px, py;
          if (v.s <= ch.sE) {
            const dist = v.s * ch.totalL;
            px = Sx + u0x * dist;
            py = Sy + u0y * dist;
          } else if (v.s <= ch.sW) {
            const dist = (v.s - ch.sE) * ch.totalL;
            px = Ex + u1x * dist;
            py = Ey + u1y * dist;
          } else {
            const dist = (v.s - ch.sW) * ch.totalL;
            px = Wx + u2x * dist;
            py = Wy + u2y * dist;
          }
          // Angle-preserving smooth normal rotation -> zero elbow volume collapse / candy-wrapper pinch!
          const ang = a0 + v.wEl * elDelta + v.wWr * wrDelta;
          const baseUx = ch.uSE.x * (1 - v.wEl) + ch.uEW.x * (v.wEl - v.wWr) + ch.uWH.x * v.wWr;
          const baseUy = ch.uSE.y * (1 - v.wEl) + ch.uEW.y * (v.wEl - v.wWr) + ch.uWH.y * v.wWr;
          const bLen = Math.hypot(baseUx, baseUy) || 1;
          const [dux, duy] = rotVec(baseUx / bLen, baseUy / bLen, ang);
          const nx = -duy, ny = dux;
          data[i * 2] = px + nx * v.perp;
          data[i * 2 + 1] = py + ny * v.perp;
        }
        buf.update();
      }

      // Update blush position & intensity
      const blush = Math.max(0, Math.min(1, Math.max(P.ParamCheek, P.ParamTere)));
      this._blushG.alpha = blush * 0.85;
      if (blush > 0.01) {
        this._blushG.x = (wnx - neckP.x) + headAx * parallaxAmpX * 0.45;
        this._blushG.y = (wny - neckP.y) - headAy * parallaxAmpY * 0.35;
      }

      // Live animated skeleton HUD if toggled on (now shows live articulated Shoulder -> Elbow -> Wrist bones too!)
      if (this._showSkeleton) {
        const g = this._skelG;
        g.clear();
        const [whx, why] = rotPt(headP.x, headP.y, neckP.x, neckP.y, bodyAng + headRot);
        const hx = whx + (wnx - neckP.x) + headAx * parallaxAmpX * 0.3;
        const hy = why + (wny - neckP.y) - headAy * parallaxAmpY * 0.2;
        g.lineStyle(4, 0x19e6ff, 0.9);
        g.moveTo(bodyP.x + bodyDx, bodyP.y + breathDy);
        g.lineTo(wnx, wny);
        g.lineTo(hx, hy);
        // Draw articulated arm bone chains
        for (const side of ['l', 'r']) {
          const j = this._armJointsWorld[side];
          if (!j) continue;
          g.lineStyle(4, 0xffc857, 0.92);
          g.moveTo(wnx, wny);
          g.lineTo(j.Sx, j.Sy);
          g.lineTo(j.Ex, j.Ey);
          g.lineTo(j.Wx, j.Wy);
          g.beginFill(0xffc857, 1);
          g.drawCircle(j.Sx, j.Sy, 6);
          g.drawCircle(j.Ex, j.Ey, 6);
          g.beginFill(0xff8c57, 1);
          g.drawCircle(j.Wx, j.Wy, 5);
          g.endFill();
        }
        g.beginFill(0x19e6ff, 1);
        g.drawCircle(bodyP.x + bodyDx, bodyP.y + breathDy, 8);
        g.drawCircle(wnx, wny, 7);
        g.beginFill(0x6effa0, 1);
        g.drawCircle(hx, hy, 7);
        g.endFill();
      }
    }
  }

  global.Rig2DModel = Rig2DModel;
})(window);
