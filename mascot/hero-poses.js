/* LM-Runner HeroPoses — Shared Hero Pose presets, arbitrary LLM keyframe animation evaluator,
 * and PIXI.Graphics particle/aura FX renderer for both Rig2D auto-rigged characters and Cubism4 mascots.
 */
(function (global) {
  'use strict';

  const HERO_POSES = {
    hero_landing: {
      id: 'hero_landing', name: 'Hero Landing', icon: '⚡', duration: 2.6, fx: 'shockwave', fxColor: '#19e6ff',
      keyframes: [
        { t: 0.00, y: -115, scale: 0.94, rot: -8, headY: -18, armL: 0.9, armR: 0.85, elbowL: 0.95, elbowR: 0.85, wind: 1.8, eyeOpen: 1.1 },
        { t: 0.22, y: 42, scale: 1.07, scaleY: 0.86, rot: 7, headY: -22, headZ: -10, armL: 0.65, armR: 0.95, elbowL: 1.35, elbowR: 0.65, wristR: -0.35, wind: 2.6, shake: 12, brow: -0.8, eyeOpen: 0.78, mouthForm: 0.4 },
        { t: 0.44, y: 36, scale: 1.05, scaleY: 0.89, rot: 5, headY: -16, headZ: -8, armL: 0.55, armR: 0.85, elbowL: 1.2, elbowR: 0.55, wind: 1.5, brow: -0.7, eyeOpen: 0.82 },
        { t: 0.76, y: -10, scale: 1.04, scaleY: 1.02, rot: -2, headY: 14, headZ: 4, armL: 0.3, armR: 0.45, elbowL: 0.5, elbowR: 0.65, wind: 0.9, brow: 0.25, smile: 0.35, mouthForm: 0.7 },
        { t: 1.00, y: 0, scale: 1.0, scaleY: 1.0, rot: 0, headY: 0, headZ: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0, wind: 0 },
      ],
    },
    power_up: {
      id: 'power_up', name: 'Power Up', icon: '🔥', duration: 3.0, fx: 'aura', fxColor: '#ffb703',
      keyframes: [
        { t: 0.00, y: 0, scale: 1.0, armL: 0, armR: 0, elbowL: 0, elbowR: 0, wind: 0 },
        { t: 0.18, y: 18, scale: 0.96, scaleY: 0.93, headY: -14, armL: 0.15, armR: 0.15, elbowL: 1.35, elbowR: 1.35, brow: -0.9, eyeOpen: 0.75, shake: 5, wind: 1.2 },
        { t: 0.45, y: -34, scale: 1.07, scaleY: 1.04, headY: 16, headZ: 3, armL: 0.85, armR: 0.85, elbowL: 1.25, elbowR: 1.25, wristL: -0.35, wristR: -0.35, brow: 0.85, eyeOpen: 1.25, mouthOpen: 0.75, mouthForm: 0.8, shake: 9, wind: 3.2 },
        { t: 0.78, y: -40, scale: 1.09, scaleY: 1.03, headY: 12, headZ: -3, armL: 0.78, armR: 0.78, elbowL: 1.15, elbowR: 1.15, brow: 0.65, eyeOpen: 1.15, mouthOpen: 0.55, mouthForm: 0.9, shake: 6, wind: 2.8 },
        { t: 1.00, y: 0, scale: 1.0, scaleY: 1.0, headY: 0, headZ: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0, wind: 0, shake: 0 },
      ],
    },
    victory: {
      id: 'victory', name: 'Victory Jump', icon: '🏆', duration: 2.3, fx: 'sparkles', fxColor: '#52ffab',
      keyframes: [
        { t: 0.00, y: 0, scale: 1.0, armL: 0, armR: 0, elbowL: 0, elbowR: 0 },
        { t: 0.14, y: 16, scaleY: 0.92, rot: -4, armL: 0.15, armR: 0.15, elbowL: 0.5, elbowR: 0.5 },
        { t: 0.36, y: -62, scale: 1.06, scaleY: 1.04, rot: 7, headY: 12, headZ: 10, armL: 0.45, armR: 1.15, elbowL: 0.75, elbowR: 1.05, wristR: 0.35, smile: 0.95, eyeOpen: 0.58, mouthOpen: 0.65, mouthForm: 1.0, blush: 0.55, wind: 1.8 },
        { t: 0.56, y: 6, scaleY: 0.95, rot: -4, armL: 0.35, armR: 0.95, elbowL: 0.65, elbowR: 1.25, smile: 0.9, eyeOpen: 0.65, mouthOpen: 0.4, mouthForm: 1.0, blush: 0.5 },
        { t: 0.74, y: -38, scale: 1.04, rot: 5, headZ: -8, armL: 1.05, armR: 1.05, elbowL: 0.85, elbowR: 0.85, wristL: 0.3, wristR: 0.3, smile: 0.95, eyeOpen: 0.6, mouthOpen: 0.5, mouthForm: 1.0, blush: 0.55, wind: 1.4 },
        { t: 1.00, y: 0, scale: 1.0, scaleY: 1.0, rot: 0, headZ: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0, wind: 0 },
      ],
    },
    salute: {
      id: 'salute', name: 'Hero Salute', icon: '🫡', duration: 2.5, fx: 'sparkles', fxColor: '#19e6ff',
      keyframes: [
        { t: 0.00, y: 0, rot: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0 },
        { t: 0.20, y: -12, scale: 1.04, rot: -3, headY: 8, headX: -6, headZ: -6, armR: 0.85, elbowR: 1.65, wristR: -0.25, armL: 0.12, elbowL: 0.25, brow: 0.45, smile: 0.5, mouthForm: 0.8, wink: 0.85 },
        { t: 0.76, y: -14, scale: 1.04, rot: -3, headY: 8, headX: -6, headZ: -6, armR: 0.85, elbowR: 1.65, wristR: -0.25, armL: 0.12, elbowL: 0.25, brow: 0.45, smile: 0.55, mouthForm: 0.85, wink: 0.85 },
        { t: 1.00, y: 0, scale: 1.0, rot: 0, headY: 0, headX: 0, headZ: 0, armR: 0, elbowR: 0, armL: 0, elbowL: 0, wink: 0 },
      ],
    },
    dramatic_reveal: {
      id: 'dramatic_reveal', name: 'Dramatic Reveal', icon: '🎬', duration: 2.7, fx: 'speedlines', fxColor: '#ff4d8d',
      keyframes: [
        { t: 0.00, y: 0, scale: 1.0, rot: 0, headX: 0 },
        { t: 0.16, y: 12, scale: 0.92, rot: -8, headX: -18, headZ: -10, armL: 0.2, armR: 0.2, elbowL: 1.1, elbowR: 1.1, eyeOpen: 0.6 },
        { t: 0.34, y: -18, scale: 1.18, rot: 6, headX: 16, headY: 8, headZ: 12, armL: 0.95, armR: 0.85, elbowL: 0.55, elbowR: 1.25, wristL: 0.4, brow: 0.8, eyeOpen: 1.18, mouthForm: 0.85, shake: 8, wind: 2.2 },
        { t: 0.78, y: -16, scale: 1.16, rot: 5, headX: 14, headY: 6, headZ: 10, armL: 0.85, armR: 0.75, elbowL: 0.5, elbowR: 1.15, brow: 0.7, eyeOpen: 1.1, mouthForm: 0.9, wind: 1.2 },
        { t: 1.00, y: 0, scale: 1.0, rot: 0, headX: 0, headY: 0, headZ: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0, wind: 0 },
      ],
    },
    float_magic: {
      id: 'float_magic', name: 'Arcane Float', icon: '✨', duration: 3.4, fx: 'runes', fxColor: '#b388ff',
      keyframes: [
        { t: 0.00, x: 0, y: 0, rot: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0 },
        { t: 0.25, x: -16, y: -44, rot: -6, headY: 10, headZ: 8, armL: 0.65, armR: 0.55, elbowL: 0.95, elbowR: 0.75, wristL: 0.45, wristR: -0.3, wind: 1.6, smile: 0.4, mouthForm: 0.6 },
        { t: 0.55, x: 18, y: -56, rot: 6, headY: 14, headZ: -8, armL: 0.55, armR: 0.75, elbowL: 0.75, elbowR: 1.05, wristL: -0.3, wristR: 0.45, wind: -1.6, smile: 0.5, mouthForm: 0.7, eyeOpen: 0.85 },
        { t: 0.82, x: -8, y: -30, rot: -3, headY: 6, headZ: 4, armL: 0.4, armR: 0.4, elbowL: 0.55, elbowR: 0.55, wind: 1.0 },
        { t: 1.00, x: 0, y: 0, rot: 0, headY: 0, headZ: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0, wind: 0 },
      ],
    },
    spin_flourish: {
      id: 'spin_flourish', name: 'Idol Spin', icon: '💫', duration: 2.2, fx: 'sparkles', fxColor: '#ff78c4',
      keyframes: [
        { t: 0.00, y: 0, scaleX: 1.0, rot: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0 },
        { t: 0.25, y: -26, scaleX: 0.12, rot: -6, armL: 0.75, armR: 0.75, elbowL: 0.6, elbowR: 0.6, wind: 3.0 },
        { t: 0.50, y: -36, scaleX: -1.0, rot: 4, armL: 0.95, armR: 0.95, elbowL: 0.8, elbowR: 0.8, wind: -2.6, smile: 0.8, mouthForm: 0.9 },
        { t: 0.75, y: -20, scaleX: 0.12, rot: 6, armL: 0.75, armR: 0.75, elbowL: 0.7, elbowR: 0.7, wind: 2.8 },
        { t: 0.90, y: -8, scaleX: 1.04, rot: -4, headZ: 10, armL: 0.35, armR: 0.95, elbowL: 0.7, elbowR: 1.35, wristR: 0.45, smile: 0.95, wink: 0.9, mouthForm: 1.0, blush: 0.6 },
        { t: 1.00, y: 0, scaleX: 1.0, rot: 0, headZ: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0, wink: 0, wind: 0 },
      ],
    },
    bow: {
      id: 'bow', name: 'Gracious Bow', icon: '🙇', duration: 2.4, fx: 'sparkles', fxColor: '#f5b041',
      keyframes: [
        { t: 0.00, y: 0, scaleY: 1.0, headY: 0, eyeOpen: 1.0, elbowL: 0, elbowR: 0 },
        { t: 0.30, y: 26, scaleY: 0.92, rot: 3, headY: -26, headZ: 4, armL: -0.1, armR: -0.1, elbowL: 0.85, elbowR: 0.85, eyeOpen: 0.08, smile: 0.7, mouthForm: 0.6 },
        { t: 0.68, y: 26, scaleY: 0.92, rot: 3, headY: -26, headZ: 4, armL: -0.1, armR: -0.1, elbowL: 0.85, elbowR: 0.85, eyeOpen: 0.08, smile: 0.75, mouthForm: 0.7 },
        { t: 1.00, y: 0, scaleY: 1.0, rot: 0, headY: 0, headZ: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0, eyeOpen: 1.0 },
      ],
    },
    battle_ready: {
      id: 'battle_ready', name: 'Battle Stance', icon: '⚔️', duration: 2.8, fx: 'lightning', fxColor: '#38e8ff',
      keyframes: [
        { t: 0.00, x: 0, y: 0, rot: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0 },
        { t: 0.20, x: -16, y: 18, scale: 1.05, scaleY: 0.94, rot: -10, headX: 16, headY: -8, headZ: 10, armL: 0.65, armR: 0.45, elbowL: 1.25, elbowR: 1.45, wristL: -0.3, wristR: -0.3, brow: -0.95, eyeOpen: 0.78, mouthForm: -0.3, wind: 2.4, shake: 5 },
        { t: 0.55, x: -12, y: 12, scale: 1.06, scaleY: 0.96, rot: -9, headX: 18, headY: -6, headZ: 12, armL: 0.75, armR: 0.55, elbowL: 1.35, elbowR: 1.55, brow: -0.95, eyeOpen: 0.8, mouthForm: -0.2, wind: 2.0 },
        { t: 0.82, x: -14, y: 15, scale: 1.05, scaleY: 0.95, rot: -8, headX: 14, headY: -6, headZ: 9, armL: 0.6, armR: 0.4, elbowL: 1.2, elbowR: 1.4, brow: -0.8, wind: 1.6 },
        { t: 1.00, x: 0, y: 0, scale: 1.0, scaleY: 1.0, rot: 0, headX: 0, headY: 0, headZ: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0, wind: 0 },
      ],
    },
    shy_fidget: {
      id: 'shy_fidget', name: 'Bashful Sway', icon: '💗', duration: 2.6, fx: 'hearts', fxColor: '#ff6b9d',
      keyframes: [
        { t: 0.00, x: 0, y: 0, rot: 0, blush: 0, elbowL: 0, elbowR: 0 },
        { t: 0.25, x: -12, y: 6, rot: -7, headX: -12, headY: -8, headZ: -11, armL: -0.05, armR: -0.05, elbowL: 1.15, elbowR: 1.15, wristL: 0.25, wristR: 0.25, eyeOpen: 0.76, smile: 0.55, blush: 1.0, mouthForm: 0.5 },
        { t: 0.55, x: 12, y: 4, rot: 7, headX: 12, headY: -6, headZ: 11, armL: -0.05, armR: -0.05, elbowL: 1.25, elbowR: 1.25, wristL: -0.2, wristR: -0.2, eyeOpen: 0.74, smile: 0.65, blush: 1.0, mouthForm: 0.6 },
        { t: 0.80, x: -6, y: 5, rot: -4, headX: -6, headY: -5, headZ: -6, elbowL: 0.95, elbowR: 0.95, eyeOpen: 0.8, smile: 0.6, blush: 0.9 },
        { t: 1.00, x: 0, y: 0, rot: 0, headX: 0, headY: 0, headZ: 0, armL: 0, armR: 0, elbowL: 0, elbowR: 0, blush: 0 },
      ],
    },
  };

  const ZERO_FRAME = {
    x: 0, y: 0, rot: 0, scale: 1, scaleX: 1, scaleY: 1,
    headX: 0, headY: 0, headZ: 0, armL: 0, armR: 0,
    elbowL: 0, elbowR: 0, wristL: 0, wristR: 0,
    eyeOpen: 1, smile: 0, wink: 0, brow: 0,
    mouthOpen: 0, mouthForm: 0, blush: 0, wind: 0, shake: 0,
  };

  function smoothstep(u) {
    const c = Math.max(0, Math.min(1, u));
    return c * c * (3 - 2 * c);
  }

  function clampNum(v, lo, hi, fallback) {
    const n = Number(v);
    return Number.isFinite(n) ? Math.max(lo, Math.min(hi, n)) : fallback;
  }

  function normalizeAnim(spec) {
    if (!spec) return null;
    if (typeof spec === 'string') {
      const k = spec.toLowerCase().trim().replace(/[\s\-]+/g, '_');
      return HERO_POSES[k] || null;
    }
    if (spec.pose && HERO_POSES[String(spec.pose).toLowerCase().replace(/[\s\-]+/g, '_')]) {
      const base = HERO_POSES[String(spec.pose).toLowerCase().replace(/[\s\-]+/g, '_')];
      return Object.assign({}, base, {
        duration: clampNum(spec.duration, 0.6, 8.0, base.duration),
        fx: spec.fx || base.fx,
        fxColor: spec.fxColor || spec.accent || base.fxColor,
      });
    }
    const rawKfs = Array.isArray(spec.keyframes) ? spec.keyframes : [];
    if (!rawKfs.length) return HERO_POSES.victory;
    const kfs = rawKfs.map((kf, idx) => {
      const t = kf.t != null ? clampNum(kf.t, 0, 1, idx / Math.max(1, rawKfs.length - 1)) : (idx / Math.max(1, rawKfs.length - 1));
      return {
        t,
        x: clampNum(kf.x, -140, 140, 0),
        y: clampNum(kf.y, -160, 120, 0),
        rot: clampNum(kf.rot, -720, 720, 0),
        scale: clampNum(kf.scale, 0.72, 1.38, 1),
        scaleX: clampNum(kf.scaleX, -1.35, 1.35, 1),
        scaleY: clampNum(kf.scaleY, 0.70, 1.35, 1),
        headX: clampNum(kf.headX, -35, 35, 0),
        headY: clampNum(kf.headY, -35, 35, 0),
        headZ: clampNum(kf.headZ, -35, 35, 0),
        armL: clampNum(Math.abs(Number(kf.armL) || 0) > 3.2 ? (Number(kf.armL) * Math.PI / 180) : kf.armL, -2.4, 2.4, 0),
        armR: clampNum(Math.abs(Number(kf.armR) || 0) > 3.2 ? (Number(kf.armR) * Math.PI / 180) : kf.armR, -2.4, 2.4, 0),
        elbowL: clampNum(Math.abs(Number(kf.elbowL) || 0) > 3.2 ? (Number(kf.elbowL) * Math.PI / 180) : kf.elbowL, -0.6, 2.3, 0),
        elbowR: clampNum(Math.abs(Number(kf.elbowR) || 0) > 3.2 ? (Number(kf.elbowR) * Math.PI / 180) : kf.elbowR, -0.6, 2.3, 0),
        wristL: clampNum(Math.abs(Number(kf.wristL) || 0) > 3.2 ? (Number(kf.wristL) * Math.PI / 180) : kf.wristL, -1.2, 1.2, 0),
        wristR: clampNum(Math.abs(Number(kf.wristR) || 0) > 3.2 ? (Number(kf.wristR) * Math.PI / 180) : kf.wristR, -1.2, 1.2, 0),
        eyeOpen: kf.eyeOpen != null ? clampNum(kf.eyeOpen, 0.05, 1.3, 1) : 1,
        smile: clampNum(kf.smile, 0, 1, 0),
        wink: clampNum(kf.wink, 0, 1, 0),
        brow: clampNum(kf.brow, -1, 1, 0),
        mouthOpen: clampNum(kf.mouthOpen, 0, 1, 0),
        mouthForm: clampNum(kf.mouthForm, -1, 1, 0),
        blush: clampNum(kf.blush, 0, 1, 0),
        wind: clampNum(kf.wind, -4, 4, 0),
        shake: clampNum(kf.shake, 0, 20, 0),
      };
    }).sort((a, b) => a.t - b.t);
    if (kfs[0].t > 0.01) kfs.unshift(Object.assign({ t: 0 }, ZERO_FRAME));
    if (kfs[kfs.length - 1].t < 0.99) kfs.push(Object.assign({ t: 1 }, ZERO_FRAME));
    return {
      id: 'custom',
      name: String(spec.name || 'Custom Animation').slice(0, 48),
      icon: String(spec.icon || '🎬').slice(0, 4),
      duration: clampNum(spec.duration, 0.8, 7.5, 2.5),
      fx: String(spec.fx || 'sparkles').toLowerCase(),
      fxColor: String(spec.fxColor || spec.accent || '#19e6ff'),
      keyframes: kfs,
    };
  }

  function evalAnim(anim, progress) {
    const kfs = anim.keyframes;
    const p = Math.max(0, Math.min(1, progress));
    let a = kfs[0], b = kfs[kfs.length - 1];
    for (let i = 0; i < kfs.length - 1; i++) {
      if (p >= kfs[i].t && p <= kfs[i + 1].t) { a = kfs[i]; b = kfs[i + 1]; break; }
    }
    const span = Math.max(1e-5, b.t - a.t);
    const u = smoothstep((p - a.t) / span);
    const out = {};
    for (const k in ZERO_FRAME) {
      const va = a[k] != null ? a[k] : ZERO_FRAME[k];
      const vb = b[k] != null ? b[k] : ZERO_FRAME[k];
      out[k] = va + (vb - va) * u;
    }
    return out;
  }

  function parseColorHex(hex, fallback = 0x19e6ff) {
    if (typeof hex === 'number') return hex;
    const m = /^#?([0-9a-f]{6})$/i.exec(String(hex || '').trim());
    return m ? parseInt(m[1], 16) : fallback;
  }

  // Real-time PIXI.Graphics particle & anime FX layer
  class HeroFXLayer extends PIXI.Container {
    constructor(width = 220, height = 300) {
      super();
      this.w = width;
      this.h = height;
      this.g = new PIXI.Graphics();
      this.addChild(this.g);
      this._kind = null;
      this._color = 0x19e6ff;
      this._t = 0;
      this._dur = 2.0;
      this._particles = [];
    }

    trigger(kind, colorHex, duration = 2.4) {
      this._kind = kind || 'sparkles';
      this._color = parseColorHex(colorHex, 0x19e6ff);
      this._t = 0;
      this._dur = Math.max(0.6, duration);
      this._particles = [];
      const cx = this.w * 0.5, cy = this.h * 0.52;
      const count = (kind === 'aura' || kind === 'sparkles') ? 26 : (kind === 'hearts' ? 14 : 18);
      for (let i = 0; i < count; i++) {
        const ang = (Math.PI * 2 * i) / count + Math.random() * 0.5;
        this._particles.push({
          x: cx + (Math.random() - 0.5) * this.w * 0.65,
          y: kind === 'aura' ? (this.h * 0.92 - Math.random() * this.h * 0.35) : (cy + (Math.random() - 0.5) * this.h * 0.45),
          vx: Math.cos(ang) * (24 + Math.random() * 65),
          vy: (kind === 'aura' || kind === 'hearts') ? -(45 + Math.random() * 95) : Math.sin(ang) * (24 + Math.random() * 65),
          sz: 3 + Math.random() * 6,
          ph: Math.random() * Math.PI * 2,
          ang,
        });
      }
    }

    update(dt) {
      this.g.clear();
      if (!this._kind || this._t >= this._dur) return;
      this._t += dt;
      const p = Math.min(1, this._t / this._dur);
      const fade = p < 0.12 ? (p / 0.12) : (p > 0.72 ? Math.max(0, (1 - p) / 0.28) : 1);
      const g = this.g, col = this._color, cx = this.w * 0.5, cy = this.h * 0.52;

      if (this._kind === 'shockwave') {
        const imp = Math.max(0, (p - 0.18) / 0.55);
        if (imp > 0 && imp < 1) {
          const rx = this.w * (0.12 + imp * 0.58);
          const ry = rx * 0.24;
          g.lineStyle(4 * (1 - imp), col, (1 - imp) * 0.95);
          g.drawEllipse(cx, this.h * 0.88, rx, ry);
          g.lineStyle(2 * (1 - imp), 0xffffff, (1 - imp) * 0.75);
          g.drawEllipse(cx, this.h * 0.88, rx * 0.72, ry * 0.72);
        }
      } else if (this._kind === 'speedlines') {
        g.lineStyle(2, col, fade * 0.55);
        for (let i = 0; i < 20; i++) {
          const a = (i / 20) * Math.PI * 2 + this._t * 0.8;
          const r0 = Math.min(this.w, this.h) * (0.34 + 0.08 * Math.sin(this._t * 14 + i));
          const r1 = Math.max(this.w, this.h) * 0.82;
          g.moveTo(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0);
          g.lineTo(cx + Math.cos(a) * r1, cy + Math.sin(a) * r1);
        }
      } else if (this._kind === 'runes') {
        const r = Math.min(this.w, this.h) * 0.34;
        g.lineStyle(2, col, fade * 0.75);
        g.drawEllipse(cx, this.h * 0.84, r, r * 0.25);
        g.lineStyle(1.5, 0xffffff, fade * 0.5);
        for (let i = 0; i < 6; i++) {
          const a = this._t * 1.6 + (i * Math.PI) / 3;
          const ox = cx + Math.cos(a) * r * 0.92;
          const oy = cy + Math.sin(a) * r * 0.45 - 12;
          g.beginFill(col, fade * 0.85);
          g.drawCircle(ox, oy, 3.2);
          g.endFill();
        }
      } else if (this._kind === 'lightning') {
        if (Math.sin(this._t * 28) > -0.2) {
          g.lineStyle(2.2, col, fade * 0.9);
          for (let b = 0; b < 3; b++) {
            let lx = cx + (b - 1) * this.w * 0.24, ly = this.h * 0.14;
            g.moveTo(lx, ly);
            for (let s = 0; s < 5; s++) {
              lx += (Math.random() - 0.5) * 34;
              ly += this.h * 0.14;
              g.lineTo(lx, ly);
            }
          }
        }
      }

      // Draw particles for sparkles, aura, hearts, shockwave embers
      for (const pt of this._particles) {
        pt.x += pt.vx * dt * (this._kind === 'aura' ? 0.18 : 0.65);
        pt.y += pt.vy * dt;
        if (this._kind === 'aura' && pt.y < this.h * 0.1) pt.y = this.h * 0.92;
        const tw = 0.5 + 0.5 * Math.sin(this._t * 10 + pt.ph);
        const al = fade * (0.45 + 0.55 * tw);
        if (this._kind === 'aura') {
          g.beginFill(col, al * 0.75);
          g.drawEllipse(pt.x, pt.y, pt.sz * 0.6, pt.sz * 2.2);
          g.endFill();
        } else if (this._kind === 'hearts') {
          const s = pt.sz * 0.9;
          g.beginFill(col, al * 0.9);
          g.drawCircle(pt.x - s * 0.45, pt.y, s * 0.55);
          g.drawCircle(pt.x + s * 0.45, pt.y, s * 0.55);
          g.drawPolygon([pt.x - s, pt.y + s * 0.15, pt.x + s, pt.y + s * 0.15, pt.x, pt.y + s * 1.25]);
          g.endFill();
        } else {
          // 4-point star sparkle
          const s = pt.sz * (0.65 + 0.5 * tw);
          g.beginFill(tw > 0.7 ? 0xffffff : col, al);
          g.drawPolygon([
            pt.x, pt.y - s, pt.x + s * 0.28, pt.y - s * 0.28,
            pt.x + s, pt.y, pt.x + s * 0.28, pt.y + s * 0.28,
            pt.x, pt.y + s, pt.x - s * 0.28, pt.y + s * 0.28,
            pt.x - s, pt.y, pt.x - s * 0.28, pt.y - s * 0.28,
          ]);
          g.endFill();
        }
      }
    }
  }

  // Parse inline [POSE:name] and [ANIM:{...}] tags from LLM replies cleanly
  function extractMascotCues(text) {
    const cues = [];
    if (!text) return { clean: '', cues };
    let clean = String(text);
    clean = clean.replace(/\[POSE:([a-z0-9_\-\s]+)\]/gi, (_, rawName) => {
      const norm = rawName.trim().toLowerCase().replace(/[\s\-]+/g, '_');
      if (HERO_POSES[norm]) cues.push({ kind: 'pose', pose: norm, anim: HERO_POSES[norm] });
      return '';
    });
    // Balanced-brace parser for [ANIM:{...}] so nested keyframes arrays parse cleanly
    let idx = clean.search(/\[ANIM:\s*\{/i);
    let safety = 0;
    while (idx >= 0 && safety++ < 8) {
      const startBrace = clean.indexOf('{', idx);
      let depth = 0, endBrace = -1, inStr = false, esc = false;
      for (let i = startBrace; i < clean.length; i++) {
        const ch = clean[i];
        if (esc) { esc = false; continue; }
        if (ch === '\\') { esc = true; continue; }
        if (ch === '"') { inStr = !inStr; continue; }
        if (inStr) continue;
        if (ch === '{') depth++;
        else if (ch === '}') { depth--; if (depth === 0) { endBrace = i; break; } }
      }
      if (endBrace < 0) break; // incomplete JSON while streaming — leave until closing brace arrives
      const closeBracket = clean.indexOf(']', endBrace);
      if (closeBracket < 0) break;
      const jsonStr = clean.slice(startBrace, endBrace + 1);
      try {
        const parsed = JSON.parse(jsonStr);
        const normAnim = normalizeAnim(parsed);
        if (normAnim) cues.push({ kind: 'anim', anim: normAnim, raw: parsed });
      } catch { }
      clean = clean.slice(0, idx) + clean.slice(closeBracket + 1);
      idx = clean.search(/\[ANIM:\s*\{/i);
    }
    // Hide partial in-flight [POSE:... or [ANIM:{... while streaming
    clean = clean.replace(/\[(?:POSE|ANIM):[^\]]*$/i, '');
    return { clean: clean.replace(/\n{3,}/g, '\n\n').trimEnd(), cues };
  }

  global.HeroPoses = {
    PRESETS: HERO_POSES,
    LIST: Object.values(HERO_POSES),
    normalizeAnim,
    evalAnim,
    HeroFXLayer,
    extractMascotCues,
  };
})(window);
