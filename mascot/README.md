# Mascot Assets Folder (`mascot/`)

This folder is served statically by `gufo-search-bridge.py` at `/mascot/*` for `lm-chat.html`'s optional animated Live2D corner companion.

**All licensed Live2D SDK files and character models are intentionally excluded from this repository.**

## Drop-In Checklist

1. **Runtime JS libraries** (place directly inside `mascot/`):
   - `pixi.min.js` — PixiJS v6 browser bundle
   - `live2dcubismcore.min.js` — from the [Live2D Cubism SDK for Web](https://www.live2d.com/en/sdk/download/web/)
   - `cubism4.min.js` — from [`pixi-live2d-display`](https://github.com/guansss/pixi-live2d-display)
   - `haru-look.js` — **already included** (MIT procedural SVG wardrobe overlays)

2. **Character folders** (place your own licensed Live2D Cubism 4 models here):
   - Default slot: `mascot/haru-full/Haru.lite.model3.json` (plus `.moc3`, texture PNGs, expressions, motions)
   - Extra characters: `mascot/chars/<CharacterName>/<CharacterName>.model3.json`

3. **Register or customize characters** in `lm-chat.html` under `const CHARS = { ... };`.

Everything under `mascot/chars/`, `mascot/haru*/`, and `mascot/*.min.js` is gitignored so your licensed assets stay strictly local.
