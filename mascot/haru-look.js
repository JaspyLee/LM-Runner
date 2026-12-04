/* Haru's wardrobe for LM Chat: hairstyles, hair colours, hats, eyewear and hair clips.
   Loaded with the mascot (served by the search bridge from D:\LocalAI\mascot). Accessories are small vector images
   pinned each frame to points on her model (eyes, ears, top of the head), so they turn and tilt with her.
   Placement units: s = the distance between her eyes on screen. w = width in s; dx/dy = offset in s along her
   head's right/up directions; ax/ay = which point of the image sits on the anchor (0..1); tilt in degrees. */
(function () {
  const O = '#2b1b25';      // outline colour, matching the model's line art
  const svg = (w, h, body) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">${body}</svg>`;

  // ---- hair colours: texture recolour (hue, saturation, value * mul + add) and the matching overlay colour
  const HAIR_COLORS = [
    { id: 'natural', name: 'Lavender', hex: '#77698a', tex: null },
    { id: 'black', name: 'Black', tex: [250, 0.12, 0.45, 0.0] },
    { id: 'brown', name: 'Chestnut', tex: [24, 0.45, 0.75, 0.05] },
    { id: 'blonde', name: 'Blonde', tex: [44, 0.45, 0.55, 0.42] },
    { id: 'pink', name: 'Pink', tex: [335, 0.40, 0.65, 0.30] },
    { id: 'silver', name: 'Silver', tex: [225, 0.05, 0.50, 0.45] },
    { id: 'cyan', name: 'Neon cyan', tex: [187, 0.55, 0.65, 0.22] },
    { id: 'red', name: 'Crimson', tex: [355, 0.55, 0.75, 0.06] },
  ];
  const hsvHex = (h, s, v) => {
    const c = v * s, x = c * (1 - Math.abs((h / 60) % 2 - 1)), m = v - c;
    const [r, g, b] = h < 60 ? [c, x, 0] : h < 120 ? [x, c, 0] : h < 180 ? [0, c, x] : h < 240 ? [0, x, c] : h < 300 ? [x, 0, c] : [c, 0, x];
    return '#' + [r, g, b].map(t => Math.round((t + m) * 255).toString(16).padStart(2, '0')).join('');
  };
  for (const c of HAIR_COLORS) {      // overlay colours: the recolour applied to the natural mid-tone (v 0.54)
    const [h, s, mul, add] = c.tex || [268, 0.24, 1, 0];
    const v = Math.min(1, 0.54 * mul + add);
    c.hex = c.hex || hsvHex(h, s, v); c.dark = hsvHex(h, Math.min(1, s * 1.1), v * 0.62);
  }

  // ---- hair overlays (drawn behind her head, in her hair colour)
  const TAILS = [      // img: a hair picture (recoloured with her hair); w in eye distances, anchor = top of the tail
    { img: 'haru2/outfits/tail_l.png', at: 'earL', w: 0.84, ax: 0.56, ay: 0.03, dx: -0.39, dy: 1.06, tilt: 0, back: true },
    { img: 'haru2/outfits/tail_r.png', at: 'earR', w: 0.80, ax: 0.40, ay: 0.03, dx: 0.35, dy: 1.07, tilt: 0, back: true }];
  const bun = (C, D) => svg(100, 100,
    `<circle cx="50" cy="52" r="40" fill="${C}" stroke="${O}" stroke-width="3"/>` +
    `<path d="M50 22 C76 24 82 60 56 72 C36 80 26 56 44 48" fill="none" stroke="${D}" stroke-width="3" stroke-linecap="round"/>`);
  const HAIRSTYLES = [
    { id: 'twist', name: 'Side twist', hide: [], over: [] },
    { id: 'bob', name: 'Bob', hide: ['D_PSD_03'], over: [] },
    // The official long twin tails of Live2D's other Haru (cut from her texture by make-haru2.ps1), placed where
    // they sit on her: tops behind the head, above and just outside the ears.
    { id: 'twintails', name: 'Twin tails', hide: ['D_PSD_03'], over: TAILS },
    // Ponytail: one of the official long tails, tied high at the back of her crown (its top hidden behind her head),
    // fuller, flaring out past her head, then angled down behind her back.
    { id: 'ponytail', name: 'Ponytail', hide: ['D_PSD_03'], over: [
      { img: 'haru2/outfits/tail_r.png', at: 'top', w: 1.2, ax: 0.40, ay: 0.03, dx: 0.5, dy: -0.4, tilt: -9, back: true }] },
    { id: 'buns', name: 'Space buns', hide: ['D_PSD_03'], over: [
      { art: bun, at: 'top', w: 1.15, ax: 0.5, ay: 0.55, dx: -0.95, dy: -0.25, tilt: 0, back: true },
      { art: bun, at: 'top', w: 1.15, ax: 0.5, ay: 0.55, dx: 0.95, dy: -0.25, tilt: 0, back: true, flip: true }] },
  ];

  // ---- hats
  const HATS = [
    { id: 'none', name: 'None' },
    { id: 'beret', name: 'Beret', at: 'top', w: 2.9, ax: 0.5, ay: 0.82, dx: 0.15, dy: -0.85, tilt: 8, art: () => svg(200, 110,
      `<defs><radialGradient id="g" cx=".4" cy=".35" r=".8"><stop offset="0" stop-color="#e2475f"/><stop offset="1" stop-color="#8e1f35"/></radialGradient></defs>` +
      `<path d="M14 78 C10 40 70 14 118 16 C170 18 196 46 188 70 C182 88 120 96 70 94 C34 92 16 88 14 78 Z" fill="url(#g)" stroke="${O}" stroke-width="3.5"/>` +
      `<path d="M40 86 C80 98 140 96 176 80" fill="none" stroke="#6d1528" stroke-width="5" stroke-linecap="round"/>` +
      `<path d="M112 17 L116 5 L122 17" fill="#8e1f35" stroke="${O}" stroke-width="3" stroke-linejoin="round"/>`) },
    { id: 'catears', name: 'Cat ears', at: 'top', w: 2.4, ax: 0.5, ay: 0.9, dx: 0, dy: -0.7, tilt: 0, art: () => svg(240, 120,      // just the ears, no headband
      `<path d="M38 92 L52 12 L104 66 Z" fill="#2a2630" stroke="${O}" stroke-width="3.5" stroke-linejoin="round"/><path d="M54 76 L60 32 L88 62 Z" fill="#f19bb8"/>` +
      `<path d="M202 92 L188 12 L136 66 Z" fill="#2a2630" stroke="${O}" stroke-width="3.5" stroke-linejoin="round"/><path d="M186 76 L180 32 L152 62 Z" fill="#f19bb8"/>`) },
    // a small gold crown with red gems, perched at a jaunty angle on the side of her head
    { id: 'crown', name: 'Little crown', at: 'top', w: 1.0, ax: 0.5, ay: 0.92, dx: 0.42, dy: -0.72, tilt: 14, art: () => svg(100, 76,
      `<path d="M10 66 L6 18 L30 40 L50 6 L70 40 L94 18 L90 66 Z" fill="#f2c230" stroke="#7a5410" stroke-width="3.5" stroke-linejoin="round"/>` +
      `<path d="M10 56 H90" stroke="#c48d16" stroke-width="3"/><path d="M14 28 L28 44 M86 28 L72 44" stroke="#ffe48a" stroke-width="2.5" stroke-linecap="round"/>` +
      `<circle cx="50" cy="48" r="7" fill="#d22a3a" stroke="#7a1420" stroke-width="2"/><circle cx="27" cy="54" r="4.5" fill="#d22a3a" stroke="#7a1420" stroke-width="1.6"/><circle cx="73" cy="54" r="4.5" fill="#d22a3a" stroke="#7a1420" stroke-width="1.6"/>` +
      `<circle cx="6" cy="16" r="4" fill="#f2c230" stroke="#7a5410" stroke-width="2"/><circle cx="50" cy="5" r="4.5" fill="#f2c230" stroke="#7a5410" stroke-width="2"/><circle cx="94" cy="16" r="4" fill="#f2c230" stroke="#7a5410" stroke-width="2"/>` +
      `<circle cx="47" cy="45" r="2" fill="#fff" fill-opacity=".8"/>`) },
    { id: 'cap', name: 'Cap', at: 'top', w: 2.9, ax: 0.5, ay: 0.72, dx: 0, dy: -0.45, tilt: 0, art: () => svg(220, 140,
      `<defs><linearGradient id="c" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#34407a"/><stop offset="1" stop-color="#1c2553"/></linearGradient></defs>` +
      `<path d="M30 100 C30 40 80 14 111 14 C150 14 192 40 192 100 Z" fill="url(#c)" stroke="${O}" stroke-width="3.5"/>` +
      `<path d="M111 16 L111 98 M70 24 C60 50 58 80 62 98 M152 24 C162 50 164 80 160 98" fill="none" stroke="#141b3d" stroke-width="2"/>` +
      `<ellipse cx="111" cy="106" rx="94" ry="17" fill="#141b3d" stroke="${O}" stroke-width="3.5"/>` +
      `<circle cx="111" cy="14" r="6" fill="#34407a" stroke="${O}" stroke-width="2.5"/><circle cx="111" cy="62" r="11" fill="#19e6ff"/>`) },
    { id: 'halo', name: 'Neon halo', at: 'top', w: 2.4, ax: 0.5, ay: 0.5, dx: 0, dy: 0.62, tilt: 0, art: () => svg(200, 70,
      `<ellipse cx="100" cy="35" rx="86" ry="21" fill="none" stroke="#19e6ff" stroke-opacity=".25" stroke-width="16"/>` +
      `<ellipse cx="100" cy="35" rx="86" ry="21" fill="none" stroke="#19e6ff" stroke-width="6"/>` +
      `<ellipse cx="100" cy="35" rx="86" ry="21" fill="none" stroke="#e8fdff" stroke-width="2"/>`) },
    // Headphones: cups over her ears (2.3 eye distances apart, just outside her face) and a band that arcs over the
    // top of her head (its top 1.85 eye distances above the cups). 1 unit of the picture = 0.01 eye distances.
    { id: 'headphones', name: 'Headphones', at: 'ears', w: 2.8, ax: 0.5, ay: 0.833, dx: 0, dy: 0, tilt: 0, art: () => svg(280, 300,
      `<path d="M26 226 C26 3 254 3 254 226" fill="none" stroke="#22252e" stroke-width="15" stroke-linecap="round"/>` +
      `<path d="M26 226 C26 3 254 3 254 226" fill="none" stroke="#3a3f4d" stroke-width="5" stroke-linecap="round"/>` +
      `<rect x="20" y="200" width="12" height="22" rx="3" fill="#2b2f3a" stroke="${O}" stroke-width="2"/><rect x="248" y="200" width="12" height="22" rx="3" fill="#2b2f3a" stroke="${O}" stroke-width="2"/>` +
      `<rect x="6" y="212" width="40" height="76" rx="17" fill="#1d2029" stroke="${O}" stroke-width="3.5"/><rect x="14" y="228" width="24" height="44" rx="10" fill="none" stroke="#19e6ff" stroke-width="3"/>` +
      `<rect x="234" y="212" width="40" height="76" rx="17" fill="#1d2029" stroke="${O}" stroke-width="3.5"/><rect x="242" y="228" width="24" height="44" rx="10" fill="none" stroke="#19e6ff" stroke-width="3"/>`) },
    { id: 'flowers', name: 'Flower crown', at: 'top', w: 2.7, ax: 0.5, ay: 0.62, dx: 0, dy: -0.4, tilt: 0, art: () => {
      const fl = (x, y, c) => [0, 72, 144, 216, 288].map(a => `<ellipse cx="${x}" cy="${y - 9}" rx="7" ry="10" fill="${c}" stroke="${O}" stroke-width="1.5" transform="rotate(${a} ${x} ${y})"/>`).join('') + `<circle cx="${x}" cy="${y}" r="5" fill="#f3d36b"/>`;
      return svg(240, 80, `<path d="M10 56 Q120 18 230 56" fill="none" stroke="#4f8a4a" stroke-width="5" stroke-linecap="round"/>` +
        fl(38, 46, '#f7b6cc') + fl(80, 34, '#ffffff') + fl(120, 30, '#f59ab8') + fl(160, 34, '#ffffff') + fl(202, 46, '#f7b6cc'));
    } },
  ];

  // ---- eyewear (centred between her eyes; the eye centres sit 100 units apart in each drawing)
  const frames = lens => svg(220, 80,
    `<circle cx="60" cy="40" r="30" fill="${lens}" stroke="#2b2b34" stroke-width="4"/><circle cx="160" cy="40" r="30" fill="${lens}" stroke="#2b2b34" stroke-width="4"/>` +
    `<path d="M90 36 Q110 26 130 36" fill="none" stroke="#2b2b34" stroke-width="4"/><path d="M30 36 L4 30 M190 36 L216 30" stroke="#2b2b34" stroke-width="4" stroke-linecap="round"/>`);
  const EYEWEAR = [
    { id: 'none', name: 'None' },
    { id: 'glasses', name: 'Round glasses', at: 'eyes', w: 2.2, ax: 0.5, ay: 0.5, dx: 0, dy: 0, tilt: 0, art: () => frames('rgba(200,230,255,.12)') },
    { id: 'shades', name: 'Sunglasses', at: 'eyes', w: 2.2, ax: 0.5, ay: 0.5, dx: 0, dy: 0, tilt: 0, art: () => frames('rgba(15,15,28,.86)').replace('</svg>',
      '<path d="M44 26 L58 22 M144 26 L158 22" stroke="rgba(255,255,255,.55)" stroke-width="3" stroke-linecap="round"/></svg>') },
    { id: 'visor', name: 'Cyber visor', at: 'eyes', w: 2.6, ax: 0.5, ay: 0.46, dx: 0, dy: 0, tilt: 0, art: () => svg(260, 70,
      `<rect x="8" y="12" width="244" height="40" rx="20" fill="none" stroke="#19e6ff" stroke-opacity=".25" stroke-width="12"/>` +
      `<rect x="8" y="12" width="244" height="40" rx="20" fill="rgba(25,230,255,.26)" stroke="#19e6ff" stroke-width="3"/>` +
      `<path d="M26 24 H234 M22 32 H238 M26 40 H234" stroke="rgba(255,255,255,.35)" stroke-width="1.5"/>`) },
  ];

  // ---- hair clips (pinned to the top of her left bangs)
  const CLIPS = [
    { id: 'none', name: 'None' },
    { id: 'bow', name: 'Bow', at: 'clip', w: 1.05, ax: 0.5, ay: 0.5, dx: 0, dy: 0, tilt: -18, art: () => svg(120, 80,
      `<path d="M60 40 C40 10 6 14 10 40 C6 66 40 70 60 40 Z" fill="#e2475f" stroke="${O}" stroke-width="3"/>` +
      `<path d="M60 40 C80 10 114 14 110 40 C114 66 80 70 60 40 Z" fill="#e2475f" stroke="${O}" stroke-width="3"/>` +
      `<ellipse cx="60" cy="40" rx="10" ry="12" fill="#b52a45" stroke="${O}" stroke-width="2.5"/>`) },
    { id: 'sakura', name: 'Sakura', at: 'clip', w: 0.8, ax: 0.5, ay: 0.5, dx: 0, dy: 0, tilt: 0, art: () => svg(100, 100,
      [0, 72, 144, 216, 288].map(a => `<ellipse cx="50" cy="28" rx="15" ry="22" fill="#f7b6cc" stroke="#c9668b" stroke-width="2.5" transform="rotate(${a} 50 50)"/>`).join('') +
      `<circle cx="50" cy="50" r="9" fill="#f3d36b" stroke="#c9668b" stroke-width="2"/>`) },
    { id: 'star', name: 'Star', at: 'clip', w: 0.75, ax: 0.5, ay: 0.5, dx: 0, dy: 0, tilt: -12, art: () => svg(100, 100,
      `<path d="M50 6 L62 38 L96 38 L68 58 L79 92 L50 72 L21 92 L32 58 L4 38 L38 38 Z" fill="#f4c542" stroke="#8a6514" stroke-width="3.5" stroke-linejoin="round"/>`) },
    { id: 'cyberpin', name: 'Cyber pin', at: 'clip', w: 0.6, ax: 0.5, ay: 0.5, dx: 0, dy: 0, tilt: 0, art: () => svg(80, 80,
      `<path d="M40 4 L76 40 L40 76 L4 40 Z" fill="none" stroke="#19e6ff" stroke-opacity=".3" stroke-width="10" stroke-linejoin="round"/>` +
      `<path d="M40 4 L76 40 L40 76 L4 40 Z" fill="#19e6ff" fill-opacity=".85" stroke="#e8fdff" stroke-width="3" stroke-linejoin="round"/>`) },
    // Red bauble hair ties: a pair of glossy beads on each twin tail, where the tails are tied (shown with twin tails).
    { id: 'baubles', name: 'Red bauble ties', needs: 'twintails', parts: [
      { at: 'earL', w: 0.5, ax: 0.5, ay: 0.5, dx: -0.3, dy: 0.95, tilt: -8, art: () => baubles() },
      { at: 'earR', w: 0.5, ax: 0.5, ay: 0.5, dx: 0.33, dy: 0.95, tilt: 8, art: () => baubles() }] },
  ];
  function baubles() {
    const bead = (cx, cy) => `<circle cx="${cx}" cy="${cy}" r="17" fill="url(#g)" stroke="${O}" stroke-width="2.5"/><ellipse cx="${cx - 6}" cy="${cy - 7}" rx="5" ry="3.5" fill="#fff" fill-opacity=".75"/>`;
    return svg(90, 50, `<defs><radialGradient id="g" cx=".38" cy=".35" r=".7"><stop offset="0" stop-color="#ff7d8f"/><stop offset=".55" stop-color="#e2233f"/><stop offset="1" stop-color="#8e1027"/></radialGradient></defs>` +
      `<path d="M30 25 H60" stroke="#5a0f1c" stroke-width="7" stroke-linecap="round"/>` + bead(24, 25) + bead(66, 25));
  }

  // ---- neckwear: her scarf (part of the model) or a necklace in its place, pinned to her collar
  const SCARF = ['D_PSD_06', 'D_PSD_24', 'D_PSD_25', 'D_PSD_26', 'D_PSD_27'];      // the scarf's pieces, hidden for a necklace
  const pearls = () => {
    let b = '';
    for (let i = 0; i <= 14; i++) { const t = i / 14, x = 12 + t * 136, y = 12 + 46 * (1 - Math.pow(2 * t - 1, 2)); b += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${i === 7 ? 8 : 6}" fill="#f6f1e7" stroke="#b9ae9c" stroke-width="1.5"/><circle cx="${(x - 2).toFixed(1)}" cy="${(y - 2).toFixed(1)}" r="1.8" fill="#fff"/>`; }
    return svg(160, 80, b);
  };
  const NECKWEAR = [
    { id: 'none', name: 'Bare collar', hide: SCARF },
    { id: 'scarf', name: 'Scarf' },
    // blouseDy: on the blouse (white lace neckline) these hang a little higher, on her collarbone, so they show
    { id: 'pearls', name: 'Pearls', hide: SCARF, at: 'neck', w: 1.35, ax: 0.5, ay: 0.12, dx: 0, dy: -0.5, blouseDy: 0.1, tilt: 0, rotK: 0.4, art: pearls },
    { id: 'choker', name: 'Choker', hide: SCARF, at: 'neck', w: 1.0, ax: 0.5, ay: 0.4, dx: 0, dy: -0.12, tilt: 0, rotK: 0.4, art: () => svg(160, 60,
      `<path d="M8 16 Q80 40 152 16 L152 28 Q80 52 8 28 Z" fill="#17141c" stroke="${O}" stroke-width="2.5"/>` +
      `<path d="M80 40 L88 50 L80 60 L72 50 Z" fill="#e2475f" stroke="${O}" stroke-width="2"/><circle cx="78" cy="48" r="1.8" fill="#fff"/>`) },
    // spiked collar: a black band studded with silver spikes, worn like the choker
    { id: 'spiked', name: 'Spiked collar', hide: SCARF, at: 'neck', w: 1.12, ax: 0.5, ay: 0.55, dx: 0, dy: -0.1, tilt: 0, rotK: 0.4, art: () => svg(180, 70,
      `<path d="M8 30 Q90 54 172 30 L172 46 Q90 70 8 46 Z" fill="#141217" stroke="${O}" stroke-width="2.5"/>` +
      [22, 50, 78, 102, 130, 158].map((x, i) => { const y = 37 + 10 * Math.sin(Math.PI * (x - 8) / 164); return `<path d="M${x - 7} ${y} L${x} ${y - 22 - (i === 2 || i === 3 ? 4 : 0)} L${x + 7} ${y} Z" fill="#d8dde3" stroke="#5c636b" stroke-width="2" stroke-linejoin="round"/>`; }).join('') +
      `<path d="M10 37 Q90 60 170 37" fill="none" stroke="#3a3540" stroke-width="2"/>`) },
    { id: 'locket', name: 'Heart locket', hide: SCARF, at: 'neck', w: 1.2, ax: 0.5, ay: 0.06, dx: 0, dy: -0.4, blouseDy: 0, tilt: 0, rotK: 0.4, art: () => svg(140, 120,
      `<path d="M10 8 Q70 90 130 8" fill="none" stroke="#d9a441" stroke-width="2.5"/>` +
      `<path d="M70 70 C62 58 46 62 48 76 C50 88 64 96 70 104 C76 96 90 88 92 76 C94 62 78 58 70 70 Z" fill="#e8b64c" stroke="#8a6514" stroke-width="2.5"/>` +
      `<path d="M58 72 C58 68 62 66 64 68" fill="none" stroke="#fff6d8" stroke-width="2" stroke-linecap="round"/>`) },
    { id: 'collar', name: 'Cyber collar', hide: SCARF, at: 'neck', w: 1.05, ax: 0.5, ay: 0.4, dx: 0, dy: -0.12, tilt: 0, rotK: 0.4, art: () => svg(160, 60,
      `<path d="M8 16 Q80 40 152 16 L152 30 Q80 54 8 30 Z" fill="none" stroke="#19e6ff" stroke-opacity=".3" stroke-width="10"/>` +
      `<path d="M8 16 Q80 40 152 16 L152 30 Q80 54 8 30 Z" fill="#141a26" stroke="#19e6ff" stroke-width="2.5"/>` +
      `<path d="M40 30 L40 38 M60 34 L60 42 M100 34 L100 42 M120 30 L120 38" stroke="#19e6ff" stroke-width="2"/><circle cx="80" cy="40" r="4.5" fill="#ff2bd6"/>`) },
  ];

  // ---- badges, worn on her right breast (the viewer's left) (pinned to her neck point and offset; behind her crossed arms)
  const snakeCrest = () => svg(80, 96,
    `<path d="M6 6 H74 V44 C74 70 58 84 40 92 C22 84 6 70 6 44 Z" fill="#17402c" stroke="#c9ced6" stroke-width="4" stroke-linejoin="round"/>` +
    `<path d="M12 12 H68 V44 C68 66 55 78 40 85 C25 78 12 66 12 44 Z" fill="none" stroke="#8f979f" stroke-width="1.5"/>` +
    `<path d="M50 24 C30 18 22 34 36 42 C50 50 52 64 32 70 C24 72 20 68 22 64" fill="none" stroke="#0d2418" stroke-width="10" stroke-linecap="round"/>` +
    `<path d="M50 24 C30 18 22 34 36 42 C50 50 52 64 32 70 C24 72 20 68 22 64" fill="none" stroke="#3fbf6a" stroke-width="6.5" stroke-linecap="round"/>` +
    `<ellipse cx="54" cy="25" rx="8" ry="6" fill="#3fbf6a" stroke="#0d2418" stroke-width="2"/><circle cx="56" cy="23.5" r="1.6" fill="#0d2418"/>` +
    `<path d="M61 26 L67 25 M65 25 L68 23 M65 25 L68 27" stroke="#d23b3b" stroke-width="1.4" stroke-linecap="round"/>`);
  const BADGES = [
    { id: 'none', name: 'None' },
    { id: 'snake', name: 'Snake crest', at: 'neck', w: 0.5, ax: 0.5, ay: 0.5, dx: -0.85, dy: -1.15, blouseDy: 0.15, tilt: 0, rotK: 0.4, art: snakeCrest },
  ];

  // ---- custom hair colour: hue 0-360, saturation 0-100, brightness 0-100 -> the texture recolour parameters
  const customHair = c => [c.h, Math.min(1, c.s / 100 * 0.85), 0.85, 0.15 + 0.8 * c.l / 100 - 0.54 * 0.85];

  // ---- ready-made looks: one click sets every part (anything not listed resets to her default)
  const LOOKS = [
    { id: 'classic', name: 'Classic', look: { outfit: 'office', hairStyle: 'twist', hairColor: 'natural', hat: 'none', eyes: 'none', clip: 'none', neck: 'scarf' } },
    { id: 'lofi', name: 'Lofi study', look: { outfit: 'lofi', hairStyle: 'buns', hairColor: 'brown', hat: 'headphones', eyes: 'none', clip: 'none', neck: 'scarf' } },
    { id: 'netrunner', name: 'Netrunner', look: { outfit: 'neon-runner', hairStyle: 'bob', hairColor: 'cyan', hat: 'none', eyes: 'visor', clip: 'cyberpin', neck: 'collar' } },
    // Malfoid: the popular "girl Malfoy" look. Platinum-blonde sleek ponytail, the school uniform in deep green,
    // cool grey eyes, a bare collar, a green snake crest (an original design) and a smug sneer.
    { id: 'malfoid', name: 'Malfoid', look: { outfit: 'school', outfitTint: { suit: '#1e4a34' }, hairStyle: 'ponytail', hairColor: 'custom', hairCustom: { h: 46, s: 20, l: 88 },
      hat: 'none', eyes: 'none', clip: 'none', neck: 'none', eyeColor: 'silver', eyeGlow: false, restFace: 'smug', fang: 'none', badge: 'snake' } },
    // Bowsette: the dark take. Near-black blouse, blonde ponytail, red eyes, a fang and a smug grin, a spiked
    // collar and a little gold crown.
    { id: 'bowsette', name: 'Bowsette', look: { outfit: 'dress', outfitTint: { blouse: '#1c1a22' }, hairStyle: 'ponytail', hairColor: 'custom', hairCustom: { h: 44, s: 78, l: 90 }, hat: 'crown', eyes: 'none', clip: 'none', neck: 'spiked',
      eyeColor: 'crimson', eyeGlow: false, restFace: 'smug', fang: 'left', badge: 'none' } },
    { id: 'campus', name: 'Campus', look: { outfit: 'school', hairStyle: 'twintails', hairColor: 'natural', hat: 'none', eyes: 'glasses', clip: 'bow', neck: 'scarf' } },
  ];

  // ---- secret-agent sunglasses, worn while LM Chat's Agent mode is on: sleek black angular lenses with a glint
  const AGENT_SHADES = { id: 'agentShades', at: 'eyes', w: 2.3, ax: 0.5, ay: 0.5, dx: 0, dy: 0.02, tilt: 0, art: () => svg(230, 70,
    `<path d="M14 14 H104 Q108 14 106 22 L98 48 Q94 58 80 58 H38 Q22 58 18 46 L10 24 Q8 14 14 14 Z" fill="#0b0b10" stroke="#000" stroke-width="3" stroke-linejoin="round"/>` +
    `<path d="M126 14 H216 Q222 14 220 24 L212 46 Q208 58 192 58 H150 Q136 58 132 48 L124 22 Q122 14 126 14 Z" fill="#0b0b10" stroke="#000" stroke-width="3" stroke-linejoin="round"/>` +
    `<path d="M104 20 Q115 14 126 20" fill="none" stroke="#000" stroke-width="5"/><path d="M12 18 L2 16 M218 18 L228 16" stroke="#000" stroke-width="4" stroke-linecap="round"/>` +
    `<path d="M24 22 L46 22 L30 40 Z" fill="#fff" fill-opacity=".28"/><path d="M136 22 L158 22 L142 40 Z" fill="#fff" fill-opacity=".28"/>` +
    `<path d="M20 15 H100 M132 15 H212" stroke="#3a3f4d" stroke-width="2"/>`) };

  EYEWEAR.push(Object.assign({}, AGENT_SHADES, { name: 'Agent shades' }));      // also wearable any time

  window.HaruLook = { AGENT_SHADES, HAIR_COLORS, HAIRSTYLES, HATS, EYEWEAR, CLIPS, NECKWEAR, BADGES, LOOKS, customHair };
})();
