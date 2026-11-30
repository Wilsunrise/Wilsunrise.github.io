// Page cfd/ : voiture (DrivAer) et avion (NASA CRM) dans les vrais résultats OpenFOAM, en three.js.
// Même rendu que les WebP du profil (generator/cfd3d/scene.js du dépôt Wilsunrise), en temps réel :
// - les comètes sont calculées dans le shader (temps de transit par point) : rien à recalculer côté CPU ;
// - le halo (bloom) des WebP est remplacé par un trait large et doux sous les têtes : moins cher sur téléphone ;
// - la résolution baisse d'elle-même si les images par seconde chutent.
// Données : cfd/data/*.bin.gz, écrites par tools/cfd/build_data.py (en-tête JSON + tableaux quantifiés).

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";

// Échelle des vitesses des WebP : bleu profond (lent), cyan, vert, jaune, rouge (rapide).
const RAMP_HEX = ["#1a3cff", "#2484ff", "#12d4f0", "#2be07a", "#d8f03a", "#ffc21f", "#ff6a1a", "#ff1f2a"];
const RAMP = RAMP_HEX.map((c) => new THREE.Color(c));
const ramp = (x, out) => {
  const t = Math.min(Math.max(x, 0), 1) * (RAMP.length - 1), i = Math.min(Math.floor(t), RAMP.length - 2);
  return out.copy(RAMP[i]).lerp(RAMP[i + 1], t - i);
};

// Réglages repris de generator/render_cfd.py (LOOK, LOOK_PLANE). Vue : azimut et élévation de départ (degrés).
const COMMON = {
  cpStops: [[0.12, "#b8a04a"], [0.35, "#e2b734"], [0.65, "#e87a2a"], [0.95, "#e0461e"]], cpCold: "#2f6bff",
  cpTint: 0.72, cpFrom: 0.08, cpFade: 0.2, cpTintCold: 0.2, cpGlow: 0.32, crease: 40,
  rimColor: "#bcd4ff", rimPow: 4, cometTail: 0.12, cometWhite: 0.2,
};
const PIECES = {
  car: {
    ...COMMON, file: "data/car.bin.gz", color: "#1c222c", metal: 0.6, rough: 0.22, clearcoat: 1, clearcoatRough: 0.04,
    envBody: 1.0, rimGain: 0.5, ground: -0.3176, floor: "#2a3854", floorRadius: 3.4, shadow: 0.8, reflection: 0.38,
    lam: 2.4, rate: 0.5, cometGain: 2.4, target: [1.6, 0.12, 0], az: 222, el: 12, fov: 30, fill: 0.78, radius: 2.45,
    lines: 0.7,
  },
  plane: {
    ...COMMON, file: "data/plane.bin.gz", color: "#b0b8c2", metal: 0.3, rough: 0.45, clearcoat: 0.05, clearcoatRough: 0.5,
    envBody: 1.6, rimGain: 0.3, ground: null, lam: 24, rate: 1 / 3, cometGain: 1.4,
    key: [1.0, [-50, 60, 40]], rim: [0.3, [70, 15, -40]], under: [0.55, [-30, -60, 20]],
    target: [36, 5, 0], az: 150, el: -14, fov: 26, fill: 0.86, radius: 32, lines: 1,
  },
};

const $ = (s) => document.querySelector(s);
const canvas = $("#view");
const fracs = { car: 0.7, plane: 1 };     // part des lignes montrée au départ : 223 pour la voiture, les 204 de l'avion
const state = { piece: "car", speed: 1, mode: 0, paused: matchMedia("(prefers-reduced-motion: reduce)").matches, t: 0 };
const cache = {}, downloads = {};
// la voiture est demandée tout de suite, pendant que le reste s'initialise
const download = (name, onProgress) => (downloads[name] ||= fetchData(PIECES[name].file, (f) => download.progress?.(name, f)));
const fromHash = () => (location.hash === "#avion" ? "plane" : "car");
const first = fromHash();
download(first);

// ------------------------------------------------------------------ rendu

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
let pixelRatio = Math.min(devicePixelRatio || 1, 2);
renderer.setPixelRatio(pixelRatio);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.95;
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = backdrop();
const pm = new THREE.PMREMGenerator(renderer);
scene.environment = pm.fromScene(studio(), 0.045).texture;   // reflets doux d'un studio (bandes lumineuses)
pm.dispose();

const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 4000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.autoRotate = !state.paused;
controls.autoRotateSpeed = 0.5;
controls.addEventListener("start", () => { controls.autoRotate = false; hideHint(); });

function backdrop() {             // dégradé radial bleu nuit → noir, comme les WebP
  const c = document.createElement("canvas");
  c.width = 512; c.height = 256;
  const g = c.getContext("2d");
  const gr = g.createRadialGradient(256, 141, 5, 256, 141, 300);
  gr.addColorStop(0, "#0f1626"); gr.addColorStop(1, "#03050a");
  g.fillStyle = gr; g.fillRect(0, 0, 512, 256);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function studio() {               // bandes lumineuses longues : reflets en traits, jamais brûlés
  const s = new THREE.Scene();
  s.background = new THREE.Color("#000000");
  const strip = (w, h, x, y, z, rx, ry, i, col = "#ffffff") => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(col).multiplyScalar(i), side: THREE.DoubleSide }));
    m.position.set(x, y, z); m.rotation.set(rx, ry, 0); s.add(m);
  };
  strip(14, 3.0, 1.5, 7, 0, Math.PI / 2, 0, 1.0);
  strip(14, 0.6, 1.5, 3.2, -7, 0, 0, 1.0);
  strip(16, 1.4, 1.5, -0.6, -6, -0.35, 0, 1.3);
  strip(0.8, 5, -7, 3, 0, 0, Math.PI / 2, 0.6, "#cfe0ff");
  return s;
}

// ------------------------------------------------------------------ données

async function fetchData(url, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + " : " + r.status);
  const total = +r.headers.get("content-length") || 0, reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (total) onProgress?.(got / total);
  }
  let buf = await new Blob(parts).arrayBuffer();
  const b = new Uint8Array(buf, 0, 2);
  if (b[0] === 0x1f && b[1] === 0x8b) {         // gzip, si le serveur ne l'a pas déjà décodé
    buf = await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  }
  return buf;
}

function parse(buf) {
  const dv = new DataView(buf), hl = dv.getUint32(4, true);
  const H = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, hl)));
  const base = 8 + hl, sec = {};
  for (const [name, off, len] of H.sections) sec[name] = new Uint8Array(buf, base + off, len);
  return [H, sec];
}

// uint16 rangés en deux plans d'octets (bas puis haut)
const u16 = (bytes) => {
  const n = bytes.length / 2, out = new Uint16Array(n);
  for (let i = 0; i < n; i++) out[i] = bytes[i] | (bytes[n + i] << 8);
  return out;
};
// positions : différences successives par composante, modulo 65536
function positions(bytes, lo, sc) {
  const d = u16(bytes), n = d.length / 3, out = new Float32Array(d.length), acc = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) {
    acc[c] = (acc[c] + d[3 * i + c]) & 0xffff;
    out[3 * i + c] = lo[c] + acc[c] * sc[c];
  }
  return out;
}

// ------------------------------------------------------------------ carrosserie

function bodyMaterial(P, U, mirror) {
  const mat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff, vertexColors: true, metalness: P.metal, roughness: P.rough,
    clearcoat: P.clearcoat, clearcoatRoughness: P.clearcoatRough, envMapIntensity: P.envBody,
    transparent: mirror, depthWrite: !mirror,
  });
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, { rimColor: U.rimColor, rimGain: U.rimGain, rimPow: U.rimPow, hotGlow: U.hotGlow,
                                 reflA: { value: mirror ? P.reflection : 1 }, ground: { value: P.ground ?? 0 } });
    sh.vertexShader = "attribute float hot; varying float vHot; varying float vWY;\n" + sh.vertexShader.replace(
      "#include <begin_vertex>", "#include <begin_vertex>\n vHot = hot; vWY = (modelMatrix * vec4(transformed, 1.0)).y;");
    sh.fragmentShader = "uniform vec3 rimColor; uniform float rimGain, rimPow, hotGlow, reflA, ground; varying float vHot; varying float vWY;\n"
      + sh.fragmentShader.replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>
        float fr = pow(1.0 - clamp(abs(dot(normal, normalize(vViewPosition))), 0.0, 1.0), rimPow);
        totalEmissiveRadiance += rimColor * rimGain * fr + vColor.rgb * vHot * hotGlow;`)
      .replace("#include <dithering_fragment>", mirror
        ? "#include <dithering_fragment>\n gl_FragColor.a = reflA * exp(-(ground - vWY) * 3.0);" : "#include <dithering_fragment>");
  };
  return mat;
}

function buildBody(P, H, sec, group) {
  const pos = positions(sec.bpos, H.bodyLo, H.bodyScale);
  const d = u16(sec.bidx), idx = new Uint16Array(d.length);
  let a = 0;
  for (let i = 0; i < d.length; i++) idx[i] = a = (a + d[i]) & 0xffff;
  const cp = new Float32Array(H.verts), [c0, c1] = H.cpRange;
  for (let i = 0; i < H.verts; i++) cp[i] = c0 + (sec.bcp[i] / 255) * (c1 - c0);
  let g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("cp", new THREE.BufferAttribute(cp, 1));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g = toCreasedNormals(g, P.crease * Math.PI / 180);

  // deux jeux de couleurs : « vitesse » (carte de pression discrète des WebP) et « pression » (échelle complète)
  const n = g.attributes.position.count, cpv = g.attributes.cp.array;
  const colS = new Float32Array(3 * n), hotS = new Float32Array(n), colP = new Float32Array(3 * n), hotP = new Float32Array(n).fill(1);
  const c = new THREE.Color(), base = new THREE.Color(P.color), cool = new THREE.Color(P.cpCold), hue = new THREE.Color();
  const stops = P.cpStops.map(([p, h]) => [p, new THREE.Color(h)]);
  for (let i = 0; i < n; i++) {
    const p = cpv[i];
    if (p > P.cpFrom) {
      const t = Math.min((p - P.cpFrom) / P.cpFade, 1);
      let k = 1;
      while (k < stops.length - 1 && p > stops[k][0]) k++;
      const [p0, h0] = stops[k - 1], [p1, h1] = stops[k];
      hue.copy(h0).lerp(h1, Math.min(Math.max((p - p0) / (p1 - p0), 0), 1));
      const w = t * t * (3 - 2 * t);
      c.copy(base).lerp(hue, P.cpTint * w); hotS[i] = w * (0.6 + 0.4 * Math.min(p, 1));
    } else {
      c.copy(base).lerp(cool, P.cpTintCold * Math.min(Math.max(-p, 0) / 1.5, 1));
    }
    c.toArray(colS, 3 * i);
    ramp((p + 1.2) / 2.2, c).toArray(colP, 3 * i);        // Cp −1,2 (bleu, dépression) → 1 (rouge, point d'arrêt)
  }
  g.setAttribute("color", new THREE.BufferAttribute(colS.slice(), 3));
  g.setAttribute("hot", new THREE.BufferAttribute(hotS.slice(), 1));
  g.computeBoundingSphere();

  const U = { rimColor: { value: new THREE.Color(P.rimColor) }, rimGain: { value: P.rimGain }, rimPow: { value: P.rimPow },
              hotGlow: { value: P.cpGlow } };
  const mat = bodyMaterial(P, U, false), body = new THREE.Mesh(g, mat);
  group.add(body);
  const mats = [mat];
  if (P.ground !== null) {                    // reflet au sol, sol sombre, ombre de contact
    const rm = bodyMaterial(P, U, true), refl = new THREE.Mesh(g, rm);
    refl.scale.y = -1; refl.position.y = 2 * P.ground; refl.renderOrder = -1;
    group.add(refl, ...ground(P));
    mats.push(rm);
  }
  const pa = g.attributes.position.array, points = [];
  for (let i = 0; i < pa.length; i += 3 * 30) points.push(new THREE.Vector3(pa[i], pa[i + 1], pa[i + 2]));
  return {
    points,                                   // échantillon de la carrosserie : sert au cadrage
    setMode(m) {                              // 0 : vitesse, 1 : pression
      g.attributes.color.array.set(m ? colP : colS); g.attributes.color.needsUpdate = true;
      g.attributes.hot.array.set(m ? hotP : hotS); g.attributes.hot.needsUpdate = true;
      U.hotGlow.value = m ? 0.42 : P.cpGlow;
      U.rimGain.value = m ? P.rimGain * 0.5 : P.rimGain;
      for (const x of mats) {
        x.metalness = m ? 0.05 : P.metal; x.roughness = m ? 0.55 : P.rough;
        x.clearcoat = m ? 0.3 : P.clearcoat; x.envMapIntensity = m ? 0.6 : P.envBody;
      }
    },
  };
}

function ground(P) {
  const fl = new THREE.Mesh(new THREE.CircleGeometry(30, 96), new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: { c: { value: new THREE.Color(P.floor) }, r: { value: P.floorRadius } },
    vertexShader: "varying vec2 p; void main(){ p = position.xy; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }",
    fragmentShader: "uniform vec3 c; uniform float r; varying vec2 p; void main(){ float a = exp(-dot(p,p)/(r*r)); gl_FragColor = vec4(c, a * 0.85); }",
  }));
  fl.rotation.x = -Math.PI / 2; fl.position.set(1.6, P.ground - 0.001, 0);
  const sh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, uniforms: { a: { value: P.shadow } },
    vertexShader: "varying vec2 p; void main(){ p = position.xy * 2.; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }",
    fragmentShader: "uniform float a; varying vec2 p; void main(){ float d = dot(p,p); gl_FragColor = vec4(0.,0.,0., a*exp(-3.*d)); }",
  }));
  sh.rotation.x = -Math.PI / 2; sh.scale.set(5.6, 2.6, 1); sh.position.set(1.59, P.ground + 0.001, 0);
  return [fl, sh];
}

// ------------------------------------------------------------------ lignes et comètes

// Un segment = une instance (quad en pixels écran). Le segment i relie les points i et i+1 ; s'il enjambe
// deux lignes (le point i+1 commence une ligne : phase + 10), il est réduit à rien.
const LINE_VS = /* glsl */`
attribute vec3 pA, pB;
attribute vec4 aA, aB;            // temps de transit (m), niveau de vitesse 0-1, fondu 0-1, phase (+10 : début de ligne)
uniform vec2 resolution;
uniform float width;
varying float vThin;
varying float vTau, vLev, vVis, vSide, vPhase;
void main() {
  vec4 a = modelViewMatrix * vec4(pA, 1.0), b = modelViewMatrix * vec4(pB, 1.0);
  float nearZ = -0.5 * projectionMatrix[3][2] / projectionMatrix[2][2];
  if (a.z > nearZ && b.z > nearZ || aB.w >= 10.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  if (a.z > nearZ) a.xyz = mix(b.xyz, a.xyz, (nearZ - b.z) / (a.z - b.z));
  if (b.z > nearZ) b.xyz = mix(a.xyz, b.xyz, (nearZ - a.z) / (b.z - a.z));
  vec4 ca = projectionMatrix * a, cb = projectionMatrix * b;
  vec2 sa = ca.xy / ca.w * resolution, sb = cb.xy / cb.w * resolution;
  vec2 dir = sb - sa;
  dir = length(dir) < 1e-4 ? vec2(1.0, 0.0) : normalize(dir);
  vec2 nrm = vec2(-dir.y, dir.x);
  bool end = position.x > 0.5;
  vec4 c = end ? cb : ca;
  float w = max(width, 1.25);
  vThin = width / w;
  vec2 off = (nrm * position.y + dir * (end ? 0.5 : -0.5)) * 0.5 * w;   // pixels ; resolution est la demi-taille : NDC = px / resolution
  c.xy += off / resolution * c.w;
  gl_Position = c;
  vec4 at = end ? aB : aA;
  vTau = at.x; vLev = at.y; vVis = at.z; vSide = position.y; vPhase = mod(aA.w, 10.0);
}`;

const LINE_FS = /* glsl */`
uniform int layer;                // 0 : trait de base, 1 : comète, 2 : halo
uniform float time, lam, tail, gain, white, mode;
uniform vec3 ramp[8];
varying float vTau, vLev, vVis, vSide, vPhase, vThin;
vec3 rampc(float x) {
  x = clamp(x, 0.0, 1.0) * 7.0;
  int i = int(min(floor(x), 6.0));
  return mix(ramp[i], ramp[i + 1], x - float(i));
}
void main() {
  vec3 hue = (mode < 0.5 ? rampc(vLev) : vec3(0.42, 0.5, 0.62)) * vVis;
  float edge = (1.0 - smoothstep(0.55, 1.0, abs(vSide)) * step(0.99, vThin)) * vThin;
  float g = mode < 0.5 ? gain : 0.22 * gain;     // pression : comètes discrètes, la carrosserie se lit
  if (layer == 0) {
    gl_FragColor = vec4(hue * 0.25, 0.6 * edge);
  } else {
    float f = fract(time - vTau / lam + vPhase);           // distance derrière la tête, en périodes
    float head = min(f / 0.012, 1.0);
    if (layer == 1) {
      float a = head * exp(-f / tail) * g;
      float w = white * exp(-f / (0.25 * tail)) * (1.0 - mode);
      gl_FragColor = vec4((hue * (1.0 - w) + w * vVis) * a * edge, 1.0);
    } else {
      float a = head * exp(-f / (0.3 * tail)) * g * 0.32 * exp(-3.0 * vSide * vSide);
      gl_FragColor = vec4((hue + 0.15 * vVis) * a, 1.0);
    }
  }
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

function buildLines(P, H, sec, group, uniforms) {
  const np = H.points, pos = positions(sec.lpos, H.lineLo, H.lineScale);
  const offs = new Uint32Array(sec.loff.buffer, sec.loff.byteOffset, H.lines + 1);
  const dt = u16(sec.ltau), aux = new Float32Array(4 * np);
  for (let l = 0; l < H.lines; l++) {
    const ph = (l * 0.618034) % 1;           // décalage par ligne : comètes jamais alignées
    let tau = 0;
    for (let i = offs[l]; i < offs[l + 1]; i++) {
      tau += dt[i] * H.tauStep;
      aux[4 * i] = tau; aux[4 * i + 1] = sec.llev[i] / 255; aux[4 * i + 2] = sec.lvis[i] / 255;
      aux[4 * i + 3] = ph + (i === offs[l] ? 10 : 0);
    }
  }
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0], 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  const ip = new THREE.InstancedInterleavedBuffer(pos, 3, 1), ia = new THREE.InstancedInterleavedBuffer(aux, 4, 1);
  g.setAttribute("pA", new THREE.InterleavedBufferAttribute(ip, 3, 0));
  g.setAttribute("pB", new THREE.InterleavedBufferAttribute(ip, 3, 3));
  g.setAttribute("aA", new THREE.InterleavedBufferAttribute(ia, 4, 0));
  g.setAttribute("aB", new THREE.InterleavedBufferAttribute(ia, 4, 4));
  g.instanceCount = np - 1;
  const layers = [[0, 0.8, THREE.NormalBlending], [1, 1.6, "max"], [2, 9, THREE.AdditiveBlending]].map(([layer, w, blend], k) => {
    const m = new THREE.ShaderMaterial({
      vertexShader: LINE_VS, fragmentShader: LINE_FS, transparent: true, depthWrite: false,
      uniforms: { ...uniforms, layer: { value: layer }, width: { value: w }, lam: { value: P.lam }, gain: { value: P.cometGain },
                  tail: { value: P.cometTail }, white: { value: P.cometWhite } },
    });
    if (blend === "max") { m.blending = THREE.CustomBlending; m.blendEquation = THREE.MaxEquation; } else m.blending = blend;
    const mesh = new THREE.Mesh(g, m);
    mesh.frustumCulled = false; mesh.renderOrder = 2 + k;
    mesh.userData.baseWidth = w;
    group.add(mesh);
    return mesh;
  });
  return {
    layers,
    setFraction(fr) { g.instanceCount = Math.max(1, offs[Math.max(1, Math.round(fr * H.lines))] - 1); },
  };
}

// ------------------------------------------------------------------ pièces

const lineUniforms = {
  time: { value: 0 }, mode: { value: 0 }, resolution: { value: new THREE.Vector2(1, 1) },
  ramp: { value: RAMP.map((c) => c.clone()) },
};

async function loadPiece(name, onProgress) {
  if (cache[name]) return cache[name];
  const P = PIECES[name];
  cache[name] = (async () => {
    download.progress = (n, f) => n === name && onProgress?.(f);
    const [H, sec] = parse(await download(name));
    const group = new THREE.Group();
    group.visible = false;
    const body = buildBody(P, H, sec, group);
    const lines = buildLines(P, H, sec, group, lineUniforms);
    for (const k of ["key", "rim", "under"]) if (P[k]) {
      const L = new THREE.DirectionalLight(k === "rim" ? 0x9fc4ff : k === "under" ? 0xdfe8ff : 0xffffff, P[k][0]);
      L.position.set(...P[k][1]);
      group.add(L);
    }
    scene.add(group);
    renderer.compile(scene, camera);
    return { P, H, group, body, lines };
  })();
  return cache[name];
}

let current = null;
// Portrait (téléphone) : la carrosserie, centrée, occupe 92 % de la largeur (marge pour la rotation lente) ;
// on ajuste la distance et le point visé jusqu'à ce que la boîte de la carrosserie projetée le soit.
// Paysage : cadrage par le rayon de l'objet.
function frame(piece) {
  const P = piece.P;
  const t = new THREE.Vector3(...P.target), az = P.az * Math.PI / 180, el = P.el * Math.PI / 180;
  camera.fov = P.fov; camera.near = P.radius / 50; camera.far = P.radius * 200;
  camera.updateProjectionMatrix();
  const vf = P.fov * Math.PI / 360, hf = Math.atan(Math.tan(vf) * camera.aspect);
  let d = P.radius / Math.tan(Math.min(vf * 1.25, hf)) / P.fill;
  const put = () => {
    camera.position.set(t.x + d * Math.cos(el) * Math.cos(az), t.y + d * Math.sin(el), t.z + d * Math.cos(el) * Math.sin(az));
    camera.lookAt(t); camera.updateMatrixWorld();
  };
  put();
  if (camera.aspect < 1) {
    const v = new THREE.Vector3(), right = new THREE.Vector3(), up = new THREE.Vector3();
    for (let i = 0; i < 12; i++) {
      put();
      const [x0, x1, y0, y1] = extent(piece);
      const c = v.copy(t).project(camera);
      right.setFromMatrixColumn(camera.matrixWorld, 0); up.setFromMatrixColumn(camera.matrixWorld, 1);
      // 1 / éléments de la matrice de projection : tangente par unité d'écran (la vue décalée comprise)
      t.addScaledVector(right, ((x0 + x1) / 2 - c.x) * d / camera.projectionMatrix.elements[0])
       .addScaledVector(up, ((y0 + y1) / 2 - c.y) * d / camera.projectionMatrix.elements[5]);
      d *= (x1 - x0) / 2 / 0.92;
    }
    put();
  }
  controls.target.copy(t);
  controls.minDistance = P.radius * 0.35; controls.maxDistance = d * 3;
  controls.maxPolarAngle = P.ground !== null ? Math.PI / 2 - 0.03 : Math.PI;
  controls.update();
}

// boîte de la carrosserie dans l'écran (coordonnées −1 à 1), pour le cadrage et pour la vérification
function extent(piece) {
  const v = new THREE.Vector3();
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const p of piece.body.points) {
    v.copy(p).project(camera);
    x0 = Math.min(x0, v.x); x1 = Math.max(x1, v.x); y0 = Math.min(y0, v.y); y1 = Math.max(y1, v.y);
  }
  return [x0, x1, y0, y1];
}
window.cfdExtent = () => (current ? extent(current) : null);

async function show(name) {
  state.piece = name;
  document.body.dataset.piece = name;
  for (const b of document.querySelectorAll("[data-show]")) b.setAttribute("aria-pressed", b.dataset.show === name);
  const ld = $("#loading");
  ld.hidden = false;
  const piece = await loadPiece(name, (f) => ld.style.setProperty("--p", f));
  if (state.piece !== name) return;
  ld.hidden = true;
  if (current) current.group.visible = false;
  current = piece;
  piece.group.visible = true;
  piece.body.setMode(state.mode);
  piece.lines.setFraction(fracs[name]);
  count.value = Math.round(fracs[name] * 100);
  $("#count-out").textContent = Math.round(fracs[name] * piece.H.lines);
  frame(piece);
  shownAt = performance.now();
  controls.autoRotate = !state.paused && !userMoved;
  dirty = true;
}

// ------------------------------------------------------------------ interface

let userMoved = false, dirty = true;
function hideHint() { userMoved = true; $("#hint").classList.add("gone"); }

// l'adresse suit le choix (sans empiler l'historique) : on peut partager le lien de l'avion
for (const b of document.querySelectorAll("[data-show]")) b.addEventListener("click", () => {
  show(b.dataset.show);
  history.replaceState(null, "", b.dataset.show === "plane" ? "#avion" : location.pathname + location.search);
});
addEventListener("hashchange", () => show(fromHash()));

const speed = $("#speed"), count = $("#count");
const fmt = (x) => "×" + x.toFixed(1).replace(".", ",");
speed.addEventListener("input", () => { state.speed = +speed.value; $("#speed-out").textContent = fmt(state.speed); });
count.addEventListener("input", () => {
  fracs[state.piece] = +count.value / 100;
  $("#count-out").textContent = Math.round(fracs[state.piece] * (current?.H.lines ?? 0));
  current?.lines.setFraction(fracs[state.piece]); dirty = true;
});

$("#mode").addEventListener("click", () => {
  state.mode = 1 - state.mode;
  document.body.dataset.mode = state.mode ? "pressure" : "speed";
  $("#mode").setAttribute("aria-pressed", !!state.mode);
  lineUniforms.mode.value = state.mode;
  current?.body.setMode(state.mode);
  for (const k in cache) cache[k].then((p) => p.body.setMode(state.mode));
  dirty = true;
});

function setPaused(p) {
  state.paused = p;
  const b = $("#pause");
  b.setAttribute("aria-pressed", p);
  b.setAttribute("aria-label", p ? "Lecture" : "Pause");
  controls.autoRotate = !p && !userMoved;
}
$("#pause").addEventListener("click", () => setPaused(!state.paused));
addEventListener("keydown", (e) => { if (e.code === "Space" && e.target === document.body) { e.preventDefault(); setPaused(!state.paused); } });

// l'objet est centré dans l'espace libre entre la barre du haut et le panneau du bas (décalage de la vue)
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const top = $(".top").getBoundingClientRect().bottom, bottom = $("#panel").offsetHeight;
  document.documentElement.style.setProperty("--panel-h", bottom + "px");
  const s = Math.max(0, (bottom - top) / 2);
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  if (s > 1) camera.setViewOffset(w, h + 2 * s, 0, 2 * s, w, h); else camera.clearViewOffset();
  camera.updateProjectionMatrix();
  lineUniforms.resolution.value.set(w * pixelRatio / 2, h * pixelRatio / 2);
  for (const k in cache) cache[k].then((p) => p.lines.layers.forEach((m) => { m.material.uniforms.width.value = m.userData.baseWidth * pixelRatio; }));
  dirty = true;
}
const ro = new ResizeObserver(() => { resize(); if (current && !userMoved) frame(current); });
ro.observe(canvas); ro.observe($("#panel"));
controls.addEventListener("change", () => { dirty = true; });

// ------------------------------------------------------------------ boucle

// mesure des images par seconde (window.cfdStats, lue par la vérification) et résolution adaptative
const stats = (window.cfdStats = { fps: 0, frames: 0, pixelRatio });
let last = performance.now(), acc = 0, accN = 0, slow = 0, shownAt = performance.now();
const minRatio = Math.min(devicePixelRatio || 1, 1.25);

// temps de rendu d'une image, indépendant du rythme d'affichage : n rendus enchaînés, synchronisés sur le GPU
window.cfdBench = (n = 120) => {
  const gl = renderer.getContext(), px = new Uint8Array(4), t0 = performance.now();
  for (let i = 0; i < n; i++) {
    lineUniforms.time.value += 0.01; controls.update(); renderer.render(scene, camera);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  }
  return { msPerFrame: (performance.now() - t0) / n, pixelRatio, size: [renderer.domElement.width, renderer.domElement.height] };
};
function loop(now) {
  requestAnimationFrame(loop);
  const dt = Math.min((now - last) / 1000, 0.1);
  last = now;
  if (!state.paused && current) { state.t += dt * current.P.rate * state.speed; dirty = true; }
  const moving = controls.update();
  if (!dirty && !moving) return;
  dirty = false;
  lineUniforms.time.value = state.t;
  renderer.render(scene, camera);
  stats.frames++;
  acc += dt; accN++;
  if (acc >= 1) {
    stats.fps = accN / acc;
    const warm = now - shownAt > 3000;
    if (warm && stats.fps < 40 && !state.paused && ++slow >= 2 && pixelRatio > minRatio) {   // 2 s sous 40 images/s : on allège
      pixelRatio = Math.max(minRatio, pixelRatio * 0.8); stats.pixelRatio = pixelRatio; slow = 0; resize();
    } else if (stats.fps >= 40) slow = 0;
    acc = 0; accN = 0;
  }
}

const touch = matchMedia("(pointer: coarse)").matches || navigator.maxTouchPoints > 0 || innerWidth < 640;   // fenêtre étroite : phrase courte aussi
$("#hint").textContent = touch ? "Glisser pour tourner · pincer pour zoomer" : "Glisser pour tourner · molette pour zoomer · clic droit pour déplacer";
resize();
setPaused(state.paused);
show(first).then(() => {
  requestAnimationFrame(loop);
  const idle = window.requestIdleCallback || ((f) => setTimeout(f, 1500));
  idle(() => loadPiece(first === "car" ? "plane" : "car"));   // l'autre pièce se charge en fond : le passage est immédiat
}).catch((e) => { $("#loading").textContent = "Impossible de charger les données."; console.error(e); });
