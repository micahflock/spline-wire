// The demo drawn live in 3D (three.js): the chain's real shape and the subject, as small meshes (export_web.py).
import * as THREE from "./three.module.min.js";
import { el, phoneOverlay, state } from "./motion.js";

const LENS = 2 * Math.atan(18 / 85) * 180 / Math.PI, RAD = Math.PI / 180;

/** Wood grain, painted once: long streaks between two colours. */
function grain(colour) {
  const c = document.createElement("canvas"), g = c.getContext("2d");
  c.width = 1024; c.height = 512;
  const base = new THREE.Color(...colour), dark = base.clone().multiplyScalar(0.2);
  g.fillStyle = `#${base.getHexString()}`;
  g.fillRect(0, 0, 1024, 512);
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  g.strokeStyle = `#${dark.getHexString()}`;
  for (let i = 0; i < 520; i++) {
    const y = rnd() * 512, a = rnd() * 7, x0 = rnd() * 1000 - 200;
    g.globalAlpha = 0.05 + rnd() * 0.2;
    g.lineWidth = 0.6 + rnd() * 3.4;
    g.beginPath();
    for (let x = x0; x < x0 + 300 + rnd() * 700; x += 24) g.lineTo(x, y + Math.sin(x / 120 + a) * 5 + Math.sin(x / 47 + a * 3) * 1.6);
    g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.MirroredRepeatWrapping;
  t.anisotropy = 4;
  return t;
}

/** A soft dark patch under a thing, in place of the light it keeps off the table. */
function contact(draw, size, blur) {
  const c = document.createElement("canvas"), g = c.getContext("2d");
  c.width = c.height = 256;
  g.filter = `blur(${blur}px)`;
  g.fillStyle = "#000";
  g.translate(128, 128); g.scale(256 / size, -256 / size);
  draw(g);
  const t = new THREE.CanvasTexture(c);
  return new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshBasicMaterial({ map: t, transparent: true, depthWrite: false }));
}

export async function live3d(box, s, bin) {
  const canvas = document.createElement("canvas");
  box.replaceChildren(canvas);
  const r = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "low-power" });
  r.shadowMap.enabled = true;
  r.shadowMap.type = THREE.VSMShadowMap;
  r.toneMapping = THREE.NeutralToneMapping;
  r.toneMappingExposure = 0.96;
  const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(LENS, 16 / 9, 20, 6000);
  scene.background = new THREE.Color("#dddbd6");
  // the room: a pale box with one bright window, for the reflections
  const room = new THREE.Scene(), wall = (w, h, x, y, z, v) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(v, v, v), side: THREE.DoubleSide }));
    m.position.set(x, y, z); m.lookAt(0, 0, 0); room.add(m);
  };
  room.background = new THREE.Color(0.62, 0.63, 0.65);
  wall(5, 5, -4, 3, 6, 5.5); wall(3, 5, 7, -2, 4, 1.6); wall(20, 20, 0, 0, -5, 0.5);
  const pm = new THREE.PMREMGenerator(r);
  scene.environment = pm.fromScene(room, 0.03).texture;
  scene.environmentIntensity = 0.62;
  const sun = new THREE.DirectionalLight(0xfff6ea, 1.9);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.radius = 9; sun.shadow.blurSamples = 14; sun.shadow.bias = -0.0006;
  Object.assign(sun.shadow.camera, { left: -230, right: 230, top: 230, bottom: -230, near: 100, far: 1600 });
  scene.add(sun, sun.target);
  // the meshes
  const subject = new THREE.Group(), kinds = { start: new THREE.Group(), link: new THREE.Group(), end: new THREE.Group() }, faded = [], chainMats = [];
  let part;
  for (const m of s.meshes) {
    const g = new THREE.BufferGeometry(), pos = new Float32Array(new Int16Array(bin, m.at, m.verts * 3)).map((v) => v * s.scale);
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(new Int8Array(bin, m.at + m.verts * 6, m.verts * 3), 3, true));
    g.setIndex(new THREE.BufferAttribute(new Uint16Array(bin, m.indices, m.index), 1));
    const mat = new THREE.MeshStandardMaterial({ color: new THREE.Color(...m.colour).multiplyScalar(m.name === "black" ? 2.2 : 1), roughness: m.rough, metalness: m.metal });
    if (m.wood) {
      const uv = new Float32Array(m.verts * 2);
      for (let i = 0; i < m.verts; i++) { uv[i * 2] = pos[i * 3] / 240; uv[i * 2 + 1] = (pos[i * 3 + 1] + pos[i * 3 + 2] * 1.4) / 170; }
      g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      mat.map = grain(m.colour);
      mat.color.set(0xffffff);
    }
    const mesh = new THREE.Mesh(g, mat);
    mesh.castShadow = mesh.receiveShadow = true;
    if (m.kind === "subject") { subject.add(mesh); faded.push(mat); } else if (m.kind === "part") part = mesh;
    else { kinds[m.kind].add(mesh); chainMats.push(mat); }
  }
  const n = s.pins.length, links = s.pins.map((_, j) => (j === 0 ? kinds.start : j === n - 1 ? kinds.end : kinds.link).clone());
  const chain = new THREE.Group(), under = links.map(() => contact((g) => { g.beginPath(); g.arc(0, 0, 5, 0, 7); g.arc(-8, 0, 4, 0, 7); g.fill(); }, 44, 13));
  chain.add(...links);
  scene.add(subject, chain, part, ...under);
  const table = new THREE.Mesh(new THREE.PlaneGeometry(9000, 9000), new THREE.MeshStandardMaterial({ color: "#dbd9d4", roughness: 0.95 }));
  table.receiveShadow = true;
  scene.add(table);
  const xs = s.outline.map((p) => p[0]), ys = s.outline.map((p) => p[1]), c0 = [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
  const patch = contact((g) => { g.beginPath(); for (const p of s.outline) g.lineTo(p[0] - c0[0], p[1] - c0[1]); g.fill(); }, 420, 9);
  patch.position.set(c0[0], c0[1], 0.1);
  scene.add(patch);
  if (s.hole) {                                     // no light gets in at the soundhole
    const dark = new THREE.Mesh(new THREE.CircleGeometry(s.hole[2] + 1, 48), new THREE.MeshBasicMaterial({ color: "#1d0f08" }));
    dark.position.set(...s.hole);
    dark.position.z = s.hole[3];
    subject.add(dark);
    faded.push(dark.material);
  }
  // the sketch: its paper with a 10 mm grid, the curve and its points
  const sq = document.createElement("canvas"), q = sq.getContext("2d");
  sq.width = sq.height = 512;
  q.fillStyle = "#f3f5f8"; q.fillRect(0, 0, 512, 512); q.strokeStyle = "#c3cad6";
  for (let i = 0; i <= 5; i++) { q.lineWidth = i % 5 ? 3 : 8; q.beginPath(); q.moveTo(i * 102.4, 0); q.lineTo(i * 102.4, 512); q.moveTo(0, i * 102.4); q.lineTo(512, i * 102.4); q.stroke(); }
  const gt = new THREE.CanvasTexture(sq);
  gt.colorSpace = THREE.SRGBColorSpace; gt.wrapS = gt.wrapT = THREE.RepeatWrapping; gt.repeat.set(80, 80); gt.anisotropy = 8;
  const paper = new THREE.Mesh(new THREE.PlaneGeometry(4000, 4000), new THREE.MeshBasicMaterial({ map: gt, transparent: true }));
  paper.position.z = 0.3;
  const blue = new THREE.MeshStandardMaterial({ color: "#2456f0", roughness: 0.4, transparent: true });
  const tube = (z) => new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(s.curve.map((p) => new THREE.Vector3(p[0], p[1], z))), 120, 1, 8), blue);
  const curve = tube(1.4), edge = tube(0), sketch = new THREE.Group();
  sketch.add(curve);
  for (const p of s.touch) { const d = new THREE.Mesh(new THREE.CylinderGeometry(2.3, 2.3, 2.2, 24), blue); d.rotation.x = Math.PI / 2; d.position.set(p[0], p[1], 1.4); sketch.add(d); }
  scene.add(paper, sketch, edge);
  const cad = new THREE.Color("#9db4ee"), orange = part.material.color.clone();

  const svg = el("svg", { viewBox: "0 0 160 90", "aria-hidden": "true" }, box), over = phoneOverlay(svg, s), v = new THREE.Vector3();
  const at = (p, z) => { v.set(p[0], p[1], z).project(cam); return [(v.x + 1) * 80, (1 - v.y) * 45]; };
  const size = () => {
    const w = box.clientWidth;
    if (!w) return;
    r.setPixelRatio(Math.min(devicePixelRatio, 2));
    r.setSize(w, Math.round(w * 9 / 16), false);
    cam.aspect = 16 / 9;
    cam.fov = 2 * Math.atan(Math.tan(LENS * RAD / 2) * 9 / 16) / RAD;
    cam.updateProjectionMatrix();
  };
  const watch = new ResizeObserver(size);
  watch.observe(box);
  size();
  const show = (mats, k) => mats.forEach((m) => { m.transparent = k < 1; m.opacity = k; });

  return {
    draw(t) {
      const st = state(s, t), a = st.tilt * RAD, dist = st.width * 85 / 36;
      cam.position.set(st.centre[0], st.centre[1] - Math.sin(a) * dist, 8 + Math.cos(a) * dist);
      cam.up.set(0, Math.cos(a), Math.sin(a));
      cam.lookAt(st.centre[0], st.centre[1], 8);
      cam.updateMatrixWorld();
      sun.target.position.set(st.centre[0], st.centre[1], 0);
      sun.position.set(st.centre[0] - 430, st.centre[1] + 250, 620);
      const chainOn = st.late ? st.out : 1 - st.sketch, body = st.late ? st.fit : 1;
      links.forEach((l, j) => {
        const p = st.pins[j], b = st.pins[Math.min(j + 1, n - 1)], c = st.pins[Math.min(j, n - 2)];
        l.position.set(p[0], p[1], st.z);
        l.rotation.z = Math.atan2(b[1] - c[1], b[0] - c[0]) - Math.PI;
        under[j].position.set(p[0], p[1], 0.2);
        under[j].rotation.z = l.rotation.z;
        under[j].material.opacity = 0.34 * chainOn * (1 - st.z / 26);
      });
      chain.visible = chainOn > 0; show(chainMats, chainOn);
      subject.visible = patch.visible = body > 0; show(faded, body); patch.material.opacity = 0.5 * body;
      const paperOn = st.late ? 1 - st.fit : st.sketch;
      paper.visible = sketch.visible = paperOn > 0; paper.material.opacity = blue.opacity = paperOn;
      const h = Math.max(st.up, 1e-3);
      part.visible = st.late && st.up > 0.01 && st.out < 1;
      edge.visible = part.visible && paperOn > 0;
      part.scale.z = h; edge.position.z = s.height * h;
      part.material.color.copy(cad).lerp(orange, st.fit);
      show([part.material], 1 - st.out);
      r.render(scene, cam);
      over(st, at);
    },
    info: () => r.info.render,
    stop() { watch.disconnect(); r.dispose(); pm.dispose(); },
  };
}
