// The demo live in 3D (three.js): the chain's real links and four things, posed as motion.ts says and drawn on the
// visitor's own device. Loaded after the page, with the thing it starts on; the others come one at a time (hero.ts).
//
// A picture is one view of a thing (Layer: the chain on it, the sketch, the part on it…) or one turning into another:
// then the first is drawn aside and laid over the second. scenes/ is made by experiments/demo_video/export_web.py.

import * as THREE from "three";
import { SLOW_MS, T, layers, moment, type Layer, type MeshEntry, type Moment, type Scene, type View } from "./motion";
import { phoneOverlay } from "./overlay";
import banister from "./scenes/banister.json";
import chainTable from "./scenes/chain.json";
import dashboard from "./scenes/dashboard.json";
import molding from "./scenes/molding.json";
import ukulele from "./scenes/ukulele.json";

const CHAIN = { meshes: chainTable.meshes as MeshEntry[], url: new URL("./scenes/chain.mesh", import.meta.url) };
export type LiveKey = "ukulele" | "dashboard" | "banister" | "molding";
export const SCENES: Record<LiveKey, { scene: Scene; url: URL }> = {
  ukulele: { scene: ukulele as unknown as Scene, url: new URL("./scenes/ukulele.mesh", import.meta.url) },
  dashboard: { scene: dashboard as unknown as Scene, url: new URL("./scenes/dashboard.mesh", import.meta.url) },
  banister: { scene: banister as unknown as Scene, url: new URL("./scenes/banister.mesh", import.meta.url) },
  molding: { scene: molding as unknown as Scene, url: new URL("./scenes/molding.mesh", import.meta.url) },
};

// An 85 mm lens on a 36 mm sensor; three.js asks for the angle up and down, of a 16:9 picture.
const RAD = Math.PI / 180, FAR = 85 / 36, UP_DOWN = 2 * Math.atan(18 / 85 * 9 / 16) / RAD;

/** A NAME.mesh, unpacked. */
async function read(url: URL): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok || !r.body) throw new Error(`${url.pathname}: ${r.status}`);
  return new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

function geometry(m: MeshEntry, bin: ArrayBuffer): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(new Int16Array(bin, m.at, m.verts * 3)).map((v) => v * m.scale), 3));
  g.setAttribute("normal", new THREE.BufferAttribute(new Int8Array(bin, m.at + m.verts * 6, m.verts * 3), 3, true));
  g.setIndex(new THREE.BufferAttribute(new Uint16Array(bin, m.indices, m.index), 1));
  return g;
}

/** Wood, worked out in the shader from where a point is in the piece: growth rings round a pith for solid timber, long
 * streaks for a sheet. */
const GRAIN = `
varying vec3 vWood;
uniform vec3 uLight, uDark;
uniform float uRing;
float hash3(vec3 p) { p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float noise3(vec3 p) {
  vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3(1,0,0)), f.x), mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
    mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x), mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float grain(vec3 p) {
  if (uRing > 0.) {
    vec2 q = p.xy - vec2(-35., 75.);
    float r = length(q) / uRing + 1.6 * noise3(vec3(q * .018, p.z * .0016)) + .35 * noise3(vec3(q * .09, p.z * .006));
    float soft = clamp(fwidth(r) * 1.6, 0., 1.), w = fract(r);
    float ring = mix(smoothstep(0., .8, w) * (1. - smoothstep(.86, 1., w)), .42, soft);
    return .62 * ring + .3 * noise3(vec3(q * .9, p.z * .02));
  }
  vec3 s = vec3(p.x * .012, p.y * .16, p.z * .16) + 40.;
  float a = noise3(s) * .55 + noise3(s * vec3(1.7, 2.6, 2.6)) * .3 + noise3(s * vec3(3., 7., 7.)) * .15;
  return smoothstep(.3, .72, a);
}
`;

function material(m: MeshEntry): THREE.MeshStandardMaterial {
  // The chain's black is lifted: at its real 1% it reads as a hole.
  const mat = new THREE.MeshStandardMaterial({ color: new THREE.Color(...(m.colour as [number, number, number])).multiplyScalar(m.name === "black" ? 2.2 : 1), roughness: m.rough, metalness: m.metal });
  if (m.light && m.dark) {
    mat.color.set(0xffffff);
    const uniforms = { uLight: { value: new THREE.Color(...(m.light as [number, number, number])) }, uDark: { value: new THREE.Color(...(m.dark as [number, number, number])) }, uRing: { value: m.ring ?? 0 } };
    mat.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, uniforms);
      s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vWood;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvWood = position;");
      s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>\n${GRAIN}`)
        .replace("#include <map_fragment>", "diffuseColor.rgb = mix(uLight, uDark, grain(vWood));");
    };
    mat.customProgramCacheKey = () => "wood";
  }
  return mat;
}

function solid(m: MeshEntry, bin: ArrayBuffer): THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial> {
  const o = new THREE.Mesh(geometry(m, bin), material(m));
  o.castShadow = o.receiveShadow = true;
  return o;
}

/** A canvas, drawn on, as a picture for a surface. */
function picture(size: number, draw: (g: CanvasRenderingContext2D) => void): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  draw(c.getContext("2d")!);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** A soft dark patch under a thing, in place of the light it keeps off the table. */
function contact(size: number, blur: number, draw: (g: CanvasRenderingContext2D) => void): THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial> {
  const map = picture(256, (g) => {
    // Safari has no canvas filter: a shape off the canvas, and only its shadow on it.
    g.shadowBlur = blur * 2;
    g.shadowColor = "#000";
    g.shadowOffsetX = 1024;
    g.translate(128 - 1024, 128);
    g.scale(256 / size, -256 / size);
    draw(g);
    g.fill();
  });
  return new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false }));
}

/** The room the shiny things reflect: a pale box with one bright window. */
function room(r: THREE.WebGLRenderer): THREE.Texture {
  const s = new THREE.Scene(), pm = new THREE.PMREMGenerator(r);
  s.background = new THREE.Color(0.62, 0.63, 0.65);
  for (const [w, h, x, y, z, v] of [[5, 5, -4, 3, 6, 5.5], [3, 5, 7, -2, 4, 1.6], [20, 20, 0, 0, -5, 0.5]] as const) {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(v, v, v), side: THREE.DoubleSide }));
    m.position.set(x, y, z);
    m.lookAt(0, 0, 0);
    s.add(m);
  }
  const t = pm.fromScene(s, 0.03).texture;
  pm.dispose();
  return t;
}

/** The sketch's paper, a 10 mm grid. */
function sketchPaper(): THREE.Mesh {
  const map = picture(512, (g) => {
    g.fillStyle = "#f3f5f8";
    g.fillRect(0, 0, 512, 512);
    g.strokeStyle = "#c3cad6";
    for (let i = 0; i <= 5; i++) {
      g.lineWidth = i % 5 ? 3 : 8;
      g.beginPath();
      g.moveTo(i * 102.4, 0);
      g.lineTo(i * 102.4, 512);
      g.moveTo(0, i * 102.4);
      g.lineTo(512, i * 102.4);
      g.stroke();
    }
  });
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(80, 80);
  map.anisotropy = 8;
  return new THREE.Mesh(new THREE.PlaneGeometry(4000, 4000), new THREE.MeshBasicMaterial({ map }));
}

/** One thing's own objects. */
interface Props { scene: Scene; thing: THREE.Group; part: ReturnType<typeof solid>; sketch: THREE.Group; edge: THREE.Mesh }

const PRINTED = new THREE.Color(), CAD = new THREE.Color("#9db4ee");
/** What each view shows. */
const SHOWS: Record<View, { thing: boolean; chain: boolean; paper: boolean; part: boolean }> = {
  real: { thing: true, chain: true, paper: false, part: false }, bare: { thing: false, chain: true, paper: false, part: false },
  sketch: { thing: false, chain: false, paper: true, part: false }, cad: { thing: false, chain: false, paper: true, part: true },
  fit: { thing: true, chain: false, paper: false, part: true },
};

export class Live {
  private readonly r: THREE.WebGLRenderer;
  private readonly world = new THREE.Scene();
  private readonly cam = new THREE.PerspectiveCamera(UP_DOWN, 16 / 9, 20, 6000);
  private readonly sun = new THREE.DirectionalLight(0xfff6ea, 1.9);
  private readonly props = new Map<LiveKey, Props>();
  private readonly loading = new Map<LiveKey, Promise<void>>();
  private readonly table = new THREE.Mesh(new THREE.PlaneGeometry(9000, 9000), new THREE.MeshStandardMaterial({ color: "#dbd9d4", roughness: 0.95 }));
  private readonly paper = sketchPaper();
  private readonly links: THREE.Object3D[] = [];
  private readonly under: ReturnType<typeof contact>[] = [];
  private readonly blue = new THREE.MeshStandardMaterial({ color: "#2456f0", roughness: 0.4 });
  // The picture turning into another, drawn aside, and the sheet it is laid over that on.
  private readonly aside = new THREE.WebGLRenderTarget(16, 9, { type: THREE.HalfFloatType, samples: 4 });
  private readonly sheet = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    uniforms: { map: { value: this.aside.texture }, k: { value: 1 } }, transparent: true, depthTest: false, depthWrite: false,
    vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }",
    fragmentShader: "uniform sampler2D map; uniform float k; varying vec2 vUv;\nvoid main() { gl_FragColor = vec4(texture2D(map, vUv).rgb, k);\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n}",
  }));
  private readonly over: ReturnType<typeof phoneOverlay>;
  private readonly watch: ResizeObserver;
  private sharp = 2;

  /** Throws where there is no WebGL 2. `lost`: the device took the graphics away. */
  private constructor(private readonly box: HTMLElement, lost: () => void) {
    const canvas = document.createElement("canvas");
    this.r = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "low-power" });
    canvas.addEventListener("webglcontextlost", lost);
    box.append(canvas);
    this.r.shadowMap.enabled = true;
    this.r.shadowMap.type = THREE.VSMShadowMap;
    this.r.toneMapping = THREE.NeutralToneMapping;
    this.r.toneMappingExposure = 0.96;
    this.world.background = new THREE.Color("#dddbd6");
    this.world.environment = room(this.r);
    this.world.environmentIntensity = 0.62;
    const s = this.sun.shadow;
    this.sun.castShadow = true;
    s.mapSize.set(2048, 2048);
    [s.radius, s.blurSamples, s.bias] = [9, 14, -0.0006];
    [s.camera.near, s.camera.far] = [100, 1600];
    this.table.receiveShadow = true;
    this.paper.position.z = 0.3;
    this.sheet.frustumCulled = false;
    this.world.add(this.sun, this.sun.target, this.table, this.paper);
    this.over = phoneOverlay(box);
    this.watch = new ResizeObserver(() => this.size());
    this.watch.observe(box);
    this.size();
  }

  /** The live demo in `box`, with the chain and its first thing ready to draw. Refuses a device that is too slow for it,
   * tried out of sight, unless `anyway`. */
  static async open(box: HTMLElement, first: LiveKey, lost: () => void, anyway = false): Promise<Live> {
    const bin = read(CHAIN.url), live = new Live(box, lost);
    try {
      live.addChain(await bin);
      await live.load(first);
      if (!anyway && await live.pace(first) > SLOW_MS && (!live.lighter() || await live.pace(first) > SLOW_MS)) throw new Error("too slow");
      return live;
    } catch (e) {
      live.stop();
      throw e;
    }
  }

  /** How long a picture takes now, ms: over a dozen of them, or a second. The first ones carry the set-up. */
  private async pace(key: LiveKey): Promise<number> {
    const next = () => new Promise<number>((r) => requestAnimationFrame(r));
    for (let i = 0; i < 2; i++) {
      await next();
      this.draw(key, key, 0);
    }
    const from = await next();
    for (let n = 1; ; n++) {
      this.draw(key, key, 0);
      const now = await next();
      if (n === 12 || now - from > 1000) return (now - from) / n;
    }
  }

  private addChain(bin: ArrayBuffer): void {
    const kinds: Record<string, THREE.Group> = { start: new THREE.Group(), link: new THREE.Group(), end: new THREE.Group() };
    for (const m of CHAIN.meshes) kinds[m.kind]!.add(solid(m, bin));
    const n = SCENES.ukulele.scene.pins.length;
    const shade = contact(44, 13, (g) => {
      g.beginPath();
      g.arc(0, 0, 5, 0, 7);
      g.arc(-8, 0, 4, 0, 7);
    });
    for (let j = 0; j < n; j++) {
      this.links.push(kinds[j === 0 ? "start" : j === n - 1 ? "end" : "link"]!.clone());
      this.under.push(shade.clone());
    }
    this.world.add(...this.links, ...this.under);
  }

  has(key: LiveKey): boolean {
    return this.props.has(key);
  }

  /** Get a thing ready to draw; again after a failure (a lost connection), it is tried anew. */
  load(key: LiveKey): Promise<void> {
    let p = this.loading.get(key);
    if (!p) this.loading.set(key, p = this.build(key).catch((e) => {
      this.loading.delete(key);
      throw e;
    }));
    return p;
  }

  private async build(key: LiveKey): Promise<void> {
    const { scene: s, url } = SCENES[key], bin = await read(url), thing = new THREE.Group(), sketch = new THREE.Group();
    let part!: Props["part"];
    for (const m of s.meshes) {
      const o = solid(m, bin);
      if (m.kind === "part") part = o;
      else thing.add(o);
    }
    if (s.hole) {                                     // no light gets in at a soundhole
      const dark = new THREE.Mesh(new THREE.CircleGeometry(s.hole[2]! + 1, 48), new THREE.MeshBasicMaterial({ color: "#1d0f08" }));
      dark.position.set(s.hole[0]!, s.hole[1]!, s.hole[3]!);
      thing.add(dark);
    }
    if (s.foot) {
      const x = s.foot.map((p) => p[0]), y = s.foot.map((p) => p[1]), cx = (Math.min(...x) + Math.max(...x)) / 2, cy = (Math.min(...y) + Math.max(...y)) / 2;
      const patch = contact(420, 9, (g) => {
        g.beginPath();
        for (const p of s.foot!) g.lineTo(p[0] - cx, p[1] - cy);
      });
      patch.position.set(cx, cy, 0.1);
      patch.material.opacity = 0.5;
      thing.add(patch);
    }
    const line = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(s.curve.map((p) => new THREE.Vector3(p[0], p[1], 0))), 120, 1, 8);
    const curve = new THREE.Mesh(line, this.blue), edge = new THREE.Mesh(line, this.blue);
    curve.position.z = 1.4;
    sketch.add(curve);
    for (const p of s.touch) {
      const dot = new THREE.Mesh(new THREE.CylinderGeometry(2.3, 2.3, 2.2, 24), this.blue);
      dot.rotation.x = Math.PI / 2;
      dot.position.set(p[0], p[1], 1.4);
      sketch.add(dot);
    }
    if (s.depth) {
      const ground = new THREE.Mesh(this.table.geometry, new THREE.MeshStandardMaterial({ color: s.ground ?? "#dbd9d4", roughness: 0.95 }));
      ground.position.z = s.depth;
      ground.receiveShadow = true;
      thing.add(ground);
    }
    const all = new THREE.Group();
    all.add(thing, part, sketch, edge);
    await this.r.compileAsync(all, this.cam, this.world);
    PRINTED.copy(part.material.color);
    for (const o of [thing, part, sketch, edge]) o.visible = false;
    this.world.add(all);
    this.props.set(key, { scene: s, thing, part, sketch, edge });
  }

  /** The picture at second t of a thing's shot, which ends turning into `next`'s. */
  draw(key: LiveKey, next: LiveKey, t: number): void {
    const a = SCENES[key].scene, { from, to, k } = layers(a, SCENES[next].scene, t);
    this.r.autoClear = true;
    if (to) {
      this.pose(from);
      this.r.setRenderTarget(this.aside);
      this.r.render(this.world, this.cam);
      this.r.setRenderTarget(null);
    }
    this.pose(to ?? from);
    this.r.render(this.world, this.cam);
    if (to) {
      this.sheet.material.uniforms["k"]!.value = 1 - k;
      this.r.autoClear = false;
      this.r.render(this.sheet, this.cam);
    }
    // The phone's part goes over the table's picture, whose camera it is until the sketch is there.
    const m = moment(a, t), v = new THREE.Vector3();
    if (t > T.slide && t < T.sketch) this.aim(a, m);
    this.over(a, m, (p, z) => {
      v.set(p[0], p[1], z).project(this.cam);
      return [(v.x + 1) * 80, (1 - v.y) * 45];
    });
  }

  /** From the chain's side, `tilt` off straight on; for a thing whose top is measured, the camera half a turn round. */
  private aim(s: Scene, m: Moment): void {
    const a = m.tilt * RAD, turn = new THREE.Matrix4().makeRotationY(m.yaw * RAD), c = new THREE.Vector3(m.centre[0], m.centre[1], 8);
    const back = new THREE.Vector3(0, -Math.sin(a), Math.cos(a)).applyMatrix4(turn), up = new THREE.Vector3(0, Math.cos(a), Math.sin(a)).applyMatrix4(turn);
    this.cam.position.copy(c).addScaledVector(back, m.width * FAR);
    this.cam.up.copy(up).multiplyScalar(s.over ? -1 : 1);
    this.cam.lookAt(c);
    this.cam.updateMatrixWorld();
  }

  private pose({ scene: s, view, t }: Layer): void {
    const m = moment(s, t), on = SHOWS[view], side = s.over ? -1 : 1, bare = view === "bare" || !s.depth;
    this.aim(s, m);
    // The light comes over the viewer's left shoulder, whichever way up the camera is.
    this.sun.target.position.set(m.centre[0], m.centre[1], 0);
    this.sun.position.set(m.centre[0] - 430 * side, m.centre[1] + 250 * side, 620);
    this.world.environmentRotation.z = s.over ? Math.PI : 0;
    // Shadows as far as the picture sees at first, and as fine as that allows.
    const cam = this.sun.shadow.camera, reach = Math.max(230, s.width * 0.85);
    if (cam.right !== reach) {
      [cam.left, cam.right, cam.top, cam.bottom] = [-reach, reach, reach, -reach];
      cam.updateProjectionMatrix();
    }
    this.table.visible = !on.paper && bare;
    this.paper.visible = on.paper;
    const last = m.pins.length - 1;
    this.links.forEach((l, j) => {
      const p = m.pins[j]!, b = m.pins[Math.min(j + 1, last)]!, c = m.pins[Math.min(j, last - 1)]!, shade = this.under[j]!;
      l.visible = on.chain;
      l.position.set(p[0], p[1], m.z);
      l.rotation.z = Math.atan2(b[1] - c[1], b[0] - c[0]) - Math.PI;
      shade.visible = on.chain && bare;
      shade.position.set(p[0], p[1], 0.2);
      shade.rotation.z = l.rotation.z;
      shade.material.opacity = 0.34 * (1 - m.z / 26);
    });
    for (const o of this.props.values()) {
      const mine = o.scene === s;
      o.thing.visible = mine && on.thing;
      o.sketch.visible = mine && on.paper;
      const up = view === "cad" ? Math.max(m.up, 1e-3) : 1;
      o.part.visible = mine && on.part && up > 0.01;
      o.edge.visible = o.part.visible && view === "cad";
      if (!o.part.visible) continue;
      o.part.scale.z = up;
      o.edge.position.z = s.height * up;
      o.part.material.color.copy(view === "cad" ? CAD : PRINTED);
    }
  }

  private size(): void {
    const w = this.box.clientWidth, ratio = Math.min(devicePixelRatio, this.sharp);
    if (!w) return;
    this.r.setPixelRatio(ratio);
    this.r.setSize(w, Math.round(w * 9 / 16), false);
    this.aside.setSize(Math.round(w * ratio), Math.round(w * ratio * 9 / 16));
  }

  /** Less work for a slow device: fewer pixels and a coarser shadow. False if that was done already. */
  lighter(): boolean {
    if (this.sharp === 1) return false;
    this.sharp = 1;
    this.sun.shadow.mapSize.set(1024, 1024);
    this.sun.shadow.map?.dispose();
    this.sun.shadow.map = null;
    this.size();
    return true;
  }

  /** Off the page, and its memory given back: the phone page's camera needs it. */
  stop(): void {
    this.watch.disconnect();
    this.aside.dispose();
    this.r.dispose();
    this.r.forceContextLoss();
    this.box.replaceChildren();
  }
}
