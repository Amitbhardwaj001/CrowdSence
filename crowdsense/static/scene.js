/* 3D operator view. Zone height and colour follow density; people jitter inside zones; paths show live flow. */
(function () {
  const canvas = document.getElementById("scene");
  let ready = false;
  let builtFor = null;
  const boot = () => {
    if (!window.THREE || !window.venue) return;
    if (!ready) { ready = true; init(); builtFor = window.venue; return; }
    if (builtFor !== window.venue && window.Scene3D) { builtFor = window.venue; window.Scene3D.rebuild(window.venue); }
  };
  window.addEventListener("venue-ready", boot);
  window.addEventListener("load", boot);
  boot();

  function init() {
    let venue = window.venue;
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, 2, 0.1, 120);
    camera.position.set(2, 17, 22);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8b7cf6, 0.6));
    const sun = new THREE.DirectionalLight(0xffffff, 0.7);
    sun.position.set(6, 14, 8);
    sun.castShadow = true;
    Object.assign(sun.shadow.camera, { left: -16, right: 16, top: 12, bottom: -12 });
    scene.add(sun);

    const world = new THREE.Group();
    scene.add(world);
    const std = (c, o) => new THREE.MeshStandardMaterial(Object.assign({ color: c, roughness: 0.5 }, o));
    const ground = new THREE.Mesh(new THREE.BoxGeometry(34, 0.4, 20), std(0xc9bffd, { roughness: 0.8 }));
    ground.position.set(2, -0.25, 0);
    ground.receiveShadow = true;
    world.add(ground);

    const LEVEL = { LOW: 0x2dd4bf, ELEVATED: 0xfbbf24, HIGH: 0xfb7a3c, CRITICAL: 0xf43f5e };
    function label(text) {
      const c = document.createElement("canvas");
      c.width = 256; c.height = 64;
      const g = c.getContext("2d");
      g.fillStyle = "rgba(255,255,255,.92)";
      g.beginPath(); g.roundRect(4, 8, 248, 48, 22); g.fill();
      g.fillStyle = "#241f4a"; g.font = "bold 26px Segoe UI, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
      const fit = g.measureText(text).width;
      if (fit > 232) g.font = `bold ${Math.floor(26 * 232 / fit)}px Segoe UI, sans-serif`;
      g.fillText(text, 128, 33);
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
      sp.scale.set(3.2, 0.8, 1);
      sp.renderOrder = 10;
      return sp;
    }

    let zones = {}, edges = [], group = null;
    const MAX_DOTS = 160;
    function build(v) {
      venue = v;
      if (group) world.remove(group);
      group = new THREE.Group();
      world.add(group);
      /* zones */
      zones = {};
      venue.zones.forEach((z) => {
        const [w, d] = z.size;
        const mat = std(LEVEL.LOW, { transparent: true, opacity: 0.88 });
        const box = new THREE.Mesh(new THREE.BoxGeometry(w, 1, d), mat);
        box.castShadow = true;
        box.position.set(z.pos[0], 0.5, z.pos[1]);
        group.add(box);
        const tag = label(z.name);
        tag.position.set(z.pos[0], 3, z.pos[1]);
        group.add(tag);
        const geo = new THREE.BufferGeometry();
        const pos = new Float32Array(MAX_DOTS * 3);
        const seed = [];
        for (let i = 0; i < MAX_DOTS; i++) {
          seed.push([Math.random(), Math.random(), Math.random() * 6.28]);
        }
        geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
        const pts = new THREE.Points(geo, new THREE.PointsMaterial({ color: 0x241f4a, size: 0.17 }));
        pts.frustumCulled = false;
        group.add(pts);
        zones[z.id] = { z, box, mat, tag, pts, geo, seed, h: 0.2, count: 0, level: "LOW" };
      });

      /* paths */
      const center = (id) => {
        if (id === "outside") return null;
        const z = venue.zones.find((q) => q.id === id);
        return new THREE.Vector3(z.pos[0], 0.2, z.pos[1]);
      };
      edges = venue.edges.map((e) => {
        const a = center(e.src);
        const b = e.dst === "outside" ? new THREE.Vector3(e.pad[0], 0.2, e.pad[1]) : center(e.dst);
        const side = e.dst !== "outside" ? new THREE.Vector3(0, 0, 0.35).multiplyScalar(e.id < (e.dst + "") ? 1 : -1) : new THREE.Vector3();
        a.add(side); b.add(side);
        const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), new THREE.LineBasicMaterial({ color: 0x6366f1 }));
        group.add(line);
        if (e.dst === "outside") {
          const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.9, 0.12, 24), std(e.reserve ? 0x94a3b8 : 0x22c55e));
          pad.position.copy(b);
          group.add(pad);
          const tag = label(e.label.replace(" (reserve)", ""));
          tag.position.set(b.x, 1.4, b.z);
          tag.scale.set(2.4, 0.6, 1);
          group.add(tag);
          e.padMesh = pad;
        }
        const dots = [0, 1, 2, 3].map((i) => {
          const m = new THREE.Mesh(new THREE.SphereGeometry(0.16, 10, 10), std(0xffffff, { emissive: 0xffffff, emissiveIntensity: 0.5 }));
          group.add(m);
          return { m, off: i / 4 };
        });
        return { e, a, b, line, dots, util: 0, closed: false, flow: 0 };
      });


    }
    build(venue);

    let latest = null;
    window.Scene3D = {
      rebuild(v) { build(v); if (latest) this.update(latest); },
      update(s) {
        latest = s;
        s.zones.forEach((zs) => {
          const o = zones[zs.id];
          if (!o) return;
          o.target = Math.max(0.2, zs.density * 0.9);
          o.mat.color.setHex(LEVEL[zs.level]);
          o.count = Math.min(MAX_DOTS, Math.round(zs.count / 10));
          o.level = zs.level;
        });
        s.edges.forEach((es, i) => {
          if (!edges[i] || edges[i].e.id !== es.id) return;
          edges[i].util = es.util; edges[i].closed = es.closed; edges[i].flow = es.flow;
          edges[i].line.material.color.setHex(es.closed ? 0x64748b : es.util > 0.9 ? 0xf43f5e : es.util > 0.6 ? 0xfb7a3c : 0x6366f1);
          if (edges[i].e.padMesh) edges[i].e.padMesh.material.color.setHex(es.closed ? 0xef4444 : 0x22c55e);
        });
      },
    };

    function resize() {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.fov = w < 700 ? 56 : 36;
      camera.updateProjectionMatrix();
    }
    window.addEventListener("resize", resize);
    resize();

    const mouse = { x: 0, tx: 0 };
    window.addEventListener("pointermove", (e) => { mouse.tx = (e.clientX / innerWidth - 0.5) * 2; });
    const clock = new THREE.Clock();
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let visible = true;
    new IntersectionObserver((e) => (visible = e[0].isIntersecting)).observe(canvas);

    (function tick() {
      requestAnimationFrame(tick);
      if (!visible || document.hidden) return;
      const t = clock.getElapsedTime();
      mouse.x += (mouse.tx - mouse.x) * 0.05;
      world.rotation.y = mouse.x * 0.25 + (still ? 0 : Math.sin(t * 0.2) * 0.06);
      camera.lookAt(2, 0, 0);

      Object.values(zones).forEach((o) => {
        const target = o.target || 0.2;
        o.h += (target - o.h) * 0.08;
        o.box.scale.y = o.h;
        o.box.position.y = o.h / 2;
        o.tag.position.y = o.h + 1.2;
        const [w, d] = o.z.size;
        const speed = o.level === "CRITICAL" ? 1.6 : o.level === "HIGH" ? 1.1 : 0.7;
        const p = o.geo.attributes.position;
        for (let i = 0; i < MAX_DOTS; i++) {
          if (i >= o.count) { p.setXYZ(i, 0, -50, 0); continue; }
          const s = o.seed[i];
          const jx = still ? 0 : Math.sin(t * speed + s[2]) * 0.18;
          const jz = still ? 0 : Math.cos(t * speed * 1.3 + s[2]) * 0.18;
          p.setXYZ(i, o.z.pos[0] + (s[0] - 0.5) * (w - 0.5) + jx, o.h + 0.12, o.z.pos[1] + (s[1] - 0.5) * (d - 0.5) + jz);
        }
        p.needsUpdate = true;
        if (o.level === "CRITICAL") o.mat.emissive.setHex(Math.sin(t * 8) > 0 ? 0x550011 : 0x000000);
        else o.mat.emissive.setHex(0x000000);
      });

      edges.forEach((ed) => {
        ed.dots.forEach((d) => {
          const moving = !ed.closed && ed.flow > 0.5;
          d.m.visible = moving;
          if (!moving) return;
          const speed = 0.15 + Math.min(ed.util, 1) * 0.35;
          d.off = (d.off + speed * 0.016) % 1;
          d.m.position.lerpVectors(ed.a, ed.b, d.off);
          d.m.position.y = 0.4;
        });
      });
      renderer.render(scene, camera);
    })();

    if (window.latestState) window.Scene3D.update(window.latestState);
  }
})();
