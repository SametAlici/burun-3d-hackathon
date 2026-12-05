import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { SCULPTURE_COLOR, SCULPTURE_ROUGHNESS, SCULPTURE_URL } from "../lib/sculpture";

export type HeadView = "front" | "angle" | "profile";

function createSurfaceWire(geometry: THREE.BufferGeometry, screenRight: THREE.Vector3) {
  const wireGeometry = geometry.toNonIndexed();
  const barycentric = new Float32Array(wireGeometry.getAttribute("position").count * 3);
  for (let vertex = 0; vertex < barycentric.length / 3; vertex++) barycentric[vertex * 3 + vertex % 3] = 1;
  wireGeometry.setAttribute("barycentric", new THREE.BufferAttribute(barycentric, 3));
  const material = new THREE.ShaderMaterial({
    uniforms: { screenRight: { value: screenRight }, wireColor: { value: new THREE.Color("#4f8e70") } },
    vertexShader: `
      attribute vec3 barycentric;
      varying vec3 edgePosition;
      varying vec3 worldPosition;
      varying vec3 worldNormal;
      void main() {
        edgePosition = barycentric;
        worldPosition = (modelMatrix * vec4(position, 1.0)).xyz;
        worldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * vec4(worldPosition, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 screenRight;
      uniform vec3 wireColor;
      varying vec3 edgePosition;
      varying vec3 worldPosition;
      varying vec3 worldNormal;
      void main() {
        vec3 edge = smoothstep(vec3(0.0), fwidth(edgePosition) * 0.65, edgePosition);
        float line = 1.0 - min(min(edge.x, edge.y), edge.z);
        float halfFade = smoothstep(-0.12, 0.42, dot(worldPosition, screenRight));
        float facing = smoothstep(0.12, 0.85, dot(normalize(worldNormal), normalize(cameraPosition - worldPosition)));
        float opacity = line * halfFade * facing * 0.62;
        gl_FragColor = vec4(wireColor, opacity);
        #include <colorspace_fragment>
      }
    `,
    transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
  });
  return { geometry: wireGeometry, material };
}
export default function WireframeHead({ rotating, view, viewRequest }: { rotating: boolean; view: HeadView; viewRequest: number }) {
  const host = useRef<HTMLDivElement>(null);
  const controls = useRef<OrbitControls>();
  const camera = useRef<THREE.PerspectiveCamera>();
  const motion = useRef(rotating);
  const hotspot = useRef<HTMLButtonElement>(null);
  const [tipOpen, setTipOpen] = useState(false);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  useEffect(() => { motion.current = rotating; }, [rotating]);
  useEffect(() => {
    if (!camera.current || !controls.current) return;
    const angle = view === "front" ? 0 : view === "angle" ? Math.PI / 4 : Math.PI / 2;
    camera.current.position.set(Math.sin(angle) * 7, 0.1, Math.cos(angle) * 7);
    controls.current.update();
  }, [view, viewRequest]);

  useEffect(() => {
    const element = host.current;
    if (!element) return;
    let renderer: THREE.WebGLRenderer;
    try { renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true }); }
    catch { setStatus("error"); return; }
    let disposed = false;
    let frame = 0;
    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight("#fffefa", "#b9bdb7", 1));
    const key = new THREE.DirectionalLight("#fff8eb", 2.9);
    key.position.set(-4, 5, 6);
    scene.add(key);
    const fill = new THREE.DirectionalLight("#f2f7f5", .8);
    fill.position.set(4, 1, 6);
    scene.add(fill);
    const rim = new THREE.DirectionalLight("#f4f8f5", 2);
    rim.position.set(4, 2, -3);
    scene.add(rim);
    const screenRight = new THREE.Vector3(1, 0, 0);
    let nose: THREE.Vector3 | null = null;
    let noseNormal: THREE.Vector3 | null = null;
    let visible = true;
    const cam = new THREE.PerspectiveCamera(34, 1, 0.1, 40);
    cam.position.set(Math.SQRT1_2 * 7, .1, Math.SQRT1_2 * 7);
    camera.current = cam;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
    renderer.setClearColor(0x000000, 0);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = .95;
    element.appendChild(renderer.domElement);
    const orbit = new OrbitControls(cam, renderer.domElement);
    orbit.enablePan = false;
    orbit.enableZoom = false;
    orbit.enableDamping = true;
    orbit.dampingFactor = 0.055;
    orbit.autoRotateSpeed = 0.5;
    orbit.minPolarAngle = Math.PI * 0.35;
    orbit.maxPolarAngle = Math.PI * 0.65;
    controls.current = orbit;
    const resize = () => {
      const { width, height } = element.getBoundingClientRect();
      if (!width || !height) return;
      renderer.setSize(width, height);
      cam.aspect = width / height;
      cam.fov = cam.aspect < 1 ? 38 : 34;
      cam.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(element);
    const visibility = new IntersectionObserver(entries => { visible = entries[0]?.isIntersecting ?? true; });
    visibility.observe(element);
    resize();
    const resources: { dispose(): void }[] = [];
    new GLTFLoader().load(SCULPTURE_URL, gltf => {
      const sourceMeshes: THREE.Mesh[] = [];
      gltf.scene.traverse(object => { if (object instanceof THREE.Mesh) sourceMeshes.push(object); });
      const surfaceSource = sourceMeshes[0];
      const alignedBounds = surfaceSource?.geometry.clone().rotateY(Math.PI / 4).rotateX(-.24);
      alignedBounds?.computeBoundingBox();
      const bounds = alignedBounds?.boundingBox;
      const center = bounds?.getCenter(new THREE.Vector3()) ?? new THREE.Vector3();
      const scale = bounds ? 3.7 / bounds.getSize(new THREE.Vector3()).y : 1;
      alignedBounds?.dispose();
      for (const source of sourceMeshes) {
        if (!disposed) {
          const geometry = source.geometry.clone();
          geometry.rotateY(Math.PI / 4).rotateX(-.24);
          geometry.translate(-center.x, -center.y, -center.z);
          geometry.scale(scale, scale, scale);
          if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
          resources.push(geometry);
          const surface = new THREE.MeshStandardMaterial({ color: SCULPTURE_COLOR, roughness: SCULPTURE_ROUGHNESS, metalness: 0 });
          const mesh = new THREE.Mesh(geometry, surface);
          scene.add(mesh);
          const wire = createSurfaceWire(geometry, screenRight);
          scene.add(new THREE.Mesh(wire.geometry, wire.material));
          resources.push(wire.geometry, wire.material);
          const positions = geometry.getAttribute("position");
          let noseIndex = -1;
          // Keep the marker on the face rather than the protruding curls above it.
          for (let i = 0; i < positions.count; i++) {
            if (positions.getY(i) < -.35 || positions.getY(i) > .15) continue;
            if (noseIndex < 0 || positions.getZ(i) > positions.getZ(noseIndex)) noseIndex = i;
          }
          if (noseIndex < 0) noseIndex = 0;
          nose = new THREE.Vector3().fromBufferAttribute(positions, noseIndex);
          noseNormal = new THREE.Vector3().fromBufferAttribute(geometry.getAttribute("normal"), noseIndex);
          resources.push(surface);
        }
        source.geometry.dispose();
        const materials = Array.isArray(source.material) ? source.material : [source.material];
        materials.forEach(material => material.dispose());
      }
      if (!disposed) setStatus(sourceMeshes.length ? "ready" : "error");
    }, undefined, () => { if (!disposed) setStatus("error"); });
    let previous = performance.now();
    const draw = (time: number) => {
      if (disposed) return;
      const delta = Math.min((time - previous) / 1000, .05);
      previous = time;
      if (visible && !document.hidden) {
        orbit.autoRotate = motion.current;
        orbit.update(delta);
        screenRight.set(1, 0, 0).applyQuaternion(cam.quaternion);
        if (nose && noseNormal && hotspot.current) {
          const projected = nose.clone().project(cam);
          const towardCamera = cam.position.clone().sub(nose).normalize().dot(noseNormal);
          const markerX = (projected.x + 1) * element.clientWidth / 2;
          hotspot.current.dataset.side = markerX < 120 ? "right" : "left";
          hotspot.current.style.left = `${markerX}px`;
          hotspot.current.style.top = `${(1 - projected.y) * element.clientHeight / 2}px`;
          hotspot.current.style.visibility = towardCamera > .25 ? "visible" : "hidden";
        }
        renderer.render(scene, cam);
      }
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => {
      disposed = true;
      cancelAnimationFrame(frame);
      observer.disconnect();
      visibility.disconnect();
      orbit.dispose();
      resources.forEach(resource => resource.dispose());
      renderer.dispose();
      renderer.domElement.remove();
      controls.current = undefined;
      camera.current = undefined;
    };
  }, []);

  return <div className="head-model" ref={host} role="group" aria-label="Yarısı tel kafes olan etkileşimli 3D kafa. Sürükleyerek çevirebilirsiniz.">
    {status === "ready" && <button ref={hotspot} className="nose-hotspot" aria-label="Burun ucunu keşfet" aria-expanded={tipOpen} onClick={() => setTipOpen(value => !value)}><i aria-hidden="true" /><span>Burun ucu</span>{tipOpen && <small>Çıkıklık, açı ve genişliği stüdyoda keşfedin.</small>}</button>}
    {status !== "ready" && <div className="head-status" role="status">{status === "loading" ? "Yeni bir perspektif hazırlanıyor…" : "3D önizleme açılamadı. Simülasyon stüdyosunu kullanabilirsiniz."}</div>}
  </div>;
}
