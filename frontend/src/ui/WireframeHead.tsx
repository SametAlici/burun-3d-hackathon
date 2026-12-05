import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export type HeadView = "front" | "angle" | "profile";
export default function WireframeHead({ rotating, view, viewRequest }: { rotating: boolean; view: HeadView; viewRequest: number }) {
  const host = useRef<HTMLDivElement>(null);
  const controls = useRef<OrbitControls>();
  const camera = useRef<THREE.PerspectiveCamera>();
  const motion = useRef(rotating);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  useEffect(() => { motion.current = rotating; }, [rotating]);
  useEffect(() => {
    if (!camera.current || !controls.current) return;
    const angle = view === "front" ? 0 : view === "angle" ? 0.6 : Math.PI / 2;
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
    const cam = new THREE.PerspectiveCamera(34, 1, 0.1, 40);
    cam.position.set(3.3, 0.1, 6.2);
    camera.current = cam;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
    renderer.setClearColor(0x000000, 0);
    element.appendChild(renderer.domElement);
    const orbit = new OrbitControls(cam, renderer.domElement);
    orbit.enablePan = false;
    orbit.enableZoom = false;
    orbit.enableDamping = true;
    orbit.dampingFactor = 0.055;
    orbit.autoRotateSpeed = 0.72;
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
    resize();
    const resources: { dispose(): void }[] = [];
    new GLTFLoader().load(`${import.meta.env.BASE_URL}models/lee-perry-smith.glb`, gltf => {
      const sourceMeshes: THREE.Mesh[] = [];
      gltf.scene.traverse(object => { if (object instanceof THREE.Mesh) sourceMeshes.push(object); });
      for (const source of sourceMeshes) {
        if (!disposed) {
          const geometry = source.geometry.clone();
          geometry.computeBoundingBox();
          const bounds = geometry.boundingBox!;
          const center = bounds.getCenter(new THREE.Vector3());
          const size = bounds.getSize(new THREE.Vector3());
          const scale = 3.7 / size.y;
          geometry.translate(-center.x, -center.y, -center.z);
          geometry.scale(scale, scale, scale);
          const surface = new THREE.MeshBasicMaterial({ color: "#e7efec", polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
          const mesh = new THREE.Mesh(geometry, surface);
          const wire = new THREE.WireframeGeometry(geometry);
          const material = new THREE.LineBasicMaterial({ color: "#658f88", transparent: true, opacity: 0.46 });
          mesh.add(new THREE.LineSegments(wire, material));
          scene.add(mesh);
          resources.push(geometry, surface, wire, material);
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
      orbit.autoRotate = motion.current && !document.hidden;
      orbit.update(Math.min((time - previous) / 1000, 0.05));
      previous = time;
      renderer.render(scene, cam);
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => {
      disposed = true;
      cancelAnimationFrame(frame);
      observer.disconnect();
      orbit.dispose();
      resources.forEach(resource => resource.dispose());
      renderer.dispose();
      renderer.domElement.remove();
      controls.current = undefined;
      camera.current = undefined;
    };
  }, []);

  return <div className="head-model" ref={host} role="img" aria-label="Yavaşça dönen tel kafes 3D insan kafası. Fareyle veya dokunarak çevirebilirsiniz.">
    {status !== "ready" && <div className="head-status" role="status">{status === "loading" ? "Yeni bir perspektif hazırlanıyor…" : "3D önizleme açılamadı. Simülasyon stüdyosunu kullanabilirsiniz."}</div>}
  </div>;
}
