// Tek bir 3D görünüm. Birden fazla HeadCanvas aynı CamState'i paylaşarak kilitli kamerayla döner.
import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, type MutableRefObject } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { createStudioBackgroundTexture, faceFadeMaterial, STUDIO_BG_CENTER } from "../lib/head";
import { FOV, lerpPose, type CamPose } from "../lib/views";

export interface CamState {
  pose: CamPose;
  anim: { from: CamPose; to: CamPose; start: number; dur: number } | null;
  owner: string | null; // şu an sürükleyen görünüm
  editing: boolean; // doğrudan burun düzenlemesi sırasında iki kamerayı da kilitler
  controls: Set<{ enabled: boolean }>;
  cancelEdit: (() => void) | null;
}

export function newCamState(pose: CamPose): CamState {
  return { pose: { pos: pose.pos.clone(), target: pose.target.clone() }, anim: null, owner: null, editing: false, controls: new Set(), cancelEdit: null };
}

export function setCameraEditing(cam: CamState, editing: boolean) {
  cam.editing = editing;
  for (const control of cam.controls) control.enabled = !editing;
}

export function animateTo(cam: CamState, to: CamPose, dur = 900) {
  cam.anim = {
    from: { pos: cam.pose.pos.clone(), target: cam.pose.target.clone() },
    to: { pos: to.pos.clone(), target: to.target.clone() },
    start: performance.now(),
    dur,
  };
}

export type CameraInteraction = "rotate" | "pan";

function CamSync({
  cam,
  id,
  keyIntensity,
  fov,
  interaction,
}: {
  cam: MutableRefObject<CamState>;
  id: string;
  keyIntensity: number;
  fov: number;
  interaction: CameraInteraction;
}) {
  const { camera, size } = useThree();
  const controls = useRef<OrbitControlsImpl>(null);
  const key = useRef<THREE.DirectionalLight>(null);
  useEffect(() => {
    const control = controls.current;
    const state = cam.current;
    if (!control) return;
    control.enabled = !state.editing;
    state.controls.add(control);
    return () => { state.controls.delete(control); };
  }, [cam]);

  // Kafa veya perspektif modu değiştiğinde kamera görüş açısını (FOV) anında güncelle
  useEffect(() => {
    const pc = camera as THREE.PerspectiveCamera;
    if (Math.abs(pc.fov - fov) > 1e-3) {
      pc.fov = fov;
      pc.updateProjectionMatrix();
    }
  }, [camera, fov]);

  useFrame(() => {
    if (controls.current) controls.current.enabled = !cam.current.editing;
    // Dar (dikey) tuvalde yüz kesilmesin: yatay görüş en az 0.8 en-boy oranına denk gelsin
    const pc = camera as THREE.PerspectiveCamera;
    const zoom = Math.min(1, size.width / size.height / 0.8);
    let projDirty = false;
    if (Math.abs(pc.fov - fov) > 1e-3) {
      pc.fov = fov;
      projDirty = true;
    }
    if (Math.abs(pc.zoom - zoom) > 1e-3) {
      pc.zoom = zoom;
      projDirty = true;
    }
    if (projDirty) pc.updateProjectionMatrix();
    const c = cam.current;
    if (c.anim) {
      const t = (performance.now() - c.anim.start) / c.anim.dur;
      lerpPose(c.anim.from, c.anim.to, Math.min(1, t), c.pose);
      if (t >= 1) c.anim = null;
    }
    if (c.owner !== id) {
      camera.position.copy(c.pose.pos);
      controls.current?.target.copy(c.pose.target);
      camera.lookAt(c.pose.target);
    }
    // Ana ışık kamerayla birlikte gezer (her açıdan iyi aydınlatma)
    if (key.current) {
      key.current.position.copy(camera.position).add(new THREE.Vector3(0.15, 0.25, 0).applyQuaternion(camera.quaternion));
      key.current.target.position.copy(c.pose.target);
      key.current.target.updateMatrixWorld();
    }
  });
  return (
    <>
      <directionalLight ref={key} intensity={keyIntensity} />
      <OrbitControls
        ref={controls as never}
        enableDamping={false}
        enablePan
        screenSpacePanning
        mouseButtons={{
          LEFT: interaction === "pan" ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE,
          MIDDLE: THREE.MOUSE.DOLLY,
          RIGHT: THREE.MOUSE.PAN,
        }}
        touches={{
          ONE: interaction === "pan" ? THREE.TOUCH.PAN : THREE.TOUCH.ROTATE,
          TWO: THREE.TOUCH.DOLLY_PAN,
        }}
        minDistance={0.12}
        maxDistance={1.0}
        onStart={() => {
          if (cam.current.editing) return;
          cam.current.anim = null;
          cam.current.owner = id;
        }}
        onEnd={() => {
          if (cam.current.owner === id) cam.current.owner = null;
        }}
        onChange={() => {
          if (cam.current.owner !== id || !controls.current) return;
          cam.current.pose.pos.copy(camera.position);
          cam.current.pose.target.copy(controls.current.target);
        }}
      />
    </>
  );
}

export type Look = "photo" | "studio";

/** Çok hafif radyal stüdyo arka planı (merkez #ffffff → kenarlar #eef2f6), tuval opak kalır. */
function StudioBackground() {
  const { scene } = useThree();
  useEffect(() => {
    const tex = createStudioBackgroundTexture();
    scene.background = tex ?? new THREE.Color(STUDIO_BG_CENTER);
    return () => {
      if (scene.background === tex) scene.background = null;
      tex?.dispose();
    };
  }, [scene]);
  return null;
}

/** Işık/ton ayarı: "photo" = doku fotoğraftaki gibi (ton eşleme yok, ışık hafif), "studio" = klasik 3D aydınlatma. */
function LookSetup({ look }: { look: Look }) {
  const { gl, scene } = useThree();
  useEffect(() => {
    gl.toneMapping = look === "photo" ? THREE.NoToneMapping : THREE.NeutralToneMapping;
    gl.toneMappingExposure = 1.0;
    // Stüdyo: yumuşak oda ortam ışığı (gerçekçi cilt yansıması); Fotoğraf: ortam ışığı yok (doku kendi ışığıyla)
    if (look === "studio") {
      const pmrem = new THREE.PMREMGenerator(gl);
      const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      scene.environment = env;
      (scene as THREE.Scene & { environmentIntensity?: number }).environmentIntensity = 0.35;
      pmrem.dispose();
      return () => { env.dispose(); scene.environment = null; };
    }
    scene.environment = null;
    return undefined;
  }, [gl, scene, look]);
  return null;
}

export interface FaceFadeConfig {
  earZ: number;
  neckMinY: number;
}

/** Yarı saydam teal hayalet katman: "sonrası" tuvalinde "öncesi" geometrisini üst üste gösterir. */
function GhostMesh({ geometry, faceFade }: { geometry: THREE.BufferGeometry; faceFade?: FaceFadeConfig | null }) {
  const mat = useMemo(() => {
    const base = new THREE.MeshStandardMaterial({
      color: "#3b7a86",
      emissive: "#2c5f69",
      emissiveIntensity: 0.35,
      roughness: 0.6,
      metalness: 0,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    if (!faceFade) return base;
    const faded = faceFadeMaterial(base, { earZ: faceFade.earZ, neckMinY: faceFade.neckMinY });
    faded.depthWrite = false;
    base.dispose();
    return faded;
  }, [faceFade]);
  useEffect(() => () => mat.dispose(), [mat]);
  return <mesh geometry={geometry} material={mat} renderOrder={2} />;
}

export interface HeadCanvasProps {
  id: string;
  look?: Look;
  /** Kamera dikey görüş açısı (derece); verilmezse varsayılan FOV (24°) kullanılır. */
  fov?: number;
  geometry: THREE.BufferGeometry;
  material: THREE.Material;
  cam: MutableRefObject<CamState>;
  ghostGeometry?: THREE.BufferGeometry | null; // aktifse "öncesi" geometrisini yarı saydam teal olarak çizer
  /** Aktifse hayalet katmanda da "Sadece yüz" arka-kafa solması uygulanır. */
  faceFade?: FaceFadeConfig | null;
  overlay?: React.ReactNode; // sahneye eklenecek ek 3D içerik (ölçüm çizgileri vb.)
  onCreated?: (gl: THREE.WebGLRenderer) => void;
  transparent?: boolean;
  interaction?: CameraInteraction;
}

export default function HeadCanvas({
  id,
  geometry,
  material,
  cam,
  ghostGeometry,
  faceFade,
  overlay,
  onCreated,
  look = "studio",
  fov = FOV,
  transparent = false,
  interaction = "rotate",
}: HeadCanvasProps) {
  const k = look === "photo" ? 0.45 : 1;
  return (
    <Canvas
      camera={{ fov, near: 0.01, far: 5, position: cam.current.pose.pos.toArray() }}
      gl={{ antialias: true, preserveDrawingBuffer: true }}
      dpr={[1, 2]}
      onCreated={({ gl }) => {
        gl.outputColorSpace = THREE.SRGBColorSpace;
        gl.toneMapping = THREE.ACESFilmicToneMapping;
        gl.toneMappingExposure = 1.05;
        onCreated?.(gl);
      }}
    >
      {!transparent && <StudioBackground />}
      <LookSetup look={look} />
      <hemisphereLight args={["#ffffff", "#cbbcb2", 0.55 * k]} />
      <directionalLight position={[-0.6, 0.2, 0.6]} intensity={0.45 * k} />
      <directionalLight position={[0, -0.5, 0.7]} intensity={0.2 * k} />
      <directionalLight position={[0, 0.3, -0.8]} intensity={0.5 * k} />
      <mesh geometry={geometry} material={material} />
      {ghostGeometry && <GhostMesh geometry={ghostGeometry} faceFade={faceFade} />}
      {overlay}
      <CamSync cam={cam} id={id} keyIntensity={2.2 * k} fov={fov} interaction={interaction} />
    </Canvas>
  );
}
