import type { CommonParams, JellyParams, MeshQuality, PresetId, ShapeId } from './types';

/**
 * 材質プリセット。
 * 値は食感や見た目の印象から決めた「実験用の近似値」であり、実測した物性値ではない。
 */
export interface PresetDef {
  label: string;
  note: string;
  params: Partial<JellyParams>;
}

export const PRESETS: Record<PresetId, PresetDef> = {
  fruit: {
    label: 'フルーツゼリー', note: '澄んで、よく揺れる',
    params: { mass: 1, hardness: 34, elasticity: 62, viscosity: 24, damping: 14, plasticity: 0, friction: 0.42, restitution: 0.4, opacity: 0.12, ior: 1.36 },
  },
  kanten: {
    label: '寒天', note: '硬く、揺れがすぐ止まる',
    params: { mass: 1.02, hardness: 68, elasticity: 45, viscosity: 46, damping: 40, plasticity: 0, friction: 0.35, restitution: 0.12, opacity: 0.32, ior: 1.34 },
  },
  gummy: {
    label: 'グミ', note: '重くて弾む',
    params: { mass: 1.35, hardness: 80, elasticity: 90, viscosity: 30, damping: 12, plasticity: 0, friction: 0.95, restitution: 0.62, opacity: 0.22, ior: 1.48 },
  },
  pudding: {
    label: 'プリン', note: 'やわらかく、少し崩れる',
    params: { mass: 1.08, hardness: 20, elasticity: 40, viscosity: 44, damping: 24, plasticity: 6, friction: 0.5, restitution: 0.05, opacity: 0.93, ior: 1.4 },
  },
  mizuyokan: {
    label: '水ようかん', note: 'もろく、鈍く沈む',
    params: { mass: 1.3, hardness: 50, elasticity: 22, viscosity: 64, damping: 55, plasticity: 16, friction: 0.55, restitution: 0.03, opacity: 0.8, ior: 1.42 },
  },
  konnyaku: {
    label: 'こんにゃく', note: '強く、しなって戻る',
    params: { mass: 1.05, hardness: 74, elasticity: 82, viscosity: 34, damping: 22, plasticity: 0, friction: 0.18, restitution: 0.4, opacity: 0.74, ior: 1.38 },
  },
  slime: {
    label: 'スライム', note: '流れて、形が残る',
    params: { mass: 1.15, hardness: 6, elasticity: 8, viscosity: 82, damping: 30, plasticity: 82, friction: 0.7, restitution: 0.02, opacity: 0.35, ior: 1.4 },
  },
  highgel: {
    label: '高弾性ゲル', note: '長く揺れつづける',
    params: { mass: 0.9, hardness: 48, elasticity: 100, viscosity: 4, damping: 2, plasticity: 0, friction: 0.6, restitution: 0.85, opacity: 0.06, ior: 1.41 },
  },
  lowgel: {
    label: '低弾性ゲル', note: '衝撃を吸って静まる',
    params: { mass: 1.1, hardness: 24, elasticity: 12, viscosity: 88, damping: 72, plasticity: 10, friction: 0.8, restitution: 0, opacity: 0.45, ior: 1.41 },
  },
};

export const SHAPES: Record<ShapeId, string> = {
  mold: 'ゼリー型', pudding: 'プリン型', dome: 'ドーム', block: 'ブロック',
};

export function defaultJelly(body: 0 | 1): JellyParams {
  const base: JellyParams = {
    preset: 'fruit', shape: 'mold', color: '#ff7a1a', size: 1, mass: 1, hardness: 34, elasticity: 62,
    viscosity: 24, damping: 14, plasticity: 0, friction: 0.42, restitution: 0.4, opacity: 0.12, ior: 1.36,
  };
  if (body === 0) return base;
  return { ...base, ...PRESETS.konnyaku.params, preset: 'custom', color: '#2b8cff', hardness: 62, elasticity: 80, opacity: 0.12, friction: 0.3 };
}

export function defaultCommon(): CommonParams {
  return {
    gravity: 1, speed: 1, substeps: 0, tilt: 24, vibFreq: 3.2, vibAmp: 0.05, vibDir: 1, vibDuration: 6,
    clothStiffness: 10, clothStretch: 20, clothFriction: 0.35, clothWeight: 1, holeSize: 0.38,
  };
}

/** 左右のゼリーの中心の、実験台の中央からの距離。台の目印もこの位置に描く */
export const HALF_GAP = 0.75;
/** ゼリーにかぶせる布の大きさ */
export const SHEET = { width: 5.2, depth: 3.8 };

export type QualityId = 'low' | 'medium' | 'high' | 'ultra';

export const MESH_QUALITY: Record<QualityId, MeshQuality> = {
  low: { rings: 3, layers: 5, clothSpacing: 0.15, substeps: 7 },
  medium: { rings: 4, layers: 6, clothSpacing: 0.115, substeps: 8 },
  high: { rings: 5, layers: 7, clothSpacing: 0.105, substeps: 10 },
  ultra: { rings: 6, layers: 9, clothSpacing: 0.095, substeps: 10 },
};
