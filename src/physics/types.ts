/** 物理と UI の双方で共有する型定義。DOM / Three.js には依存しない。 */

export type BodyId = 0 | 1;

export type ShapeId = 'mold' | 'pudding' | 'dome' | 'block';

export type PresetId =
  | 'fruit' | 'kanten' | 'gummy' | 'pudding' | 'mizuyokan'
  | 'konnyaku' | 'slime' | 'highgel' | 'lowgel';

export interface JellyParams {
  preset: PresetId | 'custom';
  shape: ShapeId;
  color: string;
  /** 相対サイズ (1 = 基準) */
  size: number;
  /** 相対質量 (1 = 300 g 相当) */
  mass: number;
  /** 0–100 */
  hardness: number;
  elasticity: number;
  viscosity: number;
  damping: number;
  plasticity: number;
  friction: number;
  restitution: number;
  /** 0–1: 0 で澄んだ透明、1 で不透明 */
  opacity: number;
  ior: number;
}

export interface CommonParams {
  gravity: number;
  speed: number;
  /** サブステップ数 / 60Hz フレーム。0 は品質設定に従う */
  substeps: number;
  tilt: number;
  vibFreq: number;
  vibAmp: number;
  /** 0: 上下, 1: 左右, 2: 前後, 3: 円 */
  vibDir: number;
  vibDuration: number;
  clothStiffness: number;
  clothStretch: number;
  clothFriction: number;
  clothWeight: number;
  holeSize: number;
}

export type ModeId =
  | 'floor' | 'hang' | 'slope' | 'collide' | 'cloth' | 'net'
  | 'compress' | 'vibrate' | 'pull' | 'drop' | 'rotate';

export type ClothKind = 'sheet' | 'holes' | 'net';

export interface MeshQuality {
  rings: number;
  layers: number;
  clothSpacing: number;
  /** 1/60 秒あたりのサブステップ数 */
  substeps: number;
}

export interface WorldConfig {
  mode: ModeId;
  jelly: [JellyParams, JellyParams];
  common: CommonParams;
  /** 実験モード固有パラメータ */
  exp: Record<string, number>;
  mesh: MeshQuality;
}

/** メインスレッド → 物理ワールドへの命令 (構造化複製可能) */
export type Command =
  | { type: 'jelly'; body: BodyId; params: JellyParams }
  | { type: 'common'; params: CommonParams }
  | { type: 'exp'; params: Record<string, number> }
  | { type: 'action'; name: string }
  | { type: 'grab'; slot: number; particles: number[]; x: number; y: number; z: number }
  | { type: 'moveGrab'; slot: number; x: number; y: number; z: number }
  | { type: 'release'; slot: number }
  | { type: 'poke'; slot: number; x: number; y: number; z: number; dx: number; dy: number; dz: number }
  | { type: 'cloth'; on: boolean }
  | { type: 'unpin'; on: boolean };

export const GROUP_A = 0;
export const GROUP_B = 1;
export const GROUP_CLOTH = 2;
export const GROUP_ROPE = 3;
export const GROUP_PLATE = 4;
