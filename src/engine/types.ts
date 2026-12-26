import type { Command, WorldConfig } from '../physics/types';
import type { World } from '../physics/world';

/** 物理バックエンドの共通インターフェース。描画側は world (最新状態の写し) だけを見る */
export interface Engine {
  readonly kind: 'cpu-worker' | 'cpu-main' | 'gpu' | 'nedo';
  /** 技術可視化に出す補足 */
  note?: string;
  /** 画面に出す実行環境名。実際に使っている経路だけを書く */
  readonly label: string;
  world: World;
  hits: Float32Array;
  /** 1 フレーム分 (1/60 秒) に換算した物理計算時間 [ms] */
  physMs: number;
  contactCount: number;
  recoveries: number;
  reset(cfg: WorldConfig): void;
  apply(cmd: Command): void;
  /** シミュレーション時間を dt 秒進めるよう要求する。新しい状態が届いていれば true */
  advance(dt: number): boolean;
  /** ちょうど n サブステップ進める (コマ送り用) */
  stepExact(n: number): void;
  dispose(): void;
}

export interface FrameState { pos: Float32Array; flags: Uint8Array }

export const FRAME_STRIDE = 8;

/** フレームの姿勢を転送用に詰める */
export function packFrames(w: World, pos: Float32Array): void {
  w.frames.forEach((f, i) => {
    const o = i * FRAME_STRIDE;
    pos[o] = f.pos[0]; pos[o + 1] = f.pos[1]; pos[o + 2] = f.pos[2];
    pos[o + 3] = f.quat[0]; pos[o + 4] = f.quat[1]; pos[o + 5] = f.quat[2]; pos[o + 6] = f.quat[3];
    pos[o + 7] = (f.collide ? 1 : 0) + (f.attachOn ? 2 : 0);
  });
}
export function unpackFrames(w: World, pos: Float32Array): void {
  w.frames.forEach((f, i) => {
    const o = i * FRAME_STRIDE;
    f.pos[0] = pos[o]; f.pos[1] = pos[o + 1]; f.pos[2] = pos[o + 2];
    f.quat[0] = pos[o + 3]; f.quat[1] = pos[o + 4]; f.quat[2] = pos[o + 5]; f.quat[3] = pos[o + 6];
    f.collide = (pos[o + 7] & 1) > 0; f.attachOn = (pos[o + 7] & 2) > 0;
  });
}
