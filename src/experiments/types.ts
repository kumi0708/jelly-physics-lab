import type { CommonParams, ModeId } from '../physics/types';
import type { World } from '../physics/world';

export interface ExpParam {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  default: number;
  unit?: string;
  /** 指定すると選択ボタンとして表示する */
  options?: string[];
  /** 変更時に実験を最初から組み直す */
  rebuild?: boolean;
}

export interface ExpAction { id: string; label: string; primary?: boolean }

/** 各実験モードはこのインターフェースを満たす独立モジュール */
export interface Experiment {
  id: ModeId;
  label: string;
  short: string;
  /** 何を見比べる実験か (1 文) */
  hint: string;
  params: ExpParam[];
  actions: ExpAction[];
  /** この実験で効く共通パラメータ */
  commons: (keyof CommonParams)[];
  /** 布を後からかけられるか */
  clothToggle: boolean;
  camera: { pos: [number, number, number]; target: [number, number, number] };
  build(w: World): void;
  /** サブステップごとに治具を動かす */
  update?(w: World, h: number): void;
  action?(w: World, name: string): void;
}
