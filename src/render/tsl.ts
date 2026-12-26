/**
 * TSL の型定義は演算子の連鎖で推論が爆発しやすいので、ノードだけ any として扱う。
 * シェーダーの正しさは実ブラウザの検証で担保する。
 */
import * as raw from 'three/tsl';
export type N = any;
export const T = raw as unknown as Record<string, any>;
