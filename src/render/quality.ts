import type { QualityId } from '../physics/presets';

/** 描画側の品質設定。物理側は physics/presets.ts の MESH_QUALITY */
export interface RenderQuality {
  maxDpr: number; samples: number; dof: boolean; bloom: boolean; shadow: number;
  meshU: number; meshV: number; backdrop: number; bubbles: number; caustic: number;
}
export const RENDER_QUALITY: Record<QualityId, RenderQuality> = {
  low: { maxDpr: 1, samples: 0, dof: false, bloom: false, shadow: 1024, meshU: 72, meshV: 30, backdrop: 0.4, bubbles: 24, caustic: 256 },
  medium: { maxDpr: 1.5, samples: 4, dof: false, bloom: true, shadow: 2048, meshU: 96, meshV: 40, backdrop: 0.5, bubbles: 50, caustic: 512 },
  high: { maxDpr: 2, samples: 4, dof: true, bloom: true, shadow: 2048, meshU: 144, meshV: 56, backdrop: 0.6, bubbles: 80, caustic: 768 },
  ultra: { maxDpr: 2, samples: 4, dof: true, bloom: true, shadow: 4096, meshU: 192, meshV: 76, backdrop: 1, bubbles: 120, caustic: 1024 },
};
