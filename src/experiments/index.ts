import type { ModeId } from '../physics/types';
import { cloth } from './cloth';
import { collide } from './collide';
import { compress } from './compress';
import { drop } from './drop';
import { floor } from './floor';
import { hang } from './hang';
import { net } from './net';
import { pull } from './pull';
import { rotate } from './rotate';
import { slope } from './slope';
import type { Experiment } from './types';
import { vibrate } from './vibrate';

export const EXPERIMENTS: Record<ModeId, Experiment> = {
  floor, cloth, drop, collide, compress, net, vibrate, pull, hang, slope, rotate,
};
export const MODE_ORDER = Object.keys(EXPERIMENTS) as ModeId[];
