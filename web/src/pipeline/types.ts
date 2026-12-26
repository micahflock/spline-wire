// The pipeline's data, as splinelink's dataclasses hold it. Points are
// [x, y] pairs; photo pixels run y-down, plane millimetres y-up.

import type { Vec2 } from "./numeric";

/** splinelink.chain.ChainSpec */
export interface ChainSpec {
  pitch_mm: number;
  half_width_mm: number;
  fiducial_mm: number;
  n_pins: number;
  fiducial: "dot" | "ring";
  ring_inner_mm: number;
  max_bend_deg: number;
  contact: "edge" | "round";
  fiducial_shade: "light" | "dark";
  gray_channel: GrayChannel;
}

/** splinelink.chain.GRAY_CHANNELS: what of a photo's colour detection reads.
 * "luma" is the gray of the luma weights (Pillow's L, the live view's own
 * approximation of it); "r", "g", "b" one channel alone, for coloured rims
 * (orange on off-white: "b"). The same names are a chain card's `ch` (D30). */
export type GrayChannel = "luma" | "r" | "g" | "b";

/** splinelink.detect.Fiducial */
export interface Fiducial {
  center_px: Vec2;
  outer_axes_px: Vec2;       // ellipse (major, minor) diameters
  inner_axes_px: Vec2;       // a ring's hole; (0, 0) for a dot
  angle_deg: number;         // the major axis, degrees from +x (image y down)
  residual_px: number;
  contrast: number;
  polarity: number;          // +1 light on dark, -1 dark on light
  surround: number;
}

/** splinelink.order.ChainOrder */
export interface ChainOrder {
  indices: number[];         // detection indices in chain order
  links: [number, number][]; // positions in `indices` exactly one pitch apart
  gaps: number[];            // k where indices[k] -> indices[k+1] skips one missing pin
  rejected: number[];        // detections not on the chain
}

/** splinelink.rectify.Rectification */
export interface Rectification {
  pins_mm: Vec2[];
  focal_px: number;
  focal_estimated: boolean;
  tilt_deg: number;
  residual_rms_mm: number;
  residual_max_mm: number;
  link_residuals_mm: number[];
  depth_mm: number[];
  /** The plane's unit normal in camera axes (x right, y down, z ahead), away from the camera. */
  normal: [number, number, number];
  /** How far the fiducials' outlines are from what this plane predicts; null without them. */
  shape_misfit: number | null;
}

export type Side = "inside" | "outside";
