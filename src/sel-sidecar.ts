/**
 * Companion `.sel.yaml` Sidecar Configuration Parser (`src/sel-sidecar.ts`).
 *
 * Keeps `.sel` files 100% pure mathematical model equations (`net = embed >> block ** NL >> out`)
 * while expressing HyperClone multiresolution (Haar wavelet coarse/detail) expansion, disk-slab
 * freeze/ripple/shuffle schedules, and cloud Topology 2 execution parameters declaratively in the
 * existing `*.sel.yaml` sidecar format.
 */

import { readFileSync } from "node:fs";
import type {
  AntitheticHyperCloneOptions,
  ShuffledSliceTrainerOptions,
  TrainPlasticScope,
} from "./disk-hyperclone-rl.js";

export interface SelSidecarConfig {
  fit: {
    via: string;
  };
  seed: number;
  chunk: number;
  dtype: "f32" | "f16" | "bf16" | "df64" | "f64";
  hyperclone: {
    basis: "haar_wavelet" | "direct_copy";
    doubleWidth: boolean;
    interleaveDepth: boolean;
    detailEps: number;
    freezeCoarse: boolean;
  };
  plasticity: {
    schedule: "ripple" | "shuffle";
    scope: TrainPlasticScope;
    activeSlices: number;
    residenceEpisodes: number;
    includeHead: boolean;
    lr: number;
    klBeta: number;
    trustRegionBall: number;
  };
  storage: {
    format: "disk_slab" | "npz";
    cowBase: boolean;
  };
  topology: {
    mode: "local_direct" | "cloud_topology_2";
    horizonStepsH: number;
    strideBufferLayers: number;
  };
}

function parseScalar(raw: string): string | number | boolean {
  const s = raw.trim();
  if (s === "true") return true;
  if (s === "false") return false;
  if (/^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(s)) return Number(s);
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1);
  }
  return s;
}

/**
 * Zero-dependency two-level `.sel.yaml` sidecar parser compatible with `configs/*.sel.yaml`.
 */
export function parseSelSidecarYaml(yamlText: string): SelSidecarConfig {
  const root: Record<string, unknown> = {};
  let currentSection: string | null = null;

  for (const rawLine of yamlText.split(/\r?\n/)) {
    const commentIdx = rawLine.indexOf("#");
    const clean = (commentIdx >= 0 ? rawLine.slice(0, commentIdx) : rawLine).trimEnd();
    if (!clean.trim()) continue;

    const indent = clean.length - clean.trimStart().length;
    const trimmed = clean.trim();
    const colonIdx = trimmed.indexOf(":");
    if (colonIdx < 0) continue;

    const key = trimmed.slice(0, colonIdx).trim();
    const valPart = trimmed.slice(colonIdx + 1).trim();

    if (indent === 0) {
      if (!valPart) {
        currentSection = key;
        if (typeof root[currentSection] !== "object" || root[currentSection] === null) {
          root[currentSection] = {};
        }
      } else {
        currentSection = null;
        root[key] = parseScalar(valPart);
      }
    } else if (currentSection) {
      (root[currentSection] as Record<string, unknown>)[key] = parseScalar(valPart);
    }
  }

  const fitSec = (root.fit as Record<string, unknown>) || {};
  const hcSec = (root.hyperclone as Record<string, unknown>) || {};
  const plSec = (root.plasticity as Record<string, unknown>) || {};
  const stSec = (root.storage as Record<string, unknown>) || {};
  const tpSec = (root.topology as Record<string, unknown>) || {};

  const freezeCoarse = hcSec.freeze_coarse !== undefined ? Boolean(hcSec.freeze_coarse) : true;
  const rawScope = String(plSec.scope ?? (freezeCoarse ? "wavelet_detail" : "full_layer"));
  const scope: TrainPlasticScope =
    rawScope === "wavelet_detail" || rawScope === "mlp_only" || rawScope === "full_layer"
      ? rawScope
      : "wavelet_detail";

  return {
    fit: {
      via: String(fitSec.via ?? "adam(0.0001, 64) batch 16 warmup 8 decay cosine measure 64"),
    },
    seed: Number(root.seed ?? 0),
    chunk: Number(root.chunk ?? 16),
    dtype: (String(root.dtype ?? "f32") as SelSidecarConfig["dtype"]),
    hyperclone: {
      basis: String(hcSec.basis ?? "haar_wavelet") === "direct_copy" ? "direct_copy" : "haar_wavelet",
      doubleWidth: hcSec.double_width !== undefined ? Boolean(hcSec.double_width) : true,
      interleaveDepth: hcSec.interleave_depth !== undefined ? Boolean(hcSec.interleave_depth) : true,
      detailEps: Number(hcSec.detail_eps ?? 0.15),
      freezeCoarse,
    },
    plasticity: {
      schedule: String(plSec.schedule ?? "ripple") === "shuffle" ? "shuffle" : "ripple",
      scope,
      activeSlices: Math.max(1, Number(plSec.active_slices ?? 1)),
      residenceEpisodes: Math.max(1, Number(plSec.residence_episodes ?? 16)),
      includeHead: plSec.include_head !== undefined ? Boolean(plSec.include_head) : true,
      lr: Number(plSec.lr ?? 3e-4),
      klBeta: Number(plSec.kl_beta ?? 0.04),
      trustRegionBall: Number(plSec.trust_region_ball ?? 0.08),
    },
    storage: {
      format: String(stSec.format ?? "disk_slab") === "npz" ? "npz" : "disk_slab",
      cowBase: stSec.cow_base !== undefined ? Boolean(stSec.cow_base) : true,
    },
    topology: {
      mode: String(tpSec.mode ?? "cloud_topology_2") === "local_direct" ? "local_direct" : "cloud_topology_2",
      horizonStepsH: Math.max(1, Number(tpSec.horizon_steps_H ?? 1000)),
      strideBufferLayers: Math.max(0, Number(tpSec.stride_buffer_layers ?? 1)),
    },
  };
}

export function loadSelSidecarFile(path: string): SelSidecarConfig {
  return parseSelSidecarYaml(readFileSync(path, "utf-8"));
}

export function toHyperCloneOptions(cfg: SelSidecarConfig): AntitheticHyperCloneOptions {
  return {
    doubleHeadsAndFfn: cfg.hyperclone.doubleWidth,
    interleaveDepth: cfg.hyperclone.interleaveDepth,
    antitheticEps: cfg.hyperclone.basis === "haar_wavelet" ? cfg.hyperclone.detailEps : 0,
    seed: cfg.seed || 20261226,
  };
}

export function toTrainerOptions(cfg: SelSidecarConfig): ShuffledSliceTrainerOptions {
  return {
    lr: cfg.plasticity.lr,
    klBeta: cfg.plasticity.klBeta,
    residenceEpisodes: cfg.plasticity.residenceEpisodes,
    maxStepNormFraction: cfg.plasticity.trustRegionBall,
    includeHeadSlice: cfg.plasticity.includeHead,
    schedule: cfg.plasticity.schedule,
    trainScope: cfg.plasticity.scope,
    seed: cfg.seed || 777,
  };
}
