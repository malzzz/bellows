//! L3+L4 closed-loop step-time budgeted prefill, hardware-aligned discrete chunk ladder,
//! bounded short-prompt continuation priority, and short-prompt isolation from deep-context batches.
//!
//! All predictions here are modeled and opt-in; L1 replay and optimizer paths remain unchanged.

use crate::{Config, Emission, Error, Job, Jobs, Metrics, Profile, indices, profile::Evidence};
use serde::Serialize;
use std::collections::BTreeMap;

pub const BASE_RUNGS: &[usize] = &[32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048];
pub const DEFAULT_PEER_MIN_ELEMS_TP4: i64 = 327_680;
pub const DEFAULT_SHORT_MAX_TOKENS: usize = 128;
pub const DEFAULT_DEEP_CTX_THRESHOLD: usize = 1024;
pub const DEFAULT_EMA_ALPHA: f64 = 0.35;
pub const DEFAULT_HEADROOM_UP: f64 = 0.85;
pub const DEFAULT_PROBE_INTERVAL: u32 = 3;
pub const DEFAULT_INITIAL_BACKOFF: u32 = 4;
pub const DEFAULT_MAX_BACKOFF: u32 = 32;
pub const DEFAULT_POS_STALE_DELTA: usize = 8192;
pub const DEFAULT_SECANT_POS_DELTA: usize = 16384;

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SplitKind {
    Simple,
    EqualUnified,
    EqualSequential,
}

#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq, Eq)]
pub struct BudgetPlan {
    pub prompt_tokens: usize,
    pub rung_idx: usize,
    pub target_rung: usize,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct HardwareProfile {
    pub n_batch: usize,
    pub n_ubatch: usize,
    pub n_embd: usize,
    pub tp_width: u32,
    /// TP4 collective element gate (default 327680). Negative disables element gating.
    pub peer_min_elems: i64,
    /// Fallback row-count gate (32 on TP2, 128 on TP4 if element gate disabled).
    pub peer_min_batch: usize,
    /// True when one-shot collectives below the peer gate use FP32 wire precision (e.g. NemoChonk).
    pub f32_oneshot: bool,
    /// True for hybrid/recurrent models using llama_memory_hybrid split_equal semantics.
    pub hybrid_or_rec: bool,
    /// True for pure-recurrent models (always sequential split_equal).
    pub is_recurrent: bool,
    /// True when unified KV cache (-kvu) is active.
    pub kv_unified: bool,
    /// Recurrent rollback tail length (llama_n_rs_seq).
    pub n_rs_seq: usize,
    pub max_chunk: usize,
    pub min_chunk: usize,
    pub shape_snap: bool,
}

impl HardwareProfile {
    pub fn for_profile(profile: Profile, tp_width: u32) -> Self {
        let (n_embd, f32_oneshot, hybrid_or_rec) = match profile {
            Profile::Q => (5120, false, true),
            Profile::N | Profile::N3 => (3072, true, true),
        };
        Self {
            n_batch: 1024,
            n_ubatch: 512,
            n_embd,
            tp_width,
            peer_min_elems: if tp_width > 2 {
                DEFAULT_PEER_MIN_ELEMS_TP4
            } else {
                -1
            },
            peer_min_batch: if tp_width > 2 { 128 } else { 32 },
            f32_oneshot,
            hybrid_or_rec,
            is_recurrent: false,
            kv_unified: true,
            n_rs_seq: 0,
            max_chunk: 512,
            min_chunk: 32,
            shape_snap: true,
        }
    }

    pub fn effective_split_kind(&self) -> SplitKind {
        if self.is_recurrent || !self.kv_unified {
            SplitKind::EqualSequential
        } else if self.hybrid_or_rec {
            SplitKind::EqualUnified
        } else {
            SplitKind::Simple
        }
    }

    pub fn uses_split_equal(&self) -> bool {
        self.effective_split_kind() != SplitKind::Simple
    }

    pub fn peer_min_rows(&self) -> usize {
        if self.tp_width <= 1 {
            return 0;
        }
        if self.tp_width > 2 && self.peer_min_elems > 0 && self.n_embd > 0 {
            let elems = self.peer_min_elems as usize;
            return elems.div_ceil(self.n_embd);
        }
        self.peer_min_batch
    }

    pub fn in_f32_oneshot_dead_zone(&self, ubatch_rows: usize) -> bool {
        if self.tp_width <= 2 || !self.f32_oneshot {
            return false;
        }
        let pmr = self.peer_min_rows();
        pmr > 32 && ubatch_rows > 32 && ubatch_rows < pmr
    }

    pub fn build_ladder(&self) -> Vec<usize> {
        let hard_cap = self.n_batch.min(self.n_ubatch).max(1);
        let cap = if self.max_chunk > 0 {
            self.max_chunk.min(hard_cap)
        } else {
            hard_cap
        }
        .max(1);
        let floor = if self.min_chunk > 0 {
            self.min_chunk.min(cap)
        } else {
            32.min(cap)
        };
        let mut ladder: Vec<usize> = BASE_RUNGS
            .iter()
            .copied()
            .filter(|&r| r >= floor && r <= cap)
            .collect();
        if ladder.is_empty() {
            ladder.push(cap);
        }
        if self.shape_snap && self.tp_width > 2 && self.f32_oneshot {
            let pmr = self.peer_min_rows();
            if pmr > 32 {
                let pruned: Vec<usize> = ladder
                    .iter()
                    .copied()
                    .filter(|&r| !(r > 32 && r < pmr))
                    .collect();
                if !pruned.is_empty() {
                    ladder = pruned;
                }
            }
        }
        ladder
    }

    /// Align prompt token budget and effective ladder rung given active decode tokens and split mode.
    pub fn plan_prompt_budget(
        &self,
        ladder: &[usize],
        rung_idx: usize,
        n_decode: usize,
        decode_unit_rows: bool,
        seq_peel: bool,
    ) -> BudgetPlan {
        if ladder.is_empty() {
            let fallback = self.n_ubatch.max(1);
            let room = self.n_batch.saturating_sub(n_decode);
            return BudgetPlan {
                prompt_tokens: fallback.min(room),
                rung_idx: 0,
                target_rung: fallback,
            };
        }
        let k = rung_idx.min(ladder.len() - 1);
        let rung = ladder[k];
        if self.n_batch <= n_decode {
            return BudgetPlan {
                prompt_tokens: 0,
                rung_idx: k,
                target_rung: rung,
            };
        }
        let room = self.n_batch - n_decode;
        if !self.shape_snap {
            return BudgetPlan {
                prompt_tokens: rung.min(room),
                rung_idx: k,
                target_rung: rung,
            };
        }
        let sk = self.effective_split_kind();
        if sk != SplitKind::Simple {
            let can_peel = n_decode > 0
                && decode_unit_rows
                && n_decode < self.n_ubatch
                && (sk == SplitKind::EqualUnified || seq_peel);
            if can_peel && rung > self.n_rs_seq {
                if rung <= self.n_ubatch && rung < room {
                    return BudgetPlan {
                        prompt_tokens: rung + 1,
                        rung_idx: k,
                        target_rung: rung,
                    };
                }
                for idx in (0..k).rev() {
                    let r = ladder[idx];
                    if r > self.n_rs_seq && r <= self.n_ubatch && r < room {
                        return BudgetPlan {
                            prompt_tokens: r + 1,
                            rung_idx: idx,
                            target_rung: r,
                        };
                    }
                }
                return BudgetPlan {
                    prompt_tokens: rung.min(room),
                    rung_idx: k,
                    target_rung: rung,
                };
            }
            if rung <= room {
                return BudgetPlan {
                    prompt_tokens: rung,
                    rung_idx: k,
                    target_rung: rung,
                };
            }
            for idx in (0..k).rev() {
                if ladder[idx] <= room {
                    return BudgetPlan {
                        prompt_tokens: ladder[idx],
                        rung_idx: idx,
                        target_rung: ladder[idx],
                    };
                }
            }
            return BudgetPlan {
                prompt_tokens: room,
                rung_idx: k,
                target_rung: rung,
            };
        }
        if n_decode == 0 {
            if rung <= room {
                return BudgetPlan {
                    prompt_tokens: rung,
                    rung_idx: k,
                    target_rung: rung,
                };
            }
            for idx in (0..k).rev() {
                if ladder[idx] <= room {
                    return BudgetPlan {
                        prompt_tokens: ladder[idx],
                        rung_idx: idx,
                        target_rung: ladder[idx],
                    };
                }
            }
            return BudgetPlan {
                prompt_tokens: room,
                rung_idx: k,
                target_rung: rung,
            };
        }
        if rung > n_decode && rung <= self.n_ubatch && rung <= self.n_batch {
            return BudgetPlan {
                prompt_tokens: rung - n_decode,
                rung_idx: k,
                target_rung: rung,
            };
        }
        for (idx, &r) in ladder.iter().enumerate() {
            if r > n_decode && r <= self.n_ubatch && r <= self.n_batch {
                return BudgetPlan {
                    prompt_tokens: r - n_decode,
                    rung_idx: idx,
                    target_rung: r,
                };
            }
        }
        BudgetPlan {
            prompt_tokens: rung.max(1).min(room),
            rung_idx: k,
            target_rung: rung,
        }
    }

    /// Compute the prompt token budget for a target ladder rung given active decode tokens.
    pub fn prompt_budget(
        &self,
        ladder: &[usize],
        rung: usize,
        n_decode: usize,
        decode_unit_rows: bool,
    ) -> usize {
        if let Some(idx) = ladder.iter().position(|&r| r == rung) {
            self.plan_prompt_budget(ladder, idx, n_decode, decode_unit_rows, false)
                .prompt_tokens
        } else {
            self.plan_prompt_budget(&[rung], 0, n_decode, decode_unit_rows, false)
                .prompt_tokens
        }
    }
}

/// Bounded short-prompt turn policy mirroring `server_lab::turns` in C++.
/// Never retains slot pointers or task IDs across turns.
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct Turns {
    pub owed: bool,
}

impl Turns {
    /// Exact L2 one-turn fresh-short promotion (does not continue partially serviced shorts).
    pub fn order_l2<T, E, P, F>(
        &mut self,
        slots: &mut [T],
        mut eligible: E,
        mut pending: P,
        mut fresh_short: F,
    ) -> bool
    where
        E: FnMut(&T) -> bool,
        P: FnMut(&T) -> bool,
        F: FnMut(&T) -> bool,
    {
        if self.owed || !slots.iter().all(&mut eligible) {
            self.owed = false;
            return false;
        }
        let Some(first) = slots.iter().position(&mut pending) else {
            return false;
        };
        let Some(rel_take) = slots[first..].iter().position(&mut fresh_short) else {
            return false;
        };
        let take = first + rel_take;
        if take != first {
            slots[first..=take].rotate_right(1);
            self.owed = true;
            return true;
        }
        false
    }

    /// L3 bounded continuation promotion: prefers partially serviced short prompts first,
    /// then fresh short prompts, while enforcing strict 1-for-1 fairness with the oldest prompt.
    pub fn order_bounded<T, E, P, C, F>(
        &mut self,
        slots: &mut [T],
        mut eligible: E,
        mut pending: P,
        mut continuing_short: C,
        mut fresh_short: F,
    ) -> bool
    where
        E: FnMut(&T) -> bool,
        P: FnMut(&T) -> bool,
        C: FnMut(&T) -> bool,
        F: FnMut(&T) -> bool,
    {
        if self.owed || !slots.iter().all(&mut eligible) {
            self.owed = false;
            return false;
        }
        let Some(first) = slots.iter().position(&mut pending) else {
            return false;
        };
        let rel_take = slots[first..]
            .iter()
            .position(&mut continuing_short)
            .or_else(|| slots[first..].iter().position(&mut fresh_short));
        let Some(rel_take) = rel_take else {
            return false;
        };
        let take = first + rel_take;
        if take != first {
            slots[first..=take].rotate_right(1);
            self.owed = true;
            return true;
        }
        false
    }

    pub fn cancel_promotion(&mut self) {
        self.owed = false;
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct PendingStep {
    pub active: bool,
    pub rung_idx: usize,
    pub target_rung: usize,
    pub expected_prompt: usize,
    pub n_decode: usize,
    pub n_prompt: usize,
    pub prompt_pos: Option<usize>,
    pub isolated: bool,
}

/// Closed-loop per-rung EWMA step-time controller over a hardware-aligned discrete ladder.
/// Mirrors `server_lab::step_controller` in `bellows-llama/tools/server/server-lab.h`.
#[derive(Clone, Debug, Serialize)]
pub struct StepController {
    pub hw: HardwareProfile,
    pub ladder: Vec<usize>,
    pub rung_ms: Vec<f64>,
    pub rung_pos: Vec<Option<usize>>,
    pub budget_ms: f64,
    pub ema_alpha: f64,
    pub headroom_up: f64,
    pub probe_interval: u32,
    pub rung_idx: usize,
    pub under_streak: u32,
    pub up_cooldown: u32,
    pub up_backoff: u32,
    pub probing_up: bool,
    pub last_fail_base_ms: f64,
    pub last_prompt_pos: Option<usize>,
    pub had_unsynced_prev: bool,
}

impl StepController {
    pub fn new(hw: HardwareProfile, budget_ms: f64) -> Self {
        let ladder = hw.build_ladder();
        let rung_ms = vec![0.0; ladder.len()];
        let rung_pos = vec![None; ladder.len()];
        let rung_idx = ladder
            .iter()
            .position(|&r| r >= 128)
            .unwrap_or_else(|| ladder.len().saturating_sub(1));
        Self {
            hw,
            ladder,
            rung_ms,
            rung_pos,
            budget_ms,
            ema_alpha: DEFAULT_EMA_ALPHA,
            headroom_up: DEFAULT_HEADROOM_UP,
            probe_interval: DEFAULT_PROBE_INTERVAL,
            rung_idx,
            under_streak: 0,
            up_cooldown: 0,
            up_backoff: DEFAULT_INITIAL_BACKOFF,
            probing_up: false,
            last_fail_base_ms: 0.0,
            last_prompt_pos: None,
            had_unsynced_prev: false,
        }
    }

    pub fn enabled(&self) -> bool {
        self.budget_ms.is_finite() && self.budget_ms > 0.0 && !self.ladder.is_empty()
    }

    pub fn current_rung(&self) -> usize {
        if self.ladder.is_empty() {
            return self.hw.n_ubatch.max(1);
        }
        self.ladder[self.rung_idx.min(self.ladder.len() - 1)]
    }

    pub fn plan_prompt_budget(
        &self,
        n_decode: usize,
        decode_unit_rows: bool,
        seq_peel: bool,
    ) -> BudgetPlan {
        self.hw.plan_prompt_budget(
            &self.ladder,
            self.rung_idx,
            n_decode,
            decode_unit_rows,
            seq_peel,
        )
    }

    pub fn prompt_budget(&self, n_decode: usize, decode_unit_rows: bool) -> usize {
        self.plan_prompt_budget(n_decode, decode_unit_rows, false)
            .prompt_tokens
    }

    pub fn on_sync(&mut self) {
        self.had_unsynced_prev = false;
    }

    pub fn on_reset(&mut self) {
        self.had_unsynced_prev = false;
        self.under_streak = 0;
        self.probing_up = false;
    }

    /// Predict step time (ms) for probing up from `rung_idx` to `rung_idx + 1`.
    /// Uses empirical secant slope when another lower rung has been measured near the
    /// current context depth, else a conservative sub-linear bound (30% floor, 70% linear).
    fn predict_next_rung_ms(&self, k: usize, cur_pos: Option<usize>) -> f64 {
        let next_r = self.ladder[k + 1] as f64;
        let cur_r = self.ladder[k] as f64;
        let cur_ms = self.rung_ms[k];
        for idx in (0..k).rev() {
            if self.rung_ms[idx] > 0.0 {
                if let (Some(cp), Some(rp)) = (cur_pos, self.rung_pos[idx])
                    && cp.abs_diff(rp) >= DEFAULT_SECANT_POS_DELTA
                {
                    continue;
                }
                let prev_r = self.ladder[idx] as f64;
                let prev_ms = self.rung_ms[idx];
                let slope = ((cur_ms - prev_ms) / (cur_r - prev_r)).max(0.0);
                return cur_ms + slope * (next_r - cur_r);
            }
        }
        let ratio = next_r / cur_r;
        cur_ms * (0.30 + 0.70 * ratio)
    }

    pub fn observe_step(&mut self, step: PendingStep, has_output: bool, dt_ms: f64) -> bool {
        if !self.enabled() {
            return false;
        }
        if !has_output {
            self.had_unsynced_prev = true;
            return false;
        }
        let clean_sync = !self.had_unsynced_prev;
        self.had_unsynced_prev = false;
        if !clean_sync || !step.active || step.n_prompt == 0 || !dt_ms.is_finite() || dt_ms <= 0.0 {
            return false;
        }
        if step.isolated {
            // Do not overwrite background ladder timing with a short isolated turn.
            if dt_ms > self.budget_ms * 1.25 && step.n_prompt <= self.current_rung() {
                self.under_streak = 0;
            }
            return true;
        }

        let k = step.rung_idx.min(self.ladder.len() - 1);
        let ref_prompt = if step.expected_prompt > 0 {
            step.expected_prompt
        } else {
            self.ladder[k]
        };
        let min_meaningful = (ref_prompt / 2).max(1);
        if step.n_prompt < min_meaningful {
            // Ignore small prompt tails unless even a tail severely overshot the budget.
            if dt_ms > self.budget_ms * 1.15 && k == self.rung_idx {
                self.under_streak = 0;
                self.probing_up = false;
                if self.rung_idx > 0 {
                    self.rung_idx -= 1;
                    self.up_cooldown = DEFAULT_INITIAL_BACKOFF;
                    self.up_backoff = DEFAULT_INITIAL_BACKOFF;
                }
            }
            return true;
        }

        // Depth reset: a new shallower background prompt clears all stale deep-context timings.
        if let (Some(prev_pos), Some(cur_pos)) = (self.last_prompt_pos, step.prompt_pos)
            && prev_pos >= 2048
            && cur_pos + 1024 < prev_pos
        {
            self.rung_ms.fill(0.0);
            self.rung_pos.fill(None);
            self.up_cooldown = 0;
            self.up_backoff = DEFAULT_INITIAL_BACKOFF;
            self.last_fail_base_ms = 0.0;
            self.under_streak = 0;
        }
        if let Some(cur_pos) = step.prompt_pos {
            self.last_prompt_pos = Some(cur_pos);
        }

        let pos_stale = matches!(
            (self.rung_pos[k], step.prompt_pos),
            (Some(rp), Some(cp)) if cp.abs_diff(rp) >= DEFAULT_POS_STALE_DELTA
        );
        if self.rung_ms[k] <= 0.0 || pos_stale {
            self.rung_ms[k] = dt_ms;
        } else {
            self.rung_ms[k] = self.ema_alpha * dt_ms + (1.0 - self.ema_alpha) * self.rung_ms[k];
        }
        if let Some(cur_pos) = step.prompt_pos {
            self.rung_pos[k] = Some(cur_pos);
        }

        let overshot = dt_ms > self.budget_ms * 1.15 || self.rung_ms[k] > self.budget_ms;
        if k != self.rung_idx {
            if k < self.rung_idx && overshot {
                self.under_streak = 0;
                self.probing_up = false;
                self.rung_idx = k.saturating_sub(1);
                self.up_cooldown = DEFAULT_INITIAL_BACKOFF;
                self.up_backoff = DEFAULT_INITIAL_BACKOFF;
            }
            return true;
        }

        if overshot {
            self.under_streak = 0;
            let was_probe = self.probing_up;
            self.probing_up = false;
            if self.rung_idx > 0 {
                let drop = if dt_ms > self.budget_ms * 1.8 && self.rung_idx >= 2 {
                    2
                } else {
                    1
                };
                self.rung_idx -= drop;
                if was_probe {
                    self.up_cooldown = self.up_backoff;
                    self.up_backoff = (self.up_backoff * 2).min(DEFAULT_MAX_BACKOFF);
                } else {
                    self.up_backoff = DEFAULT_INITIAL_BACKOFF;
                    self.up_cooldown = DEFAULT_INITIAL_BACKOFF;
                }
                let base = self.rung_ms[self.rung_idx];
                self.last_fail_base_ms = if base > 0.0 { base } else { self.budget_ms };
            }
            return true;
        }

        // Within budget.
        if self.probing_up {
            self.probing_up = false;
            self.up_backoff = DEFAULT_INITIAL_BACKOFF;
            self.up_cooldown = 0;
            self.last_fail_base_ms = 0.0;
        }
        if self.up_cooldown > 0 {
            self.up_cooldown -= 1;
            if self.last_fail_base_ms > 0.0 && self.rung_ms[k] < self.last_fail_base_ms * 0.80 {
                self.up_cooldown = 0;
                self.up_backoff = DEFAULT_INITIAL_BACKOFF;
            }
        }

        if self.rung_ms[k] <= self.budget_ms * self.headroom_up && dt_ms <= self.budget_ms {
            self.under_streak += 1;
            if self.rung_idx + 1 < self.ladder.len()
                && self.under_streak >= self.probe_interval
                && self.up_cooldown == 0
            {
                let pred_ms = self.predict_next_rung_ms(k, step.prompt_pos);
                let prev_upper = self.rung_ms[k + 1];
                let upper_unseen = prev_upper <= 0.0;
                let upper_known_slow = prev_upper > self.budget_ms;
                let margin = if upper_known_slow { 0.92 } else { 0.98 };
                // Allow one exploratory probe into an unseen upper rung when ample slack
                // (>35%) remains, so pruned dead-zone gaps (e.g. Nemo 32 -> 128) can recover.
                let explore_unseen = upper_unseen && self.rung_ms[k] <= self.budget_ms * 0.65;
                if pred_ms <= self.budget_ms * margin || explore_unseen {
                    self.rung_idx += 1;
                    self.under_streak = 0;
                    self.probing_up = true;
                }
            }
        } else {
            self.under_streak = 0;
        }
        true
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CostModel {
    /// Exact L1 Evidence rates with zero extra tile/collective/ubatch penalties.
    L1Pure,
    /// Calibrated MacPro7,1 gfx906 model: fixed step floor, C7 tile alignment,
    /// NemoChonk F32 one-shot <327680 dip, hybrid split_equal extra ubatch cost,
    /// and depth decay past 64 KiB for Nemo.
    HardwareCalibrated,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum SchedulePolicy {
    StockFixed {
        chunk: usize,
    },
    L2OneTurn {
        chunk: usize,
        short_max: usize,
    },
    L3Budgeted {
        budget_ms: f64,
        short_max: usize,
        max_chunk: usize,
    },
    L3L4Adaptive {
        budget_ms: f64,
        short_max: usize,
        deep_ctx: usize,
        max_chunk: usize,
        isolate_short: bool,
        shape_snap: bool,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct AdaptiveDiagnostics {
    pub steps: usize,
    pub prompt_steps: usize,
    pub dead_zone_steps: usize,
    pub partial_tile_steps: usize,
    pub extra_ubatch_splits: usize,
    pub mixed_deep_batches: usize,
    pub short_promotions: usize,
    pub short_continuations: usize,
    pub rung_counts: BTreeMap<usize, usize>,
    pub long_elapsed_s: Option<f64>,
    pub active_gap_during_long_s: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AdaptiveReplay {
    pub metrics: Metrics,
    pub score_s: f64,
    pub goodput_tps: f64,
    pub emissions: Vec<Emission>,
    pub ladder: Vec<usize>,
    pub diagnostics: AdaptiveDiagnostics,
}

fn rate_with_model(
    profile: Profile,
    evidence: Evidence,
    depth: usize,
    c: &Config,
    model: CostModel,
) -> (f64, f64) {
    let (pp, tg) = evidence.rates(depth, c);
    if model == CostModel::L1Pure || profile == Profile::Q || depth <= 64 * 1024 {
        return (pp, tg);
    }
    // L2 measured Nemo TP2 prompt rates dropping ~0.80x from 64K to 128K (375 -> 300 t/s).
    let extra_64k = (depth.min(256 * 1024) - 64 * 1024) as f64 / (64.0 * 1024.0);
    let decay = 0.80_f64.powf(extra_64k);
    (pp * decay, tg * 0.92_f64.powf(extra_64k))
}

#[derive(Clone, Copy)]
struct PromptSlice {
    job: usize,
    start_pos: usize,
    n_tokens: usize,
    has_more_after: bool,
}

#[derive(Clone, Copy)]
struct PhysicalUbatch {
    total_tokens: usize,
    prompt_tokens: usize,
    mean_pos: usize,
    has_non_final_prompt: bool,
}

fn build_physical_ubatches(
    hw: &HardwareProfile,
    generating: &[usize],
    slices: &[PromptSlice],
) -> (usize, Vec<PhysicalUbatch>) {
    if slices.is_empty() {
        return (0, Vec::new());
    }
    let mut ubatches = Vec::new();
    let mut ub1_prompt_tokens = 0usize;
    let sk = hw.effective_split_kind();
    let max_seqs = hw.n_ubatch.max(1);
    if sk != SplitKind::Simple {
        // Mirror llama_batch_allocr::split_equal on unified and sequential hybrid/recurrent memory.
        struct SeqEntry {
            job: usize,
            start_pos: usize,
            rem: usize,
            has_more_after: bool,
            is_decode: bool,
        }
        let sequential = sk == SplitKind::EqualSequential;
        let n_keep_tail = if hw.n_rs_seq > 0 && hw.n_rs_seq + 1 < max_seqs {
            hw.n_rs_seq + 1
        } else {
            0
        };
        let mut seqs: Vec<SeqEntry> = Vec::with_capacity(generating.len() + slices.len());
        for &g in generating {
            seqs.push(SeqEntry {
                job: g,
                start_pos: 0,
                rem: 1,
                has_more_after: false,
                is_decode: true,
            });
        }
        for s in slices {
            if s.n_tokens > 0 {
                seqs.push(SeqEntry {
                    job: s.job,
                    start_pos: s.start_pos,
                    rem: s.n_tokens,
                    has_more_after: s.has_more_after,
                    is_decode: false,
                });
            }
        }

        loop {
            let mut group: Vec<usize> = Vec::new();
            let mut last_job = 0usize;
            for (idx, entry) in seqs.iter().enumerate() {
                if entry.rem == 0 {
                    continue;
                }
                if group.len() >= max_seqs {
                    break;
                }
                if sequential && !group.is_empty() && entry.job != last_job + 1 {
                    continue;
                }
                group.push(idx);
                last_job = entry.job;
            }
            if group.is_empty() {
                break;
            }

            let n_seqs = group.len();
            let min_rem = group.iter().map(|&i| seqs[i].rem).min().unwrap_or(0);
            let max_per_seq = (max_seqs / n_seqs).max(1);
            let take_per_seq = min_rem.min(max_per_seq);
            let mut takes = vec![take_per_seq; n_seqs];

            if n_keep_tail > 0 {
                let mut n_keep = 0usize;
                while n_keep < n_seqs {
                    let rem_after = seqs[group[n_keep]].rem - takes[n_keep];
                    if rem_after != 0 && rem_after < n_keep_tail {
                        break;
                    }
                    n_keep += 1;
                }
                if n_keep == 0 {
                    let first_rem = seqs[group[0]].rem;
                    if first_rem <= max_seqs {
                        takes[0] = first_rem;
                    } else {
                        takes[0] = first_rem.saturating_sub(n_keep_tail).min(takes[0]).max(1);
                    }
                    n_keep = 1;
                }
                group.truncate(n_keep);
                takes.truncate(n_keep);
            }

            let mut dec_tokens = 0usize;
            let mut prompt_tokens = 0usize;
            let mut weighted_pos = 0usize;
            let mut non_final = false;
            for (&i, &take) in group.iter().zip(takes.iter()) {
                let entry = &mut seqs[i];
                if entry.is_decode {
                    dec_tokens += take;
                } else {
                    prompt_tokens += take;
                    weighted_pos += entry.start_pos * take;
                    entry.start_pos += take;
                    non_final |= entry.has_more_after || entry.rem > take;
                }
                entry.rem -= take;
            }

            if dec_tokens > 0 {
                ub1_prompt_tokens += prompt_tokens;
            } else if prompt_tokens > 0 {
                ubatches.push(PhysicalUbatch {
                    total_tokens: prompt_tokens,
                    prompt_tokens,
                    mean_pos: weighted_pos / prompt_tokens,
                    has_non_final_prompt: non_final,
                });
            }
        }
    } else {
        // Mirror llama_batch_allocr::split_simple on pure-attention unified KV.
        let n_decode = generating.len();
        let total_prompt: usize = slices.iter().map(|s| s.n_tokens).sum();
        let total = n_decode + total_prompt;
        let mean_pos = slices
            .iter()
            .map(|s| s.start_pos * s.n_tokens)
            .sum::<usize>()
            / total_prompt.max(1);
        let any_non_final = slices.iter().any(|s| s.has_more_after);
        let mut left_total = total;
        let mut left_dec = n_decode;
        while left_total > 0 {
            let take = left_total.min(max_seqs);
            let dec_here = left_dec.min(take);
            let prompt_here = take - dec_here;
            left_dec -= dec_here;
            left_total -= take;
            if prompt_here > 0 {
                ubatches.push(PhysicalUbatch {
                    total_tokens: take,
                    prompt_tokens: prompt_here,
                    mean_pos,
                    has_non_final_prompt: any_non_final || left_total > 0,
                });
            }
        }
    }
    (ub1_prompt_tokens, ubatches)
}

fn is_tile_aligned(rows: usize) -> bool {
    if rows == 0 {
        return true;
    }
    if rows <= 32 {
        rows == 32
    } else {
        rows.is_multiple_of(64)
    }
}

#[allow(clippy::too_many_arguments)]
fn step_prompt_cost(
    profile: Profile,
    evidence: Evidence,
    hw: &HardwareProfile,
    c: &Config,
    model: CostModel,
    sharing: bool,
    generating: &[usize],
    slices: &[PromptSlice],
    diag: &mut AdaptiveDiagnostics,
) -> f64 {
    if slices.is_empty() {
        return 0.0;
    }
    let (ub1_prompt_tokens, ubatches) = build_physical_ubatches(hw, generating, slices);
    if sharing && ubatches.len() > 1 {
        diag.extra_ubatch_splits += 1;
    }

    for ub in &ubatches {
        if ub.has_non_final_prompt && hw.in_f32_oneshot_dead_zone(ub.total_tokens) {
            diag.dead_zone_steps += 1;
        }
        if ub.has_non_final_prompt && !is_tile_aligned(ub.total_tokens) {
            diag.partial_tile_steps += 1;
        }
    }

    if model == CostModel::L1Pure {
        let mut dt = 0.0;
        for s in slices {
            let mut rem = s.n_tokens;
            let mut pos = s.start_pos;
            while rem > 0 {
                let n = rem.min(512);
                dt += n as f64 / evidence.rates(pos, c).0;
                pos += n;
                rem -= n;
            }
        }
        return dt;
    }

    // Hardware-calibrated cost model anchored to pp512 so u=512 reproduces T_512 exactly.
    let fixed_frac = match profile {
        Profile::Q => 0.18,
        Profile::N | Profile::N3 => 0.36,
    };
    let pp0 = rate_with_model(profile, evidence, 0, c, model).0;
    let fixed_ubatch_s = fixed_frac * (512.0 / pp0);

    let mut total_s = 0.0;
    if ub1_prompt_tokens > 0 {
        let mean_pos = slices.iter().map(|s| s.start_pos).sum::<usize>() / slices.len();
        let pp_d = rate_with_model(profile, evidence, mean_pos, c, model).0;
        let t512_d = 512.0 / pp_d;
        let marginal_s = (t512_d - fixed_ubatch_s).max(0.1 * t512_d) / 512.0;
        total_s += (ub1_prompt_tokens as f64) * marginal_s;
    }
    for ub in &ubatches {
        let u = ub.total_tokens;
        let pp_d = rate_with_model(profile, evidence, ub.mean_pos, c, model).0;
        let t512_d = 512.0 / pp_d;
        let marginal_s = (t512_d - fixed_ubatch_s).max(0.1 * t512_d) / 512.0;

        // C7 tile tail penalty: 64x32 for u<=32, nr1=64 for u>32, plus 128x64 boost at u>=128.
        let tile = if u <= 32 { 32 } else { 64 };
        let padded = u.div_ceil(tile) * tile;
        let waste = (padded as f64 / u as f64) - 1.0;
        let mut shape_mult = 1.0 + 0.35 * waste;
        if u > 32 && u < 128 {
            shape_mult *= 1.05;
        }

        // Collective dead-zone penalty on TP4.
        let pmr = hw.peer_min_rows();
        if hw.in_f32_oneshot_dead_zone(u) {
            shape_mult *= 1.29;
        } else if hw.tp_width > 2 && !hw.f32_oneshot && pmr > 32 && u + 8 >= pmr && u < pmr {
            shape_mult *= 1.12;
        }

        total_s += fixed_ubatch_s + (ub.prompt_tokens as f64) * marginal_s * shape_mult;
    }
    total_s
}

/// Replay a single worker subset under the requested L3/L4 scheduling policy.
pub fn replay_adaptive(
    jobs: &[Job],
    set: Jobs,
    width: u32,
    c: &Config,
    policy: SchedulePolicy,
    model: CostModel,
) -> Result<AdaptiveReplay, Error> {
    c.validate()?;
    if jobs.is_empty() || jobs.len() > 8 {
        return Err(Error::Invalid("adaptive replay requires 1..=8 jobs".into()));
    }
    if set == 0 || usize::from(set) >= (1usize << jobs.len()) {
        return Err(Error::Invalid("invalid job subset".into()));
    }
    if indices(set).any(|i| jobs[i].prompt == 0 || jobs[i].output == 0) {
        return Err(Error::Invalid(
            "job prompt and output counts must be positive".into(),
        ));
    }
    let first_idx = set.trailing_zeros() as usize;
    let profile = jobs[first_idx].profile;
    if indices(set).any(|i| jobs[i].profile != profile) {
        return Err(Error::Invalid("mixed profiles in worker subset".into()));
    }
    let evidence = profile
        .evidence(width)
        .ok_or_else(|| Error::Invalid(format!("unsupported width {width} for {profile:?}")))?;

    let mut hw = HardwareProfile::for_profile(profile, width);
    let (budget_ms, short_max, deep_ctx, isolate_short, fixed_chunk) = match policy {
        SchedulePolicy::StockFixed { chunk } => {
            if chunk == 0 {
                return Err(Error::Invalid("chunk must be positive".into()));
            }
            hw.max_chunk = chunk.min(hw.n_batch);
            hw.shape_snap = false;
            (0.0, 0, DEFAULT_DEEP_CTX_THRESHOLD, false, chunk)
        }
        SchedulePolicy::L2OneTurn { chunk, short_max } => {
            if chunk == 0 {
                return Err(Error::Invalid("chunk must be positive".into()));
            }
            hw.max_chunk = chunk.min(hw.n_batch);
            hw.shape_snap = false;
            (0.0, short_max, DEFAULT_DEEP_CTX_THRESHOLD, false, chunk)
        }
        SchedulePolicy::L3Budgeted {
            budget_ms,
            short_max,
            max_chunk,
        } => {
            if !(budget_ms.is_finite() && budget_ms > 0.0) || max_chunk == 0 {
                return Err(Error::Invalid(
                    "budget_ms and max_chunk must be positive".into(),
                ));
            }
            hw.max_chunk = max_chunk;
            hw.shape_snap = false;
            (
                budget_ms,
                short_max,
                DEFAULT_DEEP_CTX_THRESHOLD,
                false,
                max_chunk,
            )
        }
        SchedulePolicy::L3L4Adaptive {
            budget_ms,
            short_max,
            deep_ctx,
            max_chunk,
            isolate_short,
            shape_snap,
        } => {
            if !(budget_ms.is_finite() && budget_ms > 0.0) || max_chunk == 0 {
                return Err(Error::Invalid(
                    "budget_ms and max_chunk must be positive".into(),
                ));
            }
            hw.max_chunk = max_chunk;
            hw.shape_snap = shape_snap;
            (budget_ms, short_max, deep_ctx, isolate_short, max_chunk)
        }
    };

    let mut ctrl = StepController::new(hw.clone(), budget_ms);
    let ladder = ctrl.ladder.clone();
    let mut turns = Turns::default();

    // Base order matches server-context task->id arrival order.
    let mut base_order: Vec<usize> = indices(set).collect();
    base_order.sort_by(|&a, &b| jobs[a].arrival.total_cmp(&jobs[b].arrival).then(a.cmp(&b)));

    let mut t = 0.0_f64;
    let mut prompt_done = [0usize; 8];
    let mut decoded = [0usize; 8];
    let mut emissions = [Emission::default(); 8];
    let mut commit_times: [Vec<f64>; 8] = Default::default();
    let mut long_prefill_window: Option<(f64, f64)> = None;
    let long_job_idx = base_order.iter().copied().find(|&i| !jobs[i].interactive);

    let mut diag = AdaptiveDiagnostics {
        steps: 0,
        prompt_steps: 0,
        dead_zone_steps: 0,
        partial_tile_steps: 0,
        extra_ubatch_splits: 0,
        mixed_deep_batches: 0,
        short_promotions: 0,
        short_continuations: 0,
        rung_counts: BTreeMap::new(),
        long_elapsed_s: None,
        active_gap_during_long_s: None,
    };

    const MAX_STEPS: usize = 2_000_000;
    while base_order.iter().any(|&i| decoded[i] < jobs[i].output) {
        if diag.steps >= MAX_STEPS {
            return Err(Error::Limit(
                "adaptive replay exceeded 2000000 steps".into(),
            ));
        }

        // Advance time if no admitted job is ready yet.
        let any_ready = base_order
            .iter()
            .any(|&i| jobs[i].arrival <= t && decoded[i] < jobs[i].output);
        if !any_ready {
            let next = base_order
                .iter()
                .copied()
                .filter(|&i| decoded[i] < jobs[i].output)
                .map(|i| jobs[i].arrival)
                .fold(f64::INFINITY, f64::min);
            t = t.max(next);
            ctrl.on_sync();
            continue;
        }

        diag.steps += 1;

        // Active in-flight slots (arrived and not yet finished).
        let in_flight: Vec<usize> = base_order
            .iter()
            .copied()
            .filter(|&i| jobs[i].arrival <= t && decoded[i] < jobs[i].output)
            .collect();
        let n_active = in_flight.len();

        // Generating slots contribute 1 decode token each first (exact server-context order).
        let generating: Vec<usize> = in_flight
            .iter()
            .copied()
            .filter(|&i| prompt_done[i] == jobs[i].prompt && decoded[i] < jobs[i].output)
            .collect();
        let n_decode = generating.len();

        let sharing = n_active >= 2;
        let mut fill_order = in_flight.clone();
        let mut promoted_short = false;
        let mut promoted_continuing = false;
        let mut promoted_job: Option<usize> = None;
        if sharing && hw.n_batch > n_decode {
            match policy {
                SchedulePolicy::L2OneTurn { .. } => {
                    promoted_short = turns.order_l2(
                        &mut fill_order,
                        |_| true,
                        |&i| prompt_done[i] < jobs[i].prompt,
                        |&i| prompt_done[i] == 0 && jobs[i].prompt <= short_max,
                    );
                }
                SchedulePolicy::L3Budgeted { .. } | SchedulePolicy::L3L4Adaptive { .. } => {
                    let prev_first = fill_order
                        .iter()
                        .copied()
                        .find(|&i| prompt_done[i] < jobs[i].prompt);
                    promoted_short = turns.order_bounded(
                        &mut fill_order,
                        |_| true,
                        |&i| prompt_done[i] < jobs[i].prompt,
                        |&i| {
                            prompt_done[i] > 0
                                && prompt_done[i] < jobs[i].prompt
                                && jobs[i].prompt <= short_max
                        },
                        |&i| prompt_done[i] == 0 && jobs[i].prompt <= short_max,
                    );
                    if promoted_short {
                        let new_first = fill_order
                            .iter()
                            .copied()
                            .find(|&i| prompt_done[i] < jobs[i].prompt);
                        promoted_job = new_first;
                        if new_first != prev_first
                            && let Some(idx) = new_first
                            && prompt_done[idx] > 0
                        {
                            promoted_continuing = true;
                        }
                    }
                }
                SchedulePolicy::StockFixed { .. } => {}
            }
        } else {
            turns.cancel_promotion();
        }

        let seq_peel = sharing
            && n_decode > 0
            && hw.effective_split_kind() == SplitKind::EqualSequential
            && fill_order
                .iter()
                .copied()
                .find(|&i| prompt_done[i] < jobs[i].prompt)
                .is_some_and(|p| generating.iter().any(|&g| g + 1 == p));

        let plan = if sharing && ctrl.enabled() {
            ctrl.plan_prompt_budget(n_decode, true, seq_peel)
        } else {
            let cap = if sharing {
                fixed_chunk.min(hw.n_batch.saturating_sub(n_decode))
            } else {
                hw.n_batch.saturating_sub(n_decode)
            };
            BudgetPlan {
                prompt_tokens: cap,
                rung_idx: ctrl.rung_idx,
                target_rung: if ctrl.enabled() {
                    ctrl.current_rung()
                } else {
                    fixed_chunk
                },
            }
        };
        let rung = plan.target_rung;
        let prompt_cap = plan.prompt_tokens;

        if promoted_short {
            diag.short_promotions += 1;
            if promoted_continuing {
                diag.short_continuations += 1;
            }
        }

        // Fill prompt tokens up to prompt_cap (enforcing L4 short-prompt isolation if enabled).
        let mut slices: Vec<PromptSlice> = Vec::new();
        let mut prompt_added = 0usize;
        let mut batch_has_short = false;
        let mut batch_has_long = false;
        let mut batch_has_deep = false;
        let mut promoted_ran = false;
        let mut max_prompt_pos: Option<usize> = None;
        let mut newly_done_prompt: Vec<usize> = Vec::new();

        for &i in &fill_order {
            if prompt_added >= prompt_cap {
                break;
            }
            if prompt_done[i] >= jobs[i].prompt {
                continue;
            }
            let is_short = short_max > 0
                && jobs[i].prompt <= short_max
                && (deep_ctx == 0 || prompt_done[i] < deep_ctx);
            let rem = jobs[i].prompt - prompt_done[i];
            if sharing && isolate_short {
                let use_equal = hw.uses_split_equal();
                if batch_has_short && (!is_short || promoted_short || use_equal) {
                    continue;
                }
                if batch_has_long && is_short {
                    let room_left = prompt_cap - prompt_added;
                    if use_equal || batch_has_deep || deep_ctx == 0 || rem > room_left {
                        continue;
                    }
                }
            }
            let take = rem.min(prompt_cap - prompt_added);
            if take == 0 {
                break;
            }
            let start_pos = prompt_done[i];
            prompt_done[i] += take;
            prompt_added += take;
            if promoted_job == Some(i) {
                promoted_ran = true;
            }
            max_prompt_pos = Some(max_prompt_pos.map_or(start_pos, |m| m.max(start_pos)));
            if start_pos >= deep_ctx {
                batch_has_deep = true;
            }
            let has_more_after = prompt_done[i] < jobs[i].prompt;
            if !has_more_after {
                newly_done_prompt.push(i);
            }
            if is_short {
                batch_has_short = true;
            } else {
                batch_has_long = true;
            }
            slices.push(PromptSlice {
                job: i,
                start_pos,
                n_tokens: take,
                has_more_after,
            });
        }

        if promoted_short && !promoted_ran {
            turns.cancel_promotion();
        }
        if batch_has_short && batch_has_long {
            diag.mixed_deep_batches += 1;
        }
        if prompt_added > 0 {
            diag.prompt_steps += 1;
            if sharing {
                *diag.rung_counts.entry(rung).or_insert(0) += 1;
            }
        }

        // Compute step wall time: decode tokens + prompt ubatches.
        let t_start = t;
        let decode_s = if n_decode > 0 {
            let slowest = generating
                .iter()
                .map(|&i| {
                    1.0 / rate_with_model(profile, evidence, prompt_done[i] + decoded[i], c, model)
                        .1
                })
                .fold(0.0_f64, f64::max);
            slowest * (n_decode as f64).powf(1.0 - c.beta)
        } else {
            0.0
        };
        let prompt_s = step_prompt_cost(
            profile,
            evidence,
            &hw,
            c,
            model,
            sharing,
            &generating,
            &slices,
            &mut diag,
        );
        let dt_s = decode_s + prompt_s;
        t += dt_s;

        // Track long background prompt prefill interval for active-gap overlap measurement.
        if let Some(long_i) = long_job_idx
            && slices.iter().any(|s| s.job == long_i)
        {
            long_prefill_window = Some(match long_prefill_window {
                Some((lo, _)) => (lo, t),
                None => (t_start, t),
            });
        }

        // In server-context, slots that finish prompt OR generate a decode token produce logits (has_output).
        let has_output = n_decode > 0 || !newly_done_prompt.is_empty();

        // Feed synchronized step observation to closed-loop controller.
        if ctrl.enabled() {
            let pending = PendingStep {
                active: sharing && prompt_added > 0,
                rung_idx: plan.rung_idx,
                target_rung: rung,
                expected_prompt: plan.prompt_tokens,
                n_decode,
                n_prompt: prompt_added,
                prompt_pos: max_prompt_pos,
                isolated: batch_has_short && !batch_has_long,
            };
            ctrl.observe_step(pending, has_output, dt_s * 1000.0);
        }

        // Commit sampled tokens (both generating slots and slots whose prompt just finished).
        for &i in generating.iter().chain(newly_done_prompt.iter()) {
            let e = &mut emissions[i];
            if decoded[i] == 0 {
                e.job = i + 1;
                e.first_s = t;
            } else {
                e.max_gap_s = e.max_gap_s.max(t - e.last_s);
            }
            e.last_s = t;
            decoded[i] += 1;
            commit_times[i].push(t);
        }
    }

    let mut metrics = Metrics {
        end_s: t,
        ..Default::default()
    };
    for &i in &base_order {
        if jobs[i].interactive {
            metrics.max_ttft_s = metrics
                .max_ttft_s
                .max(emissions[i].first_s - jobs[i].arrival);
            metrics.max_gap_s = metrics.max_gap_s.max(emissions[i].max_gap_s);
        }
    }
    if let Some(long_i) = long_job_idx {
        diag.long_elapsed_s = Some(emissions[long_i].last_s - jobs[long_i].arrival);
        if let Some((lo, hi)) = long_prefill_window
            && let Some(&active_i) = base_order.iter().find(|&&i| jobs[i].interactive)
        {
            let ts = &commit_times[active_i];
            diag.active_gap_during_long_s = ts
                .windows(2)
                .filter(|w| w[0] < hi && w[1] > lo)
                .map(|w| w[1] - w[0])
                .reduce(f64::max);
        }
    }

    let total_out: usize = base_order.iter().map(|&i| jobs[i].output).sum();
    let score_s = metrics.score(c);
    let goodput_tps = total_out as f64 / metrics.end_s;
    let out_emissions = indices(set).map(|i| emissions[i]).collect();

    Ok(AdaptiveReplay {
        metrics,
        score_s,
        goodput_tps,
        emissions: out_emissions,
        ladder,
        diagnostics: diag,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice(job: usize, n_tokens: usize) -> PromptSlice {
        PromptSlice {
            job,
            start_pos: 0,
            n_tokens,
            has_more_after: true,
        }
    }

    #[test]
    fn physical_ubatches_match_split_equal_sequential_and_ubatch_cap() {
        // EqualUnified: peels 1 token when 0 < n_decode < n_ubatch, skips peel when n_decode >= n_ubatch.
        let mut hyb = HardwareProfile::for_profile(Profile::Q, 4);
        hyb.n_ubatch = 32;
        hyb.n_batch = 64;
        let (peeled, ubs) = build_physical_ubatches(&hyb, &[0], &[slice(1, 33)]);
        assert_eq!(peeled, 1);
        assert_eq!(ubs.len(), 1);
        assert_eq!(ubs[0].total_tokens, 32);

        let full_dec: Vec<usize> = (0..32).collect();
        let (peeled_full, ubs_full) = build_physical_ubatches(&hyb, &full_dec, &[slice(32, 32)]);
        assert_eq!(peeled_full, 0);
        assert_eq!(ubs_full.len(), 1);
        assert_eq!(ubs_full[0].total_tokens, 32);

        // When only 1 slot remains in ubatch 1 (n_decode = n_ubatch - 1), only the first slice peels.
        let dec31: Vec<usize> = (0..31).collect();
        let (peeled_cap, ubs_cap) =
            build_physical_ubatches(&hyb, &dec31, &[slice(31, 9), slice(32, 8)]);
        assert_eq!(peeled_cap, 1);
        assert_eq!(ubs_cap.len(), 1);
        assert_eq!(ubs_cap[0].total_tokens, 16);

        // EqualUnified with rollback tail (n_rs_seq=16 -> n_keep_tail=17): peeling from a 16-token
        // slice leaves 15 < 17, so split_equal defers the slice intact into ubatch 2 (0 peeled).
        let mut hyb_rs = HardwareProfile::for_profile(Profile::Q, 4);
        hyb_rs.n_rs_seq = 16;
        let (peeled_rs, ubs_rs) = build_physical_ubatches(&hyb_rs, &[0], &[slice(1, 16)]);
        assert_eq!(peeled_rs, 0);
        assert_eq!(ubs_rs.len(), 1);
        assert_eq!(ubs_rs[0].total_tokens, 16);

        // EqualSequential: non-adjacent prompt (job 3 with generating [0]) MUST NOT peel.
        let mut seq = HardwareProfile::for_profile(Profile::Q, 4);
        seq.is_recurrent = true;
        seq.n_ubatch = 512;
        seq.n_batch = 1024;
        assert_eq!(seq.effective_split_kind(), SplitKind::EqualSequential);
        let (peeled_no, ubs_no) = build_physical_ubatches(&seq, &[0], &[slice(3, 128)]);
        assert_eq!(peeled_no, 0);
        assert_eq!(ubs_no.len(), 1);
        assert_eq!(ubs_no[0].total_tokens, 128);

        // EqualSequential: adjacent prompt (job 1 with generating [0]) peels 1 token when n_decode < n_ubatch.
        let (peeled_yes, ubs_yes) = build_physical_ubatches(&seq, &[0], &[slice(1, 129)]);
        assert_eq!(peeled_yes, 1);
        assert_eq!(ubs_yes.len(), 1);
        assert_eq!(ubs_yes[0].total_tokens, 128);

        // EqualSequential: contiguous generating 0..32 fills n_ubatch=32, disabling peel for job 32.
        seq.n_ubatch = 32;
        let (peeled_ge, ubs_ge) = build_physical_ubatches(&seq, &full_dec, &[slice(32, 32)]);
        assert_eq!(peeled_ge, 0);
        assert_eq!(ubs_ge.len(), 1);
        assert_eq!(ubs_ge[0].total_tokens, 32);

        // EqualSequential: non-adjacent slices (job 1 and job 3) peel only job 1 and split into 2 ubatches.
        seq.n_ubatch = 512;
        let (peeled_nonadj, ubs_nonadj) =
            build_physical_ubatches(&seq, &[0], &[slice(1, 65), slice(3, 64)]);
        assert_eq!(peeled_nonadj, 1);
        assert_eq!(ubs_nonadj.len(), 2);
        assert_eq!(ubs_nonadj[0].total_tokens, 64);
        assert_eq!(ubs_nonadj[1].total_tokens, 64);

        // EqualSequential: out-of-order slices [job 1, job 3, job 2] with generating [0]:
        // split_equal skips job 3 without breaking, so BOTH job 1 and job 2 peel cleanly.
        let (peeled_gap, ubs_gap) =
            build_physical_ubatches(&seq, &[0], &[slice(1, 65), slice(3, 64), slice(2, 65)]);
        assert_eq!(peeled_gap, 2);
        assert_eq!(ubs_gap.len(), 2);
        assert_eq!(ubs_gap[0].total_tokens, 128);
        assert_eq!(ubs_gap[1].total_tokens, 64);

        // EqualSequential: second slice peels even when first slice does not (gen=[1], slices=[0, 2]).
        let (peeled_second, ubs_second) =
            build_physical_ubatches(&seq, &[1], &[slice(0, 64), slice(2, 65)]);
        assert_eq!(peeled_second, 1);
        assert_eq!(ubs_second.len(), 2);
        assert_eq!(ubs_second[0].total_tokens, 64);
        assert_eq!(ubs_second[1].total_tokens, 64);

        // EqualSequential: non-contiguous decoders [0, 2] peel both [1, 3] across two decode ubatches.
        let (peeled_multi_dec, ubs_multi_dec) =
            build_physical_ubatches(&seq, &[0, 2], &[slice(1, 65), slice(3, 65)]);
        assert_eq!(peeled_multi_dec, 2);
        assert_eq!(ubs_multi_dec.len(), 2);
        assert_eq!(ubs_multi_dec[0].total_tokens, 64);
        assert_eq!(ubs_multi_dec[1].total_tokens, 64);

        // EqualSequential: adjacent slices (job 1 and job 2) both peel and share a single ubatch.
        let (peeled_adj, ubs_adj) =
            build_physical_ubatches(&seq, &[0], &[slice(1, 65), slice(2, 65)]);
        assert_eq!(peeled_adj, 2);
        assert_eq!(ubs_adj.len(), 1);
        assert_eq!(ubs_adj[0].total_tokens, 128);
    }
}
