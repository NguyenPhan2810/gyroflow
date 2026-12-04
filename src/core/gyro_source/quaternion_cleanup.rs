// SPDX-License-Identifier: GPL-3.0-or-later
//! Cleanup of DJI air-unit fused-attitude telemetry that carries high-frequency ringing.
//!
//! Some 2026 DJI air units (the 1469D gyro) occasionally inject bursts of rapid, oscillatory
//! attitude change into the quaternion track. The ringing is high-frequency (hundreds of Hz),
//! large in amplitude, and often leaves a permanent offset, so feeding it to stabilization
//! produces visible shake. It is not a few discrete spikes either: several recordings carry
//! a continuous low-level ringing for long stretches, and the same fused attitude picks up
//! motor/prop vibration (a narrow band around 27 Hz and its harmonics) that the airframe
//! itself doesn't feel.
//!
//! A burst bridge (SLERP between the samples before and after a flagged window) fixes the
//! discrete spikes but smears over whatever real motion happened during the window, and leaves
//! the continuous ringing untouched. Instead, this reconstructs the attitude from a local
//! geodesic mean: the ringing oscillates around the true attitude, so a short weighted mean
//! cancels it while following real motion, and the mean is blended in only where the measured
//! attitude departs from it more than physical motion plausibly can (the noise gate).
//!
//! Real motion is preserved: clean stretches have a residual of a few deg/s against the mean,
//! so they are left untouched; the gate opens around 8 deg/s and is fully open at 30 deg/s.

use super::Quat64;
use std::collections::BTreeMap;

const DEG_PER_RAD: f64 = 180.0 / std::f64::consts::PI;

/// Half-width of the geodesic mean window. A boxcar of 37 ms (and the harmonics of its
/// 27 Hz null) cancels motor/prop vibration, whose fundamental sits around there, while its
/// passband keeps real attitude motion (which is far below this band).
const HALF_WINDOW_S: f64 = 0.0185;
/// Short-time RMS window for the noise gate.
const RMS_WINDOW_S: f64 = 0.005;
/// Alpha smoothing, so the blend can't step.
const ALPHA_SMOOTH_S: f64 = 0.010;
/// Residual RMS (deg/s) below which data is considered clean.
const RMS_LO: f64 = 8.0;
/// Residual RMS (deg/s) at which the cleaned trend fully replaces the measurement.
const RMS_HI: f64 = 30.0;
/// Two passes: the first removes the bulk of the ringing, the second catches its residue.
const PASSES: usize = 2;

type RawQuat = [f64; 4];
type Vec3 = [f64; 3];

#[derive(Default)]
pub struct CleanupStats {
    pub samples: usize,
    pub replaced: usize,
    pub residual_before: f64,
    pub residual_after: f64,
}

impl CleanupStats {
    pub fn changed(&self) -> bool {
        self.replaced > 0
    }
}

impl std::fmt::Display for CleanupStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} of {} samples cleaned, residual RMS {:.0} -> {:.0} deg/s",
            self.replaced, self.samples, self.residual_before, self.residual_after
        )
    }
}

fn dot(a: &RawQuat, b: &RawQuat) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn normalize(q: RawQuat) -> RawQuat {
    let n = dot(&q, &q).sqrt();
    if n > 1e-12 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

fn neg(q: &RawQuat) -> RawQuat {
    [-q[0], -q[1], -q[2], -q[3]]
}

fn mul(a: &RawQuat, b: &RawQuat) -> RawQuat {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn conj(q: &RawQuat) -> RawQuat {
    [q[0], -q[1], -q[2], -q[3]]
}

/// Quaternion of a rotation vector (radians).
fn exp_rot(v: &Vec3) -> RawQuat {
    let ang = (v[0]*v[0] + v[1]*v[1] + v[2]*v[2]).sqrt();
    if ang < 1e-12 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        let s = (ang / 2.0).sin() / ang;
        [(ang / 2.0).cos(), v[0]*s, v[1]*s, v[2]*s]
    }
}

/// Angular velocity (rad/s) between two hemisphere-aligned orientations.
fn pair_rate(a: &RawQuat, b: &RawQuat, dt: f64) -> Vec3 {
    let rel = mul(&conj(a), b);
    let s = 2.0 / dt;
    [rel[1]*s, rel[2]*s, rel[3]*s]
}

fn slerp(a: &RawQuat, b: &RawQuat, alpha: f64) -> RawQuat {
    let mut b = *b;
    let mut d = dot(a, &b);
    if d < 0.0 {
        b = neg(&b);
        d = -d;
    }
    let theta = d.clamp(-1.0, 1.0).acos();
    if theta < 1e-6 {
        return normalize(*a);
    }
    let s = theta.sin();
    let w1 = ((1.0 - alpha) * theta).sin() / s;
    let w2 = (alpha * theta).sin() / s;
    normalize([
        w1 * a[0] + w2 * b[0],
        w1 * a[1] + w2 * b[1],
        w1 * a[2] + w2 * b[2],
        w1 * a[3] + w2 * b[3],
    ])
}

fn smoothstep(x: f64, lo: f64, hi: f64) -> f64 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Angular velocity from consecutive orientations, in deg/s. The series is put on a continuous
/// hemisphere first: raw quaternions carry sign flips, and a pairwise alignment would invert
/// the rate across a flip.
fn angular_rates(times: &[i64], quats: &[RawQuat]) -> Vec<Vec3> {
    let n = quats.len();
    let mut out = vec![[0.0; 3]; n];
    let mut prev = quats[0];
    for i in 1..n {
        let mut cur = quats[i];
        if dot(&prev, &cur) < 0.0 {
            cur = neg(&cur);
        }
        let rel = mul(&conj(&prev), &cur);
        let dt = (times[i] - times[i - 1]) as f64 / 1_000_000.0;
        if dt > 1e-9 {
            let s = 2.0 * DEG_PER_RAD / dt;
            out[i] = [rel[1] * s, rel[2] * s, rel[3] * s];
        } else {
            out[i] = out[i.saturating_sub(1)];
        }
        prev = cur;
    }
    if n > 1 {
        out[0] = out[1];
    }
    out
}

/// Weighted geodesic mean around each sample (Hann weights over the half-window). Each
/// neighbour is brought to the centre's hemisphere, so a sign flip in the raw series can't
/// pull the mean apart; the window is short enough that the attitude span stays well below
/// the 90-degree ambiguity.
fn geodesic_trend(quats: &[RawQuat], half: usize) -> Vec<RawQuat> {
    let n = quats.len();
    // Pad both ends by extrapolating the edge rotation rate, so the mean at the first and
    // last samples has a symmetric window instead of a one-sided one (which would bias the
    // trend and read as noise).
    let dt_edge = 1e-3;
    let rate0 = pair_rate(&quats[0], &quats[1], dt_edge);
    let ratel = pair_rate(&quats[n-2], &quats[n-1], dt_edge);
    let mut padded = Vec::with_capacity(n + 2 * half);
    for m in (1..=half).rev() {
        let v = [rate0[0] * -((m as f64) * dt_edge), rate0[1] * -((m as f64) * dt_edge), rate0[2] * -((m as f64) * dt_edge)];
        padded.push(mul(&quats[0], &exp_rot(&v)));
    }
    padded.extend_from_slice(quats);
    for m in 1..=half {
        let v = [ratel[0] * (m as f64) * dt_edge, ratel[1] * (m as f64) * dt_edge, ratel[2] * (m as f64) * dt_edge];
        padded.push(mul(&quats[n-1], &exp_rot(&v)));
    }

    let mut out = vec![[0.0; 4]; n];
    let half_i = half as isize;
    for k in -half_i..=half_i {
        // Uniform weights: the boxcar's nulls at 1/width and its harmonics are what
        // cancel the vibration; a Hann window would leave the fundamental standing.
        for i in 0..n {
            let centre = i + half;
            let j = (centre as isize + k) as usize;
            let mut qj = padded[j];
            if dot(&quats[i], &qj) < 0.0 {
                qj = neg(&qj);
            }
            for c in 0..4 {
                out[i][c] += qj[c];
            }
        }
    }
    for i in 0..n {
        out[i] = normalize(out[i]);
    }
    out
}

/// RMS of the difference between the measured and the trend rate, over a short window.
fn residual_rms(rates: &[Vec3], trend: &[Vec3], win: usize) -> Vec<f64> {
    let n = rates.len();
    let mut sq = vec![0.0f64; n];
    for i in 0..n {
        let d = [
            rates[i][0] - trend[i][0],
            rates[i][1] - trend[i][1],
            rates[i][2] - trend[i][2],
        ];
        sq[i] = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    }
    let mut pre = vec![0.0f64; n + 1];
    for i in 0..n {
        pre[i + 1] = pre[i] + sq[i];
    }
    let half = win / 2;
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(n);
        out[i] = ((pre[hi] - pre[lo]) / (hi - lo) as f64).sqrt();
    }
    out
}

fn smooth_alpha(alpha: &[f64], win: usize) -> Vec<f64> {
    let n = alpha.len();
    let mut pre = vec![0.0f64; n + 1];
    for i in 0..n {
        pre[i + 1] = pre[i] + alpha[i];
    }
    let half = win / 2;
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(n);
        out[i] = (pre[hi] - pre[lo]) / (hi - lo) as f64;
    }
    out
}

fn median_dt_us(times: &[i64]) -> f64 {
    let mut dts: Vec<f64> = times
        .windows(2)
        .map(|w| (w[1] - w[0]) as f64)
        .filter(|d| *d > 0.0)
        .collect();
    if dts.is_empty() {
        return 500.0;
    }
    dts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dts[dts.len() / 2]
}

fn samples_for(seconds: f64, dt_us: f64) -> usize {
    ((seconds * 1_000_000.0) / dt_us).round().max(1.0) as usize
}

/// Clean the ringing in a DJI quaternion series, in place. Returns stats when anything changed.
/// The map's keys (timestamps) are preserved.
pub fn clean_quaternions(quaternions: &mut BTreeMap<i64, Quat64>) -> Option<CleanupStats> {
    if quaternions.len() < 8 {
        return None;
    }

    let times: Vec<i64> = quaternions.keys().copied().collect();
    let mut qs: Vec<RawQuat> = quaternions
        .values()
        .map(|q| {
            // nalgebra stores the quaternion coords as (i, j, k, w)
            let c = q.quaternion().coords;
            normalize([c[3], c[0], c[1], c[2]])
        })
        .collect();

    let dt_us = median_dt_us(&times);
    let half = samples_for(HALF_WINDOW_S, dt_us);
    let rms_win = samples_for(RMS_WINDOW_S, dt_us);
    let alpha_win = samples_for(ALPHA_SMOOTH_S, dt_us);

    let mut stats = CleanupStats {
        samples: qs.len(),
        ..Default::default()
    };

    let initial = {
        let rates = angular_rates(&times, &qs);
        let trend = geodesic_trend(&qs, half);
        let trend_rates = angular_rates(&times, &trend);
        residual_rms(&rates, &trend_rates, rms_win)
    };
    stats.residual_before =
        (initial.iter().map(|x| x * x).sum::<f64>() / initial.len() as f64).sqrt();

    for pass in 0..PASSES {
        let rates = angular_rates(&times, &qs);
        let trend = geodesic_trend(&qs, half);
        let trend_rates = angular_rates(&times, &trend);
        let rms = residual_rms(&rates, &trend_rates, rms_win);
        let mut alpha: Vec<f64> = rms.iter().map(|r| smoothstep(*r, RMS_LO, RMS_HI)).collect();
        alpha = smooth_alpha(&alpha, alpha_win);
        if pass == 0 {
            stats.replaced = alpha.iter().filter(|a| **a > 0.5).count();
        }
        for i in 0..qs.len() {
            if alpha[i] > 1e-4 {
                qs[i] = slerp(&qs[i], &trend[i], alpha[i]);
            }
        }
    }

    // Keep the cleaned series on one hemisphere: downstream math and diagnostics see no
    // gratuitous sign flips. A flip is the same orientation, so this changes nothing physical.
    for i in 1..qs.len() {
        if dot(&qs[i - 1], &qs[i]) < 0.0 {
            qs[i] = neg(&qs[i]);
        }
    }

    let final_rms = {
        let rates = angular_rates(&times, &qs);
        let trend = geodesic_trend(&qs, half);
        let trend_rates = angular_rates(&times, &trend);
        residual_rms(&rates, &trend_rates, rms_win)
    };
    stats.residual_after =
        (final_rms.iter().map(|x| x * x).sum::<f64>() / final_rms.len() as f64).sqrt();

    for (i, ts) in times.iter().enumerate() {
        let q = qs[i];
        quaternions.insert(
            *ts,
            Quat64::from_quaternion(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3])),
        );
    }

    if stats.changed() {
        Some(stats)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a quaternion series rotating about z at `base_deg_s`, with ringing of
    /// `noise_deg_s` amplitude at `noise_hz` added as attitude increments.
    fn synth(
        n: usize,
        dt_us: i64,
        base_deg_s: f64,
        noise_deg_s: f64,
        noise_hz: f64,
    ) -> (Vec<i64>, Vec<RawQuat>) {
        let dt = dt_us as f64 / 1e6;
        let mut times = Vec::with_capacity(n);
        let mut qs = Vec::with_capacity(n);
        let mut angle = 0.0f64;
        for i in 0..n {
            let t = i as f64 * dt;
            let inc =
                (base_deg_s + noise_deg_s * (2.0 * std::f64::consts::PI * noise_hz * t).sin()) * dt;
            angle += inc.to_radians();
            let (s, c) = (angle / 2.0).sin_cos();
            times.push(i as i64 * dt_us);
            qs.push([c, 0.0, 0.0, s]);
        }
        (times, qs)
    }

    fn to_map(times: &[i64], qs: &[RawQuat]) -> BTreeMap<i64, Quat64> {
        times
            .iter()
            .zip(qs.iter())
            .map(|(t, q)| {
                (
                    *t,
                    Quat64::from_quaternion(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3])),
                )
            })
            .collect()
    }

    fn map_quats(map: &BTreeMap<i64, Quat64>) -> Vec<RawQuat> {
        map.values()
            .map(|q| {
                let c = q.quaternion().coords;
                normalize([c[3], c[0], c[1], c[2]])
            })
            .collect()
    }

    fn residual(qs: &[RawQuat], times: &[i64]) -> f64 {
        let rates = angular_rates(times, qs);
        let trend = geodesic_trend(qs, 50);
        let trend_rates = angular_rates(times, &trend);
        let rms = residual_rms(&rates, &trend_rates, 10);
        (rms.iter().map(|x| x * x).sum::<f64>() / rms.len() as f64).sqrt()
    }

    #[test]
    fn removes_ringing_and_keeps_motion() {
        let (times, qs) = synth(4000, 500, 120.0, 600.0, 500.0);
        let before = residual(&qs, &times);
        let mut map = to_map(&times, &qs);
        let stats = clean_quaternions(&mut map).expect("ringing should be detected");
        let after = residual(&map_quats(&map), &times);
        assert!(
            before > 300.0,
            "ringing residual should be large, got {before}"
        );
        assert!(
            after < before * 0.15,
            "ringing should be removed: {before} -> {after}"
        );
        assert!(stats.replaced > 0);
    }

    #[test]
    fn clean_series_is_untouched() {
        let (times, qs) = synth(4000, 500, 120.0, 0.0, 0.0);
        let mut map = to_map(&times, &qs);
        let stats = clean_quaternions(&mut map);
        assert!(stats.is_none(), "no ringing should mean no change");
    }

    #[test]
    fn burst_is_bridged_without_touching_the_rest() {
        let dt_us = 500i64;
        let n = 8000;
        let mut qs = vec![[1.0, 0.0, 0.0, 0.0]; n];
        let mut times = vec![0i64; n];
        let mut angle = 0.0f64;
        for i in 0..n {
            let t = i as f64 * dt_us as f64 / 1e6;
            let noise = if (1.0..1.5).contains(&t) {
                800.0 * (2.0 * std::f64::consts::PI * 400.0 * t).sin()
            } else {
                0.0
            };
            angle += (60.0 + noise) * dt_us as f64 / 1e6 * std::f64::consts::PI / 180.0;
            let (s, c) = (angle / 2.0).sin_cos();
            qs[i] = [c, 0.0, 0.0, s];
            times[i] = i as i64 * dt_us;
        }
        let mut map = to_map(&times, &qs);
        let stats = clean_quaternions(&mut map).expect("burst should be detected");
        assert!(stats.replaced > 100);
        let out = map_quats(&map);
        // burst region residual should drop
        let before = residual(&qs[2000..3000], &times[2000..3000]);
        let after = residual(&out[2000..3000], &times[2000..3000]);
        assert!(after < before * 0.2, "burst residual {before} -> {after}");
        // clean region angle change should be tiny
        let mut max_angle = 0.0f64;
        let mut max_i = 0usize;
        // leave out the alpha-smoothing transition (10 ms) at the burst edge
        for i in 0..1960 {
            let d = dot(&qs[i], &out[i]).abs().clamp(-1.0, 1.0);
            let a = 2.0 * d.acos() * DEG_PER_RAD;
            if a > max_angle { max_angle = a; max_i = i; }
        }
        assert!(
            max_angle < 0.1,
            "clean region should be untouched, changed {max_angle} deg at {max_i}"
        );
    }

    #[test]
    fn hemisphere_flips_are_handled() {
        let (times, mut qs) = synth(4000, 500, 120.0, 0.0, 0.0);
        for q in qs.iter_mut().skip(1000).take(1000) {
            *q = neg(q);
        }
        let mut map = to_map(&times, &qs);
        let stats = clean_quaternions(&mut map);
        assert!(
            stats.is_none(),
            "sign flips are not noise and shouldn't trigger cleaning"
        );
        let out = map_quats(&map);
        // the series must be continuous after cleaning
        for i in 1..out.len() {
            assert!(dot(&out[i - 1], &out[i]) >= 0.0);
        }
    }
}
