// SPDX-License-Identifier: GPL-3.0-or-later
//! Cleanup of DJI air-unit fused-attitude telemetry that carries motor vibration and ringing.
//!
//! Some 2026 DJI air units (the 1469D gyro) inject noise into their quaternion track: bursts
//! of rapid oscillatory change, and a continuous vibration band that the airframe itself
//! doesn't feel. It is not only the fundamental: recordings show energy spread from a few Hz
//! up to the sample rate, and feeding it to stabilization turns the noise into visible shake
//! (the stabilizer counters motion the camera never made).
//!
//! The footage is the ground truth: in the affected stretches the raw video's own high-
//! frequency rotation is a fraction of what the gyro reports, so the noise is removed by a
//! zero-phase low-pass at the vibration edge on the quaternion series. The edge is learned from
//! the recording and cached per camera/drone: the real attitude motion below it (pans, turbulence,
//! the airframe's wobble) passes untouched, and the vibration and ringing above it are cancelled.
//!
//! Clean series (residual of a few deg/s) are left as they are: the cleanup only rewrites
//! the series when it actually reduces the high-frequency residual.

use super::Quat64;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The adaptive cutoff's range: the vibration edge is learned per device from the recording, not
/// fixed for every camera. The floor is the top of the camera's real motion band (pans, wind and
/// propwash turbulence, the airframe's wobble); a lower cutoff would remove motion the stabilizer
/// needs, and the stabilization would stop working. Above the ceiling is vibration.
const MIN_CUTOFF_HZ: f64 = 5.0;
/// The camera's real motion ends here; everything below the shelf's lower edge keeps full gain.
const SHELF_LOW_HZ: f64 = 1.75;
/// Gain on the 2-5 Hz band. The attitude track carries about 1.4x the camera's actual rotation
/// there (measured against the footage), so it is scaled down instead of deleted: the real
/// motion stays, and the stabilizer's phantom correction in that band shrinks.
const SHELF_GAIN: f64 = 0.3;
const MAX_CUTOFF_HZ: f64 = 10.0;
/// A cutoff is above the vibration edge when what it removes is this small: only vibration and
/// ringing are left above it, while the camera's real motion (pans, turbulence, wobble) stays.
const VIBRATION_ANGLE_LIMIT: f64 = 0.9;
/// Padding samples for the zero-phase filter's edges (linear extrapolation).
const LP_PAD_SAMPLES: usize = 16000;
/// The cleanup only rewrites the series when the residual drops meaningfully.
const MEANINGFUL_BEFORE: f64 = 8.0;
const MEANINGFUL_RATIO: f64 = 0.5;

const DEG_PER_RAD: f64 = 180.0 / std::f64::consts::PI;

type RawQuat = [f64; 4];
type Vec3 = [f64; 3];

#[derive(Default)]
pub struct CleanupStats {
    pub samples: usize,
    pub replaced: usize,
    pub residual_before: f64,
    pub residual_after: f64,
    pub cutoff_hz: f64,
}

impl CleanupStats {
    pub fn changed(&self) -> bool {
        self.residual_before > MEANINGFUL_BEFORE
            && self.residual_after < self.residual_before * MEANINGFUL_RATIO
    }
}

impl std::fmt::Display for CleanupStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} of {} samples cleaned at {:.1} Hz, residual RMS {:.0} -> {:.0} deg/s",
            self.replaced, self.samples, self.cutoff_hz, self.residual_before, self.residual_after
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
    let ang = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if ang < 1e-12 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        let s = (ang / 2.0).sin() / ang;
        [(ang / 2.0).cos(), v[0] * s, v[1] * s, v[2] * s]
    }
}

/// Angular velocity (rad/s) between two hemisphere-aligned orientations.
fn pair_rate(a: &RawQuat, b: &RawQuat, dt: f64) -> Vec3 {
    let rel = mul(&conj(a), b);
    let s = 2.0 / dt;
    [rel[1] * s, rel[2] * s, rel[3] * s]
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

/// Weighted geodesic mean around each sample (boxcar weights over the half-window). Used only
/// to measure the high-frequency residual of the series, not to clean it.
fn geodesic_trend(quats: &[RawQuat], half: usize) -> Vec<RawQuat> {
    let n = quats.len();
    let dt_edge = 1e-3;
    let rate0 = pair_rate(&quats[0], &quats[1], dt_edge);
    let ratel = pair_rate(&quats[n - 2], &quats[n - 1], dt_edge);
    let mut padded = Vec::with_capacity(n + 2 * half);
    for m in (1..=half).rev() {
        let v = [
            rate0[0] * -((m as f64) * dt_edge),
            rate0[1] * -((m as f64) * dt_edge),
            rate0[2] * -((m as f64) * dt_edge),
        ];
        padded.push(mul(&quats[0], &exp_rot(&v)));
    }
    padded.extend_from_slice(quats);
    for m in 1..=half {
        let v = [
            ratel[0] * (m as f64) * dt_edge,
            ratel[1] * (m as f64) * dt_edge,
            ratel[2] * (m as f64) * dt_edge,
        ];
        padded.push(mul(&quats[n - 1], &exp_rot(&v)));
    }

    let mut out = vec![[0.0; 4]; n];
    let half_i = half as isize;
    for k in -half_i..=half_i {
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

/// RBJ second-order Butterworth low-pass coefficients.
fn biquad_lowpass(fc: f64, fs: f64) -> ([f64; 3], [f64; 3]) {
    let w = 2.0 * std::f64::consts::PI * fc / fs;
    let (sw, cw) = w.sin_cos();
    let alpha = sw / 2.0f64.sqrt();
    let a0 = 1.0 + alpha;
    let b = [
        (1.0 - cw) / 2.0 / a0,
        (1.0 - cw) / a0,
        (1.0 - cw) / 2.0 / a0,
    ];
    let a = [1.0, -2.0 * cw / a0, (1.0 - alpha) / a0];
    (b, a)
}

/// Forward-backward (zero-phase) application of a biquad.
fn filtfilt(sig: &[f64], b: &[f64; 3], a: &[f64; 3]) -> Vec<f64> {
    let run = |input: &[f64]| -> Vec<f64> {
        let mut y = vec![0.0f64; input.len()];
        // Warm-start the state at the first sample: a zero state turns the series' own value into a
        // step, whose tail would leak into the first real samples as a false rotation.
        let x0 = *input.first().unwrap_or(&0.0);
        let (mut x1, mut x2, mut y1, mut y2) = (x0, x0, x0, x0);
        for (i, v) in input.iter().enumerate() {
            let o = b[0] * v + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2;
            x2 = x1;
            x1 = *v;
            y2 = y1;
            y1 = o;
            y[i] = o;
        }
        y
    };

    let fwd = run(sig);
    let mut rev: Vec<f64> = fwd.iter().rev().copied().collect();
    rev = run(&rev);
    rev.reverse();
    rev
}

/// Zero-phase low-pass of a quaternion series (components filtered on a continuous hemisphere).
/// Both ends are padded by continuing the edge rotation rate, so the filter settles with the
/// series' own motion instead of a linear approximation of the quaternion components.
fn lowpass_quats(quats: &[RawQuat], fs: f64, cutoff: f64) -> Vec<RawQuat> {
    let n = quats.len();
    let mut qa = quats.to_vec();
    for i in 1..n {
        if dot(&qa[i - 1], &quats[i]) < 0.0 {
            qa[i] = neg(&quats[i]);
        }
    }
    let pad = LP_PAD_SAMPLES.min(n.saturating_sub(1)).max(1);
    let dt_edge = 1.0 / fs;
    let rate0 = pair_rate(&qa[0], &qa[1], dt_edge);
    let ratel = pair_rate(&qa[n - 2], &qa[n - 1], dt_edge);
    let mut padded = Vec::with_capacity(n + 2 * pad);
    for m in (1..=pad).rev() {
        let v = [
            rate0[0] * -((m as f64) * dt_edge),
            rate0[1] * -((m as f64) * dt_edge),
            rate0[2] * -((m as f64) * dt_edge),
        ];
        padded.push(mul(&qa[0], &exp_rot(&v)));
    }
    padded.extend_from_slice(&qa);
    for m in 1..=pad {
        let v = [
            ratel[0] * (m as f64) * dt_edge,
            ratel[1] * (m as f64) * dt_edge,
            ratel[2] * (m as f64) * dt_edge,
        ];
        padded.push(mul(&qa[n - 1], &exp_rot(&v)));
    }

    let (b, a) = biquad_lowpass(cutoff, fs);
    let mut out = vec![[0.0; 4]; n];
    for c in 0..4 {
        let col: Vec<f64> = padded.iter().map(|q| q[c]).collect();
        let filtered = filtfilt(&col, &b, &a);
        for i in 0..n {
            out[i][c] = filtered[pad + i];
        }
    }
    for i in 0..n {
        out[i] = normalize(out[i]);
    }
    out
}

/// Attenuate the 2-5 Hz band by `gain` while keeping everything below `low_hz` intact. The
/// edge low-pass has already removed the vibration above the cutoff; this only scales the
/// band between the real motion and the edge.
fn shelf_quats(quats: &[RawQuat], fs: f64, low_hz: f64, gain: f64) -> Vec<RawQuat> {
    let low = lowpass_quats(quats, fs, low_hz);
    let mut out = Vec::with_capacity(quats.len());
    for i in 0..quats.len() {
        let mut q = [0.0f64; 4];
        for c in 0..4 {
            q[c] = gain * quats[i][c] + (1.0 - gain) * low[i][c];
        }
        out.push(normalize(q));
    }
    out
}

/// The jelly fix stream: the camera's real intra-frame motion, scaled to what the footage shows.
/// The attitude overreports it (~0.7 of the video at 2-5 Hz, ~0.4 above 5 Hz); the jelly correction
/// needs that real motion, not the phantom vibration, so the stream is 1 below 2 Hz, 0.7 at 2-5,
/// and 0.4 above. The main stabilization uses the 0.3 shelf separately; this stream is physical.
pub fn filter_map_jelly(quaternions: &BTreeMap<i64, Quat64>) -> BTreeMap<i64, Quat64> {
    if quaternions.len() < 8 { return quaternions.clone(); }
    let times: Vec<i64> = quaternions.keys().copied().collect();
    let qs: Vec<RawQuat> = quaternions.values().map(|q| {
        let c = q.quaternion().coords;
        normalize([c[3], c[0], c[1], c[2]])
    }).collect();
    let dt_us = median_dt_us(&times);
    let fs = 1_000_000.0 / dt_us;
    let low2 = lowpass_quats(&qs, fs, 2.0);
    let low5 = lowpass_quats(&qs, fs, 5.0);
    let low60 = lowpass_quats(&qs, fs, 60.0);
    let mut series = Vec::with_capacity(qs.len());
    for i in 0..qs.len() {
        let mut q = [0.0f64; 4];
        for c in 0..4 {
            q[c] = 0.4 * low60[i][c] + 0.3 * low5[i][c] + 0.3 * low2[i][c];
        }
        series.push(normalize(q));
    }
    for i in 1..series.len() {
        if dot(&series[i - 1], &series[i]) < 0.0 { series[i] = neg(&series[i]); }
    }
    times.iter().zip(series.iter()).map(|(ts, q)| {
        (*ts, Quat64::from_quaternion(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3])))
    }).collect()
}

/// The same orientations filtered at `cutoff`, for the rolling shutter correction: it needs the
/// camera's intra-frame motion, which the stabilization's lower cutoff removes (the jelly fix).
pub fn filter_map(quaternions: &BTreeMap<i64, Quat64>, cutoff: f64) -> BTreeMap<i64, Quat64> {
    if quaternions.len() < 8 { return quaternions.clone(); }
    let times: Vec<i64> = quaternions.keys().copied().collect();
    let qs: Vec<RawQuat> = quaternions.values().map(|q| {
        let c = q.quaternion().coords;
        normalize([c[3], c[0], c[1], c[2]])
    }).collect();
    let dt_us = median_dt_us(&times);
    let fs = 1_000_000.0 / dt_us;
    let mut series = lowpass_quats(&qs, fs, cutoff);
    for i in 1..series.len() {
        if dot(&series[i - 1], &series[i]) < 0.0 { series[i] = neg(&series[i]); }
    }
    times.iter().zip(series.iter()).map(|(ts, q)| {
        (*ts, Quat64::from_quaternion(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3])))
    }).collect()
}

/// The angle the cutoff would remove from the attitude, over the samples the filter's edges
/// don't reach. This is the recording's own evidence of where real motion ends and vibration
/// begins.
fn removed_angle_rms(quats: &[RawQuat], fs: f64, cutoff: f64) -> f64 {
    let filtered = lowpass_quats(quats, fs, cutoff);
    let n = quats.len();
    let pad = LP_PAD_SAMPLES.min(n / 4);
    let mut sum = 0.0;
    for i in pad..n - pad {
        let d = dot(&quats[i], &filtered[i]).abs().clamp(-1.0, 1.0);
        let a = 2.0 * d.acos();
        sum += a * a;
    }
    (sum / (n - 2 * pad) as f64).sqrt() * DEG_PER_RAD
}

/// The lowest cutoff above which the attitude carries only sub-degree motion: the vibration.
/// Everything below it (pans, turbulence, the airframe's wobble) is left for the stabilizer.
fn adaptive_cutoff(quats: &[RawQuat], fs: f64) -> f64 {
    let mut cutoff = MIN_CUTOFF_HZ;
    while cutoff <= MAX_CUTOFF_HZ {
        let removed = removed_angle_rms(quats, fs, cutoff);
        log::debug!("Vibration filter: {cutoff:.1} Hz would remove {removed:.3} deg");
        if removed <= VIBRATION_ANGLE_LIMIT {
            return cutoff;
        }
        cutoff += 1.0;
    }
    MAX_CUTOFF_HZ
}

/// The per-device profiles: a cutoff learned from a recording of that camera/drone, so later
/// recordings from it use the same vibration edge.
fn profiles() -> &'static Mutex<BTreeMap<String, f64>> {
    static PROFILES: OnceLock<Mutex<BTreeMap<String, f64>>> = OnceLock::new();
    PROFILES.get_or_init(|| Mutex::new(load_profiles()))
}

fn profiles_path() -> std::path::PathBuf {
    crate::settings::data_dir().join("vibration_profiles.json")
}

fn load_profiles() -> BTreeMap<String, f64> {
    std::fs::read(profiles_path())
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

fn save_profiles(profiles: &BTreeMap<String, f64>) {
    if let Ok(json) = serde_json::to_vec_pretty(profiles) {
        let path = profiles_path();
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(path, json);
    }
}

fn cutoff_for_source(quats: &[RawQuat], fs: f64, source: &str) -> f64 {
    let override_hz = super::vibration_cutoff_hz();
    if override_hz > 0.0 {
        let cutoff = override_hz.clamp(1.0, MAX_CUTOFF_HZ);
        log::info!("Vibration filter: using {cutoff:.1} Hz override");
        return cutoff;
    }
    if source.is_empty() {
        return adaptive_cutoff(quats, fs);
    }
    let profiles = profiles();
    let mut profiles = profiles.lock();
    if let Some(&stored) = profiles.get(source) {
        // Profiles learned before the floor was raised (the first tuner went as low as 2 Hz) must
        // not remove the real motion band.
        let cutoff = stored.max(MIN_CUTOFF_HZ);
        if cutoff > stored {
            profiles.insert(source.to_owned(), cutoff);
            save_profiles(&profiles);
        }
        log::info!("Vibration filter: using {cutoff:.1} Hz cutoff learned for {source}");
        return cutoff;
    }
    let cutoff = adaptive_cutoff(quats, fs);
    profiles.insert(source.to_owned(), cutoff);
    save_profiles(&profiles);
    log::info!("Vibration filter: learned {cutoff:.1} Hz cutoff for {source}");
    cutoff
}

/// Clean the vibration/ringing in a DJI quaternion series, in place. Returns stats when the
/// cleanup meaningfully reduced the high-frequency residual; otherwise the series is left as is.
pub fn clean_quaternions(quaternions: &mut BTreeMap<i64, Quat64>) -> Option<CleanupStats> {
    clean_quaternions_for(quaternions, "")
}

/// Clean the vibration/ringing for a camera/drone identified by `source`. The vibration edge is
/// learned from the series and cached per source, so each device gets its own cutoff.
pub fn clean_quaternions_for(quaternions: &mut BTreeMap<i64, Quat64>, source: &str) -> Option<CleanupStats> {
    if quaternions.len() < 8 {
        return None;
    }

    let times: Vec<i64> = quaternions.keys().copied().collect();
    let qs: Vec<RawQuat> = quaternions
        .values()
        .map(|q| {
            // nalgebra stores the quaternion coords as (i, j, k, w)
            let c = q.quaternion().coords;
            normalize([c[3], c[0], c[1], c[2]])
        })
        .collect();

    let dt_us = median_dt_us(&times);
    let fs = 1_000_000.0 / dt_us;
    let half = samples_for(0.0185, dt_us);
    let rms_win = samples_for(0.005, dt_us);

    let measure = |series: &[RawQuat]| -> f64 {
        let rates = angular_rates(&times, series);
        let trend = geodesic_trend(series, half);
        let trend_rates = angular_rates(&times, &trend);
        let rms = residual_rms(&rates, &trend_rates, rms_win);
        (rms.iter().map(|x| x * x).sum::<f64>() / rms.len() as f64).sqrt()
    };

    let mut stats = CleanupStats {
        samples: qs.len(),
        ..Default::default()
    };
    stats.residual_before = measure(&qs);

    let cutoff = cutoff_for_source(&qs, fs, source);
    stats.cutoff_hz = cutoff;
    let cleaned = lowpass_quats(&qs, fs, cutoff);
    stats.residual_after = measure(&cleaned);

    for (i, ts) in times.iter().enumerate() {
        let d = dot(&qs[i], &cleaned[i]).abs().clamp(-1.0, 1.0);
        if 2.0 * d.acos() * DEG_PER_RAD > 0.05 {
            stats.replaced += 1;
        }
    }

    // Keep the cleaned series on one hemisphere: downstream math and diagnostics see no
    // gratuitous sign flips. A flip is the same orientation, so this changes nothing physical.
    // Scale the 2-5 Hz band instead of deleting it: the attitude overreports it relative to
    // the footage, but the camera does move there, and a hard cutoff would remove that motion.
    // Only on stretches that actually carried vibration; clean recordings keep the band intact.
    let mut series = if stats.changed() {
        shelf_quats(&cleaned, fs, SHELF_LOW_HZ, super::vibration_shelf_gain())
    } else {
        cleaned
    };
    for i in 1..series.len() {
        if dot(&series[i - 1], &series[i]) < 0.0 {
            series[i] = neg(&series[i]);
        }
    }
    for (i, ts) in times.iter().enumerate() {
        let q = series[i];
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
            let noise = if (2.0..2.5).contains(&t) {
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
        let before = residual(&qs[4000..5000], &times[4000..5000]);
        let after = residual(&out[4000..5000], &times[4000..5000]);
        assert!(after < before * 0.2, "burst residual {before} -> {after}");
        let mut max_angle = 0.0f64;
        let mut max_i = 0usize;
        // leave out the filter's transition at the burst edge
        for i in 0..1000 {
            let d = dot(&qs[i], &out[i]).abs().clamp(-1.0, 1.0);
            let a = 2.0 * d.acos() * DEG_PER_RAD;
            if a > max_angle {
                max_angle = a;
                max_i = i;
            }
        }
        // A component filter distorts a large constant rotation by a fraction of a degree at the
        // series edge (the quaternion's DC part isn't attenuated like its AC part); 0.2 deg is
        // the margin for that, not for noise.
        assert!(
            max_angle < 0.2,
            "clean region should be untouched, changed {max_angle} deg at {max_i}"
        );
    }

    #[test]
    fn cutoff_is_tuned_to_the_recording() {
        // 0.08 Hz real motion and a small 30 Hz vibration: the edge is just above the motion,
        // not a fixed cutoff for every camera
        let (_, qs) = synth(8000, 500, 30.0, 100.0, 30.0);
        let cutoff = adaptive_cutoff(&qs, 2000.0);
        assert!((5.0..=6.0).contains(&cutoff), "cutoff {cutoff} Hz");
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
        for i in 1..out.len() {
            assert!(dot(&out[i - 1], &out[i]) >= 0.0);
        }
    }

    #[test]
    fn shelf_scales_the_band_without_deleting_it() {
        // A 3 Hz real motion must come through at the shelf's gain, not vanish; 1 Hz must stay.
        let rate_rms = |times: &[i64], qs: &[RawQuat]| -> f64 {
            let r = angular_rates(times, qs);
            (r.iter().map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sum::<f64>()
                / r.len() as f64)
                .sqrt()
        };
        let (times, qs) = synth(8000, 500, 0.0, 30.0, 3.0);
        let shelfed = shelf_quats(&qs, 2000.0, SHELF_LOW_HZ, SHELF_GAIN);
        let ratio = rate_rms(&times, &shelfed) / rate_rms(&times, &qs);
        let expected = SHELF_GAIN + (1.0 - SHELF_GAIN) * 0.10;
        assert!((ratio - expected).abs() < 0.15, "3 Hz shelf ratio {ratio}, expected ~{expected}");
        let (times, qs) = synth(8000, 500, 0.0, 30.0, 1.0);
        let shelfed = shelf_quats(&qs, 2000.0, SHELF_LOW_HZ, SHELF_GAIN);
        let ratio = rate_rms(&times, &shelfed) / rate_rms(&times, &qs);
        let expected = SHELF_GAIN + (1.0 - SHELF_GAIN) * 0.90;
        assert!((ratio - expected).abs() < 0.10, "1 Hz shelf ratio {ratio}, expected ~{expected}");
    }
}
