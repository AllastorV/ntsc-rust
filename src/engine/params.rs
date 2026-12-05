use crate::engine::prng::unit_f32;
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;

static BUILTIN_TEMPLATES_JSON: &str = include_str!("../../assets/builtin_templates.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VhsSpeed {
    #[serde(rename = "VHS_SP")]
    Sp,
    #[serde(rename = "VHS_LP")]
    Lp,
    #[serde(rename = "VHS_EP")]
    Ep,
}

impl Default for VhsSpeed {
    fn default() -> Self {
        Self::Sp
    }
}

impl VhsSpeed {
    pub fn label(self) -> &'static str {
        match self {
            Self::Sp => "VHS SP",
            Self::Lp => "VHS LP",
            Self::Ep => "VHS EP",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Sp => "SP",
            Self::Lp => "LP",
            Self::Ep => "EP",
        }
    }

    pub fn spec_hint(self) -> &'static str {
        match self {
            Self::Sp => "2h Standard · 2.40 MHz luma · 9px chroma lag",
            Self::Lp => "4h Long Play · 1.05 MHz luma · 16px chroma lag",
            Self::Ep => "6h Extended · 0.48 MHz luma · 26px chroma lag",
        }
    }

    pub fn luma_cut(self) -> f64 {
        match self {
            Self::Sp => 2_400_000.0,
            Self::Lp => 1_050_000.0,
            Self::Ep => 480_000.0,
        }
    }

    pub fn chroma_cut(self) -> f64 {
        match self {
            Self::Sp => 320_000.0,
            Self::Lp => 180_000.0,
            Self::Ep => 85_000.0,
        }
    }

    pub fn chroma_delay(self) -> usize {
        match self {
            Self::Sp => 9,
            Self::Lp => 16,
            Self::Ep => 26,
        }
    }
}

fn de_f32_lenient<'de, D>(deserializer: D) -> Result<f32, D::Error>
where
    D: Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    match val {
        serde_json::Value::Number(n) => Ok(n.as_f64().unwrap_or(0.0) as f32),
        serde_json::Value::Bool(b) => Ok(if b { 1.0 } else { 0.0 }),
        _ => Ok(0.0),
    }
}

fn de_i32_lenient<'de, D>(deserializer: D) -> Result<i32, D::Error>
where
    D: Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    match val {
        serde_json::Value::Number(n) => Ok(n.as_i64().map(|v| v as i32).unwrap_or_else(|| {
            n.as_f64().unwrap_or(0.0).round() as i32
        })),
        serde_json::Value::Bool(b) => Ok(if b { 1 } else { 0 }),
        _ => Ok(0),
    }
}

fn default_composite_preemphasis_cut() -> f32 {
    1_000_000.0
}
fn default_vhs_out_sharpen() -> f32 {
    1.5
}
fn default_ringing() -> f32 {
    1.0
}
fn default_ringing_power() -> i32 {
    2
}
fn default_freq_noise_amplitude() -> i32 {
    2
}
fn default_video_noise() -> i32 {
    2
}
fn default_scanline_phase_shift() -> i32 {
    180
}
fn default_subcarrier_amplitude() -> i32 {
    50
}
fn default_true() -> bool {
    true
}
fn default_seed() -> u32 {
    18
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NtscParams {
    #[serde(deserialize_with = "de_f32_lenient")]
    pub _composite_preemphasis: f32,
    #[serde(deserialize_with = "de_f32_lenient", default = "default_composite_preemphasis_cut")]
    pub _composite_preemphasis_cut: f32,
    #[serde(deserialize_with = "de_f32_lenient", default = "default_vhs_out_sharpen")]
    pub _vhs_out_sharpen: f32,
    #[serde(deserialize_with = "de_i32_lenient")]
    pub _vhs_edge_wave: i32,
    #[serde(deserialize_with = "de_f32_lenient", default = "default_ringing")]
    pub _ringing: f32,
    #[serde(deserialize_with = "de_i32_lenient", default = "default_ringing_power")]
    pub _ringing_power: i32,
    #[serde(deserialize_with = "de_f32_lenient")]
    pub _ringing_shift: f32,
    #[serde(deserialize_with = "de_f32_lenient")]
    pub _freq_noise_size: f32,
    #[serde(deserialize_with = "de_i32_lenient", default = "default_freq_noise_amplitude")]
    pub _freq_noise_amplitude: i32,
    #[serde(deserialize_with = "de_i32_lenient")]
    pub _color_bleed_horiz: i32,
    #[serde(deserialize_with = "de_i32_lenient")]
    pub _color_bleed_vert: i32,
    #[serde(deserialize_with = "de_i32_lenient")]
    pub _video_chroma_noise: i32,
    #[serde(deserialize_with = "de_i32_lenient")]
    pub _video_chroma_phase_noise: i32,
    #[serde(deserialize_with = "de_i32_lenient")]
    pub _video_chroma_loss: i32,
    #[serde(deserialize_with = "de_i32_lenient", default = "default_video_noise")]
    pub _video_noise: i32,
    #[serde(deserialize_with = "de_i32_lenient", default = "default_scanline_phase_shift")]
    pub _video_scanline_phase_shift: i32,
    #[serde(deserialize_with = "de_i32_lenient")]
    pub _video_scanline_phase_shift_offset: i32,
    #[serde(deserialize_with = "de_i32_lenient")]
    pub _head_switching_speed: i32,
    #[serde(deserialize_with = "de_i32_lenient", default = "default_subcarrier_amplitude")]
    pub _subcarrier_amplitude: i32,
    #[serde(deserialize_with = "de_i32_lenient", default = "default_subcarrier_amplitude")]
    pub _subcarrier_amplitude_back: i32,

    pub _vhs_head_switching: bool,
    #[serde(default = "default_true")]
    pub _color_bleed_before: bool,
    pub _enable_ringing2: bool,
    #[serde(default = "default_true")]
    pub _composite_in_chroma_lowpass: bool,
    #[serde(default = "default_true")]
    pub _composite_out_chroma_lowpass: bool,
    #[serde(default = "default_true")]
    pub _composite_out_chroma_lowpass_lite: bool,
    pub _emulating_vhs: bool,
    pub _nocolor_subcarrier: bool,
    #[serde(default = "default_true")]
    pub _vhs_chroma_vert_blend: bool,
    pub _vhs_svideo_out: bool,
    #[serde(default = "default_true")]
    pub _output_ntsc: bool,
    pub _black_line_cut: bool,
    pub interlaced: bool,
    pub _output_vhs_tape_speed: VhsSpeed,
    #[serde(default = "default_seed")]
    pub seed: u32,
}

impl Default for NtscParams {
    fn default() -> Self {
        Self {
            _composite_preemphasis: 0.0,
            _composite_preemphasis_cut: 1_000_000.0,
            _vhs_out_sharpen: 1.5,
            _vhs_edge_wave: 0,
            _ringing: 1.0,
            _ringing_power: 2,
            _ringing_shift: 0.0,
            _freq_noise_size: 0.0,
            _freq_noise_amplitude: 2,
            _color_bleed_horiz: 0,
            _color_bleed_vert: 0,
            _video_chroma_noise: 0,
            _video_chroma_phase_noise: 0,
            _video_chroma_loss: 0,
            _video_noise: 2,
            _video_scanline_phase_shift: 180,
            _video_scanline_phase_shift_offset: 0,
            _head_switching_speed: 0,
            _subcarrier_amplitude: 50,
            _subcarrier_amplitude_back: 50,
            _vhs_head_switching: false,
            _color_bleed_before: true,
            _enable_ringing2: false,
            _composite_in_chroma_lowpass: true,
            _composite_out_chroma_lowpass: true,
            _composite_out_chroma_lowpass_lite: true,
            _emulating_vhs: false,
            _nocolor_subcarrier: false,
            _vhs_chroma_vert_blend: true,
            _vhs_svideo_out: false,
            _output_ntsc: true,
            _black_line_cut: false,
            interlaced: false,
            _output_vhs_tape_speed: VhsSpeed::Sp,
            seed: 18,
        }
    }
}

impl NtscParams {
    pub fn clamp_all(&mut self) {
        self._composite_preemphasis = self._composite_preemphasis.clamp(0.0, 10.0);
        self._composite_preemphasis_cut = self._composite_preemphasis_cut.clamp(100_000.0, 5_000_000.0);
        self._vhs_out_sharpen = self._vhs_out_sharpen.clamp(1.0, 5.0);
        self._vhs_edge_wave = self._vhs_edge_wave.clamp(0, 10);
        self._ringing = self._ringing.clamp(0.0, 1.0);
        self._ringing_power = self._ringing_power.clamp(0, 10);
        self._ringing_shift = self._ringing_shift.clamp(0.0, 3.0);
        self._freq_noise_size = self._freq_noise_size.clamp(0.0, 2.0);
        self._freq_noise_amplitude = self._freq_noise_amplitude.clamp(0, 5);
        self._color_bleed_horiz = self._color_bleed_horiz.clamp(0, 10);
        self._color_bleed_vert = self._color_bleed_vert.clamp(0, 10);
        self._video_chroma_noise = self._video_chroma_noise.clamp(0, 16_384);
        self._video_chroma_phase_noise = self._video_chroma_phase_noise.clamp(0, 50);
        self._video_chroma_loss = self._video_chroma_loss.clamp(0, 800);
        self._video_noise = self._video_noise.clamp(0, 4200);
        self._video_scanline_phase_shift = self._video_scanline_phase_shift.clamp(0, 270);
        self._video_scanline_phase_shift_offset = self._video_scanline_phase_shift_offset.clamp(0, 3);
        self._head_switching_speed = self._head_switching_speed.clamp(0, 100);
        self._subcarrier_amplitude = self._subcarrier_amplitude.clamp(1, 200);
        self._subcarrier_amplitude_back = self._subcarrier_amplitude_back.clamp(1, 200);
    }

    pub fn from_ntscuda_json(raw: &str) -> Result<Self, String> {
        let mut val: serde_json::Value =
            serde_json::from_str(raw).map_err(|e| format!("Invalid JSON: {e}"))?;
        let obj = val
            .as_object_mut()
            .ok_or_else(|| "Expected JSON object".to_string())?;

        let float_keys = [
            "_composite_preemphasis",
            "_composite_preemphasis_cut",
            "_vhs_out_sharpen",
            "_ringing",
            "_ringing_shift",
            "_freq_noise_size",
        ];
        let int_keys = [
            "_vhs_edge_wave",
            "_ringing_power",
            "_freq_noise_amplitude",
            "_color_bleed_horiz",
            "_color_bleed_vert",
            "_video_chroma_noise",
            "_video_chroma_phase_noise",
            "_video_chroma_loss",
            "_video_noise",
            "_video_scanline_phase_shift",
            "_video_scanline_phase_shift_offset",
            "_head_switching_speed",
            "_subcarrier_amplitude",
            "_subcarrier_amplitude_back",
            "seed",
        ];
        let bool_keys = [
            "_vhs_head_switching",
            "_color_bleed_before",
            "_enable_ringing2",
            "_composite_in_chroma_lowpass",
            "_composite_out_chroma_lowpass",
            "_composite_out_chroma_lowpass_lite",
            "_emulating_vhs",
            "_nocolor_subcarrier",
            "_vhs_chroma_vert_blend",
            "_vhs_svideo_out",
            "_output_ntsc",
            "_black_line_cut",
            "interlaced",
        ];

        for k in float_keys {
            if let Some(v) = obj.get(k).cloned() {
                let keep = v.as_f64().filter(|n| n.is_finite()).map(serde_json::Value::from);
                match keep {
                    Some(n) => { obj.insert(k.to_string(), n); }
                    None => { obj.remove(k); }
                }
            }
        }
        for k in int_keys {
            if let Some(v) = obj.get(k).cloned() {
                let keep = v
                    .as_i64()
                    .or_else(|| v.as_f64().filter(|n| n.is_finite()).map(|n| n.round() as i64))
                    .map(serde_json::Value::from);
                match keep {
                    Some(n) => { obj.insert(k.to_string(), n); }
                    None => { obj.remove(k); }
                }
            }
        }
        for k in bool_keys {
            if let Some(v) = obj.get(k).cloned() {
                let parsed = match v {
                    serde_json::Value::Bool(b) => Some(b),
                    serde_json::Value::Number(n) => Some(n.as_i64().map(|i| i != 0).unwrap_or(false)),
                    serde_json::Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                        "true" | "1" | "yes" => Some(true),
                        "false" | "0" | "no" => Some(false),
                        _ => None,
                    },
                    _ => None,
                };
                match parsed {
                    Some(b) => { obj.insert(k.to_string(), serde_json::Value::Bool(b)); }
                    None => { obj.remove(k); }
                }
            }
        }
        if let Some(v) = obj.get("_output_vhs_tape_speed").cloned() {
            let norm = v.as_str().and_then(|s| match s.trim().to_ascii_uppercase().as_str() {
                "SP" | "VHS_SP" => Some("VHS_SP"),
                "LP" | "VHS_LP" => Some("VHS_LP"),
                "EP" | "VHS_EP" => Some("VHS_EP"),
                _ => None,
            });
            match norm {
                Some(s) => { obj.insert("_output_vhs_tape_speed".to_string(), serde_json::Value::String(s.to_string())); }
                None => { obj.remove("_output_vhs_tape_speed"); }
            }
        }

        let mut parsed: NtscParams =
            serde_json::from_value(val).map_err(|e| format!("Invalid JSON: {e}"))?;
        parsed.clamp_all();
        Ok(parsed)
    }

    pub fn to_ntscuda_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("Serialize error: {e}"))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioParams {
    pub audio_process: bool,
    pub audio_sat_beforevol: f32,
    pub audio_lowpass: u32,
    pub audio_noise_volume: f32,
    pub audio_wow_flutter: f32,
    pub audio_mono: bool,
}

impl Default for AudioParams {
    fn default() -> Self {
        Self {
            audio_process: false,
            audio_sat_beforevol: 3.8,
            audio_lowpass: 5800,
            audio_noise_volume: 0.025,
            audio_wow_flutter: 0.40,
            audio_mono: true,
        }
    }
}

fn triangular(seed: u32, idx: u32, low: f32, high: f32, mode: f32) -> f32 {
    let u = unit_f32(seed, idx);
    let c = (mode - low) / (high - low);
    if u < c {
        low + (u * (high - low) * (mode - low)).sqrt()
    } else {
        high - ((1.0 - u) * (high - low) * (high - mode)).sqrt()
    }
}

pub fn random_ntsc(seed: u32) -> NtscParams {
    let mut p = NtscParams::default();
    p.seed = seed;
    p._composite_preemphasis = triangular(seed, 1, 0.0, 8.0, 0.0);
    p._vhs_out_sharpen = triangular(seed, 2, 1.0, 5.0, 1.5);
    p._composite_in_chroma_lowpass = unit_f32(seed, 3) < 0.8;
    p._composite_out_chroma_lowpass = unit_f32(seed, 4) < 0.8;
    p._composite_out_chroma_lowpass_lite = unit_f32(seed, 5) < 0.8;
    p._video_chroma_noise = triangular(seed, 6, 0.0, 16_384.0, 2.0) as i32;
    p._video_chroma_phase_noise = triangular(seed, 7, 0.0, 50.0, 2.0) as i32;
    p._video_chroma_loss = triangular(seed, 8, 0.0, 800.0, 10.0) as i32;
    p._video_noise = triangular(seed, 9, 0.0, 4200.0, 2.0) as i32;
    p._emulating_vhs = unit_f32(seed, 10) < 0.2;
    p._vhs_edge_wave = triangular(seed, 11, 0.0, 5.0, 0.0) as i32;
    let phase_idx = (unit_f32(seed, 12) * 4.0) as usize % 4;
    p._video_scanline_phase_shift = [0, 90, 180, 270][phase_idx];
    p._video_scanline_phase_shift_offset = ((unit_f32(seed, 13) * 4.0) as i32).min(3);
    let speed_idx = (unit_f32(seed, 14) * 3.0) as usize % 3;
    p._output_vhs_tape_speed = [VhsSpeed::Sp, VhsSpeed::Lp, VhsSpeed::Ep][speed_idx];
    let enable_ringing = unit_f32(seed, 15) < 0.8;
    if enable_ringing {
        p._ringing = 0.3 + unit_f32(seed, 16) * 0.4;
        if unit_f32(seed, 17) < 0.8 {
            p._freq_noise_size = 0.5 + unit_f32(seed, 18) * 0.49;
            p._freq_noise_amplitude = (0.5 + unit_f32(seed, 19) * 1.5).round() as i32;
        }
        p._ringing_power = 2 + ((unit_f32(seed, 20) * 6.0) as i32).min(5);
    }
    p._enable_ringing2 = true;
    p._color_bleed_before = unit_f32(seed, 21) < 0.5;
    p._color_bleed_horiz = triangular(seed, 22, 0.0, 8.0, 0.0) as i32;
    p._color_bleed_vert = triangular(seed, 23, 0.0, 8.0, 0.0) as i32;
    p.clamp_all();
    p
}

pub fn builtin_presets() -> Vec<(String, NtscParams)> {
    let raw: BTreeMap<String, NtscParams> =
        serde_json::from_str(BUILTIN_TEMPLATES_JSON).unwrap_or_default();
    let order = ["yobelkcip", "Master Nama", "RGM", "JaneLon"];
    let mut out = Vec::with_capacity(raw.len());
    for name in order {
        if let Some(mut p) = raw.get(name).cloned() {
            p.clamp_all();
            out.push((name.to_string(), p));
        }
    }
    for (name, mut p) in raw {
        if !order.contains(&name.as_str()) {
            p.clamp_all();
            out.push((name, p));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_builtin_ntscuda_presets() {
        let presets = builtin_presets();
        assert_eq!(presets.len(), 4);
        let rgm = presets.iter().find(|(n, _)| n == "RGM").unwrap();
        assert_eq!(rgm.1._video_chroma_loss, 65);
        assert!(rgm.1._vhs_head_switching);
        assert!(!rgm.1._composite_out_chroma_lowpass_lite);
    }

    #[test]
    fn handles_legacy_and_malformed_json_leniently() {
        let partial = r#"{"_vhs_out_sharpen": 2.5, "_ringing_power": 0, "_video_noise": 99999, "_unknown_key": 1}"#;
        let parsed = NtscParams::from_ntscuda_json(partial).unwrap();
        assert!((parsed._vhs_out_sharpen - 2.5).abs() < 1e-6);
        assert_eq!(parsed._ringing_power, 0);
        assert_eq!(parsed._video_noise, 4200);
        assert_eq!(parsed._output_vhs_tape_speed, VhsSpeed::Sp);
        assert!(NtscParams::from_ntscuda_json("{not json").is_err());
    }

    #[test]
    fn random_ntsc_is_deterministic_and_enables_ringing2() {
        let a = random_ntsc(31);
        let b = random_ntsc(31);
        assert_eq!(a, b);
        assert!(a._enable_ringing2);
    }

    #[test]
    fn lenient_json_handles_nulls_int_bools_and_short_vhs_speeds() {
        let raw = r#"{"_ringing": null, "_vhs_out_sharpen": "bad", "_vhs_head_switching": 1, "_black_line_cut": "true", "_output_vhs_tape_speed": "EP"}"#;
        let p = NtscParams::from_ntscuda_json(raw).unwrap();
        assert!((p._ringing - 1.0).abs() < 1e-6);
        assert!((p._vhs_out_sharpen - 1.5).abs() < 1e-6);
        assert!(p._vhs_head_switching);
        assert!(p._black_line_cut);
        assert_eq!(p._output_vhs_tape_speed, VhsSpeed::Ep);
    }
}
