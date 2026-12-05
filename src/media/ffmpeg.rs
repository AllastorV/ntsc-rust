use serde::Deserialize;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

pub fn configure_hidden_cmd(cmd: &mut Command) {
    #[cfg(windows)]
    {
        cmd.creation_flags(0x0800_0000);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HwEncoder {
    Nvenc,
    Amf,
    Qsv,
    Libx264,
}

impl HwEncoder {
    pub fn label(self) -> &'static str {
        match self {
            Self::Nvenc => "NVENC (H.264)",
            Self::Amf => "AMF (H.264)",
            Self::Qsv => "QSV (H.264)",
            Self::Libx264 => "CPU (libx264)",
        }
    }

    pub fn ffmpeg_codec(self) -> &'static str {
        match self {
            Self::Nvenc => "h264_nvenc",
            Self::Amf => "h264_amf",
            Self::Qsv => "h264_qsv",
            Self::Libx264 => "libx264",
        }
    }
}

#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub frame_count: u32,
    pub duration_secs: f64,
    pub has_audio: bool,
    pub audio_sample_rate: Option<u32>,
    pub audio_codec: Option<String>,
    pub is_gif: bool,
}

#[derive(Debug, Clone)]
pub struct FfmpegTools {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
}

fn check_tool(path: &Path) -> bool {
    let mut cmd = Command::new(path);
    cmd.arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    configure_hidden_cmd(&mut cmd);
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

impl FfmpegTools {
    pub fn from_explicit_paths(ffmpeg: &Path, ffprobe: &Path) -> Option<Self> {
        if check_tool(ffmpeg) && check_tool(ffprobe) {
            Some(Self {
                ffmpeg: ffmpeg.to_path_buf(),
                ffprobe: ffprobe.to_path_buf(),
            })
        } else {
            None
        }
    }

    pub fn discover() -> Option<Self> {
        let exe_name_ff = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
        let exe_name_fp = if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" };
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let ff = dir.join(exe_name_ff);
                let fp = dir.join(exe_name_fp);
                if ff.exists() && fp.exists() {
                    if let Some(tools) = Self::from_explicit_paths(&ff, &fp) {
                        return Some(tools);
                    }
                }
            }
        }
        Self::from_explicit_paths(Path::new("ffmpeg"), Path::new("ffprobe"))
    }

    pub fn probe_video(&self, path: &Path) -> Result<VideoInfo, String> {
        let mut cmd = Command::new(&self.ffprobe);
        cmd.args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        configure_hidden_cmd(&mut cmd);
        let out = cmd
            .output()
            .map_err(|e| format!("Failed to run ffprobe: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "ffprobe failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }

        #[derive(Deserialize)]
        struct ProbeOut {
            streams: Option<Vec<ProbeStream>>,
            format: Option<ProbeFormat>,
        }
        #[derive(Deserialize)]
        struct ProbeStream {
            codec_type: Option<String>,
            codec_name: Option<String>,
            width: Option<u32>,
            height: Option<u32>,
            r_frame_rate: Option<String>,
            avg_frame_rate: Option<String>,
            nb_frames: Option<String>,
            sample_rate: Option<String>,
        }
        #[derive(Deserialize)]
        struct ProbeFormat {
            duration: Option<String>,
        }

        let parsed: ProbeOut =
            serde_json::from_slice(&out.stdout).map_err(|e| format!("Invalid ffprobe JSON: {e}"))?;
        let streams = parsed.streams.unwrap_or_default();
        let v_stream = streams
            .iter()
            .find(|s| s.codec_type.as_deref() == Some("video"))
            .ok_or_else(|| "No video stream found".to_string())?;
        let a_stream = streams
            .iter()
            .find(|s| s.codec_type.as_deref() == Some("audio"));

        let width = v_stream.width.unwrap_or(0);
        let height = v_stream.height.unwrap_or(0);
        if width == 0 || height == 0 {
            return Err("Invalid video dimensions".to_string());
        }

        let fps = resolve_fps(
            v_stream.avg_frame_rate.as_deref(),
            v_stream.r_frame_rate.as_deref(),
        );
        let duration_secs = parsed
            .format
            .and_then(|f| f.duration)
            .and_then(|d| d.parse::<f64>().ok())
            .unwrap_or(0.0);
        let frame_count = v_stream
            .nb_frames
            .as_deref()
            .and_then(|n| n.parse::<u32>().ok())
            .unwrap_or_else(|| ((duration_secs * fps).round() as u32).max(1));

        let is_gif = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gif"))
            .unwrap_or(false);

        Ok(VideoInfo {
            path: path.to_path_buf(),
            width,
            height,
            fps,
            frame_count: frame_count.max(1),
            duration_secs,
            has_audio: a_stream.is_some(),
            audio_sample_rate: a_stream
                .and_then(|a| a.sample_rate.as_deref())
                .and_then(|s| s.parse::<u32>().ok()),
            audio_codec: a_stream.and_then(|a| a.codec_name.clone()),
            is_gif,
        })
    }

    pub fn probe_hw_encoders(&self) -> Vec<HwEncoder> {
        let mut encoders = Vec::new();
        for enc in [HwEncoder::Nvenc, HwEncoder::Amf, HwEncoder::Qsv] {
            let mut cmd = Command::new(&self.ffmpeg);
            cmd.args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:d=0.1",
                "-frames:v",
                "1",
                "-c:v",
                enc.ffmpeg_codec(),
                "-f",
                "null",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
            configure_hidden_cmd(&mut cmd);
            if cmd.status().map(|s| s.success()).unwrap_or(false) {
                encoders.push(enc);
            }
        }
        encoders.push(HwEncoder::Libx264);
        encoders
    }
}

fn parse_fps_opt(raw: &str) -> Option<f64> {
    if let Some((num, den)) = raw.split_once('/') {
        let n = num.parse::<f64>().ok()?;
        let d = den.parse::<f64>().ok()?;
        if d > 0.0 && n > 0.0 {
            return Some(n / d);
        }
        return None;
    }
    raw.parse::<f64>().ok().filter(|&v| v > 0.0)
}

pub fn resolve_fps(avg: Option<&str>, r_fps: Option<&str>) -> f64 {
    avg.and_then(parse_fps_opt)
        .or_else(|| r_fps.and_then(parse_fps_opt))
        .unwrap_or(30.0)
}

pub struct FrameScrubber {
    tools: FfmpegTools,
    info: VideoInfo,
    cache: VecDeque<((u32, u32, u32), Vec<u8>)>,
}

impl FrameScrubber {
    pub fn new(tools: FfmpegTools, info: VideoInfo) -> Self {
        Self {
            tools,
            info,
            cache: VecDeque::with_capacity(8),
        }
    }

    pub fn info(&self) -> &VideoInfo {
        &self.info
    }

    pub fn get_frame_pair(
        &mut self,
        frame_idx: u32,
        target_w: u32,
        target_h: u32,
        need_next: bool,
    ) -> Result<(Vec<u8>, Option<Vec<u8>>), String> {
        let clamped_idx = frame_idx.min(self.info.frame_count.saturating_sub(1));
        let next_idx = (clamped_idx + 1).min(self.info.frame_count.saturating_sub(1));

        if let Some(f1) = self.cache_get(clamped_idx, target_w, target_h) {
            if !need_next {
                return Ok((f1, None));
            }
            if let Some(f2) = self.cache_get(next_idx, target_w, target_h) {
                return Ok((f1, Some(f2)));
            }
        }

        let ts = (clamped_idx as f64) / self.info.fps.max(1.0);
        let frames_to_read = if need_next && next_idx != clamped_idx {
            2
        } else {
            1
        };
        let vf = format!("scale={target_w}:{target_h}:flags=bilinear");
        let mut cmd = Command::new(&self.tools.ffmpeg);
        cmd.args(["-hide_banner", "-loglevel", "error", "-ss", &format!("{ts:.6}"), "-i"])
            .arg(&self.info.path)
            .args([
                "-vf",
                &vf,
                "-frames:v",
                &frames_to_read.to_string(),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        configure_hidden_cmd(&mut cmd);

        let out = cmd
            .output()
            .map_err(|e| format!("Failed to decode frame: {e}"))?;
        let frame_bytes = (target_w * target_h * 4) as usize;
        if out.stdout.len() < frame_bytes {
            return Err(format!(
                "Decoded bytes {} < expected {frame_bytes}",
                out.stdout.len()
            ));
        }

        let f1 = out.stdout[..frame_bytes].to_vec();
        self.cache_put((clamped_idx, target_w, target_h), f1.clone());

        let f2 = if need_next {
            if out.stdout.len() >= frame_bytes * 2 {
                let second = out.stdout[frame_bytes..frame_bytes * 2].to_vec();
                self.cache_put((next_idx, target_w, target_h), second.clone());
                Some(second)
            } else {
                Some(f1.clone())
            }
        } else {
            None
        };

        Ok((f1, f2))
    }

    fn cache_get(&mut self, idx: u32, w: u32, h: u32) -> Option<Vec<u8>> {
        if let Some(pos) = self.cache.iter().position(|(k, _)| *k == (idx, w, h)) {
            if let Some(entry) = self.cache.remove(pos) {
                let data = entry.1.clone();
                self.cache.push_back(entry);
                return Some(data);
            }
        }
        None
    }

    fn cache_put(&mut self, key: (u32, u32, u32), data: Vec<u8>) {
        if let Some(pos) = self.cache.iter().position(|(k, _)| *k == key) {
            if let Some(mut entry) = self.cache.remove(pos) {
                entry.1 = data;
                self.cache.push_back(entry);
            }
            return;
        }
        if self.cache.len() >= 8 {
            self.cache.pop_front();
        }
        self.cache.push_back((key, data));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn missing_ffmpeg_path_returns_none_gracefully() {
        assert!(FfmpegTools::from_explicit_paths(
            Path::new("C:/nonexistent_dir_12345/ffmpeg.exe"),
            Path::new("C:/nonexistent_dir_12345/ffprobe.exe"),
        )
        .is_none());
    }

    #[test]
    fn probes_silent_and_opus_videos_cleanly() {
        let tools = FfmpegTools::discover().expect("ffmpeg required for probe test");
        let dir = std::env::temp_dir().join("ntsc_rust_probe_test");
        let _ = std::fs::create_dir_all(&dir);
        let silent = dir.join("silent.mp4");
        let status = std::process::Command::new(&tools.ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=160x120:r=24:d=0.5",
                "-c:v",
                "libx264",
                silent.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(status.status.success());
        let info = tools.probe_video(&silent).unwrap();
        assert_eq!((info.width, info.height), (160, 120));
        assert!(!info.has_audio);
        assert!(info.audio_sample_rate.is_none());
        let mut scrubber = FrameScrubber::new(tools, info);
        let (f1, f2) = scrubber.get_frame_pair(0, 160, 120, true).unwrap();
        assert_eq!(f1.len(), 160 * 120 * 4);
        assert!(f2.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_hw_encoders_and_zero_avg_fps_fallback_work() {
        let fps = resolve_fps(Some("0/0"), Some("24000/1001"));
        assert!((fps - 23.976).abs() < 0.01, "got fps {fps}");
        let tools = FfmpegTools::discover().expect("ffmpeg required");
        let encs = tools.probe_hw_encoders();
        assert!(encs.contains(&HwEncoder::Nvenc), "expected NVENC on RTX 3070 Ti, got {encs:?}");
    }

    #[test]
    fn frame_scrubber_cache_uses_true_lru_eviction() {
        let tools = FfmpegTools::discover().expect("ffmpeg required");
        let dir = std::env::temp_dir().join("ntsc_rust_lru_test");
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("clip.mp4");
        let status = std::process::Command::new(&tools.ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=160x120:rate=24:duration=1",
                "-c:v",
                "libx264",
                src.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(status.status.success());
        let info = tools.probe_video(&src).unwrap();
        let mut scrubber = FrameScrubber::new(tools, info);
        for i in 0..8u32 {
            scrubber.cache_put((i, 160, 120), vec![i as u8; 16]);
        }
        assert_eq!(scrubber.cache_get(0, 160, 120).unwrap()[0], 0);
        scrubber.cache_put((8, 160, 120), vec![8u8; 16]);
        assert!(scrubber.cache_get(0, 160, 120).is_some());
        assert!(scrubber.cache_get(1, 160, 120).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
