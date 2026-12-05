use crate::engine::cpu::CpuProcessor;
use crate::engine::gpu::GpuProcessor;
use crate::engine::params::{AudioParams, NtscParams};
use crate::engine::FrameJob;
use crate::media::ffmpeg::{configure_hidden_cmd, FfmpegTools, HwEncoder, VideoInfo};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;

#[derive(Debug, Clone)]
pub struct ExportConfig {
    pub tools: FfmpegTools,
    pub input: VideoInfo,
    pub output_path: PathBuf,
    pub render_w: u32,
    pub render_h: u32,
    pub upscale_2x: bool,
    pub lossless: bool,
    pub encoder: HwEncoder,
    pub effect_enabled: Arc<AtomicBool>,
    pub live_preview_frames: Arc<AtomicBool>,
    pub audio: AudioParams,
}

#[derive(Debug, Clone)]
pub struct ExportStatus {
    pub current_frame: u32,
    pub total_frames: u32,
    pub is_running: bool,
    pub finished_ok: bool,
    pub message: String,
    pub preview_rgba: Option<(Vec<u8>, u32, u32)>,
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.0.exists() {
            let _ = std::fs::remove_file(&self.0);
        }
    }
}

pub fn build_vhs_audio_filter(audio: &AudioParams, srate: u32) -> String {
    let lp = audio.audio_lowpass.clamp(1500, 14_000);
    let sat_drive = (audio.audio_sat_beforevol.clamp(1.0, 10.0) * 0.55).clamp(0.55, 5.5);
    let noise_vol = audio.audio_noise_volume.clamp(0.0, 0.30);
    let wf = audio.audio_wow_flutter.clamp(0.0, 1.0);

    let mono_stage = if audio.audio_mono {
        "stereotools=mlev=1.0:slev=0.12,"
    } else {
        ""
    };
    let flutter_stage = if wf > 0.01 {
        let wow_d = (wf * 0.42).clamp(0.01, 0.55);
        let flut_d = (wf * 0.14).clamp(0.005, 0.22);
        format!(",vibrato=f=0.65:d={wow_d:.3},vibrato=f=5.4:d={flut_d:.3}")
    } else {
        String::new()
    };

    let fx_chain = format!(
        "[1:a]aformat=channel_layouts=stereo,{mono_stage}highpass=f=85:poles=2,lowpass=f={lp}:poles=2,lowpass=f={lp}:poles=2,equalizer=f=1150:t=q:w=1.2:g=3.0,\
         acompressor=threshold=0.18:ratio=4:attack=5:release=60:makeup=1.35,volume={sat_drive:.3},asoftclip=type=tanh:threshold=0.52:output=0.88{flutter_stage}[fx]"
    );

    if noise_vol > 0.0005 {
        let hiss_lp = lp.max(4500);
        let hum_vol = (noise_vol * 0.35).min(0.06);
        format!(
            "{fx_chain};anoisesrc=color=pink:sample_rate={srate}:amplitude=1.0,aformat=channel_layouts=stereo,highpass=f=180,lowpass=f={hiss_lp},volume={noise_vol:.4}[hiss];\
             aevalsrc=0.06*sin(2*PI*60*t):sample_rate={srate}:channel_layout=stereo,volume={hum_vol:.4}[hum];\
             [fx][hiss][hum]amix=inputs=3:duration=first:normalize=0,alimiter=limit=0.92[aout]"
        )
    } else {
        format!("{fx_chain};[fx]alimiter=limit=0.92[aout]")
    }
}

struct ChildGuard(Option<Child>);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

pub struct VideoExportHandle {
    paused: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    status: Arc<Mutex<ExportStatus>>,
    worker: Option<JoinHandle<()>>,
}

impl VideoExportHandle {
    pub fn start(config: ExportConfig, live_params: Arc<RwLock<NtscParams>>) -> Self {
        let paused = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let status = Arc::new(Mutex::new(ExportStatus {
            current_frame: 0,
            total_frames: config.input.frame_count.max(1),
            is_running: true,
            finished_ok: false,
            message: "Starting render...".to_string(),
            preview_rgba: None,
        }));

        let p_c = Arc::clone(&paused);
        let s_c = Arc::clone(&stop_flag);
        let st_c = Arc::clone(&status);

        let worker = std::thread::spawn(move || {
            run_export(config, live_params, p_c, s_c, st_c);
        });

        Self {
            paused,
            stop_flag,
            status,
            worker: Some(worker),
        }
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::SeqCst);
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
    }

    pub fn poll_status(&self) -> ExportStatus {
        self.status.lock().unwrap().clone()
    }

    pub fn poll_status_taking_preview(&self) -> ExportStatus {
        let mut g = self.status.lock().unwrap();
        let preview = g.preview_rgba.take();
        ExportStatus {
            current_frame: g.current_frame,
            total_frames: g.total_frames,
            is_running: g.is_running,
            finished_ok: g.finished_ok,
            message: g.message.clone(),
            preview_rgba: preview,
        }
    }

    pub fn wait(mut self) -> ExportStatus {
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.poll_status()
    }
}

impl Drop for VideoExportHandle {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn set_status(status: &Arc<Mutex<ExportStatus>>, frame: u32, running: bool, ok: bool, msg: String, preview: Option<(Vec<u8>, u32, u32)>) {
    let mut g = status.lock().unwrap();
    g.current_frame = frame;
    g.is_running = running;
    g.finished_ok = ok;
    g.message = msg;
    if preview.is_some() {
        g.preview_rgba = preview;
    }
}

fn run_export(
    cfg: ExportConfig,
    live_params: Arc<RwLock<NtscParams>>,
    paused: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    status: Arc<Mutex<ExportStatus>>,
) {
    let w = cfg.render_w;
    let h = cfg.render_h;
    let frame_bytes = (w * h * 4) as usize;
    let total = cfg.input.frame_count.max(1);
    let stem = cfg
        .output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("render");
    let parent = cfg
        .output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let out_is_gif = cfg
        .output_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gif"))
        .unwrap_or(cfg.input.is_gif);
    let tmp_ext = if cfg.lossless {
        "mkv"
    } else if out_is_gif {
        "gif"
    } else {
        "mp4"
    };
    let tmp_video_path = parent.join(format!("tmp_ntsc_{stem}_{}.{tmp_ext}", std::process::id()));
    let _tmp_guard = TempFileGuard(tmp_video_path.clone());

    let mut gpu = GpuProcessor::try_standalone();
    let cpu = CpuProcessor::new();

    let dec_vf = format!("scale={w}:{h}:flags=bilinear");
    let mut dec_cmd = Command::new(&cfg.tools.ffmpeg);
    dec_cmd
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&cfg.input.path)
        .args(["-vf", &dec_vf, "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    configure_hidden_cmd(&mut dec_cmd);
    let mut dec_child = match dec_cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            set_status(&status, 0, false, false, format!("Decode failed: {e}"), None);
            return;
        }
    };
    let mut dec_stdout = match dec_child.stdout.take() {
        Some(s) => s,
        None => {
            set_status(&status, 0, false, false, "Missing decoder stdout".to_string(), None);
            return;
        }
    };
    let _dec_guard = ChildGuard(Some(dec_child));

    let mut enc_cmd = Command::new(&cfg.tools.ffmpeg);
    enc_cmd.args([
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        &format!("{w}x{h}"),
        "-r",
        &format!("{:.6}", cfg.input.fps.max(1.0)),
        "-i",
        "-",
    ]);

    let scale_vf = if cfg.upscale_2x {
        let uw = (w * 2 / 2 * 2).max(2);
        let uh = (h * 2 / 2 * 2).max(2);
        Some(format!("scale={uw}:{uh}:flags=neighbor"))
    } else {
        None
    };

    if cfg.lossless {
        if let Some(svf) = &scale_vf {
            enc_cmd.args(["-vf", svf]);
        }
        enc_cmd.args(["-c:v", "ffv1", "-pix_fmt", "yuv420p"]);
    } else if out_is_gif {
        let gif_vf = match &scale_vf {
            Some(svf) => format!("{svf},split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse"),
            None => "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse".to_string(),
        };
        enc_cmd.args(["-vf", &gif_vf]);
    } else {
        if let Some(svf) = &scale_vf {
            enc_cmd.args(["-vf", svf]);
        }
        let codec = cfg.encoder.ffmpeg_codec();
        enc_cmd.args(["-c:v", codec, "-pix_fmt", "yuv420p"]);
        if cfg.encoder == HwEncoder::Libx264 {
            enc_cmd.args(["-preset", "fast", "-crf", "18"]);
        } else if cfg.encoder == HwEncoder::Nvenc {
            enc_cmd.args(["-preset", "p5", "-b:v", "14M"]);
        } else {
            enc_cmd.args(["-b:v", "14M"]);
        }
    }
    enc_cmd
        .arg(&tmp_video_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    configure_hidden_cmd(&mut enc_cmd);

    let mut enc_child = match enc_cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            set_status(&status, 0, false, false, format!("Encoder spawn failed: {e}"), None);
            return;
        }
    };
    let enc_stdin_raw = match enc_child.stdin.take() {
        Some(s) => s,
        None => {
            let _ = enc_child.kill();
            let _ = enc_child.wait();
            set_status(&status, 0, false, false, "Missing encoder stdin".to_string(), None);
            return;
        }
    };
    let enc_stderr_handle = enc_child.stderr.take().map(|mut se| {
        std::thread::spawn(move || {
            let mut s = String::new();
            let _ = se.read_to_string(&mut s);
            s
        })
    });
    let mut enc_guard = ChildGuard(Some(enc_child));
    let mut enc_stdin = Some(enc_stdin_raw);

    let read_next_frame = |reader: &mut std::process::ChildStdout| -> Option<Vec<u8>> {
        let mut buf = vec![0u8; frame_bytes];
        let mut filled = 0;
        while filled < frame_bytes {
            match reader.read(&mut buf[filled..]) {
                Ok(0) => return None,
                Ok(n) => filled += n,
                Err(_) => return None,
            }
        }
        Some(buf)
    };

    let mut cur_frame = read_next_frame(&mut dec_stdout);
    let mut frame_idx = 0u32;

    while let Some(f1) = cur_frame {
        if stop_flag.load(Ordering::Relaxed) {
            drop(enc_stdin.take());
            drop(enc_guard);
            set_status(&status, frame_idx, false, false, "Render stopped".to_string(), None);
            return;
        }

        while paused.load(Ordering::Relaxed) {
            if stop_flag.load(Ordering::Relaxed) {
                drop(enc_stdin.take());
                drop(enc_guard);
                set_status(&status, frame_idx, false, false, "Render stopped".to_string(), None);
                return;
            }
            set_status(&status, frame_idx, true, false, format!("[PAUSED] {frame_idx}/{total}"), None);
            std::thread::sleep(std::time::Duration::from_millis(100));
        }

        let next_frame = read_next_frame(&mut dec_stdout);
        let params_snap = live_params.read().unwrap().clone();

        let out_bytes = if !cfg.effect_enabled.load(Ordering::Relaxed) {
            f1.clone()
        } else {
            let f2_ref = if params_snap.interlaced {
                next_frame.as_deref()
            } else {
                None
            };
            let job = FrameJob {
                frame1: &f1,
                frame2: f2_ref,
                width: w,
                height: h,
                frame_index: frame_idx,
                params: &params_snap,
                compare_split: None,
            };
            if let Some(g) = gpu.as_mut() {
                g.process_to_rgba(&job)
            } else {
                cpu.process_rgba(&job)
            }
        };

        if stop_flag.load(Ordering::Relaxed) {
            drop(enc_stdin.take());
            drop(enc_guard);
            set_status(&status, frame_idx, false, false, "Render stopped".to_string(), None);
            return;
        }

        if let Err(e) = enc_stdin.as_mut().unwrap().write_all(&out_bytes) {
            drop(enc_stdin.take());
            drop(enc_guard);
            set_status(&status, frame_idx, false, false, format!("Encoder pipe error: {e}"), None);
            return;
        }

        let show_preview = frame_idx % 6 == 0 || cfg.live_preview_frames.load(Ordering::Relaxed);
        let preview = if show_preview {
            Some((out_bytes, w, h))
        } else {
            None
        };
        frame_idx += 1;
        set_status(
            &status,
            frame_idx,
            true,
            false,
            format!("Rendering {frame_idx}/{total}"),
            preview,
        );
        cur_frame = next_frame;
    }

    drop(enc_stdin.take());
    let mut enc_child_owned = enc_guard.0.take().unwrap();
    let enc_status = match enc_child_owned.wait() {
        Ok(s) => s,
        Err(e) => {
            set_status(&status, frame_idx, false, false, format!("Encoder wait failed: {e}"), None);
            return;
        }
    };
    let enc_stderr = enc_stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    if stop_flag.load(Ordering::Relaxed) {
        set_status(&status, frame_idx, false, false, "Render stopped".to_string(), None);
        return;
    }
    if !enc_status.success() {
        set_status(
            &status,
            frame_idx,
            false,
            false,
            format!("Encoder error: {enc_stderr}"),
            None,
        );
        return;
    }

    if !cfg.input.has_audio || (out_is_gif && !cfg.lossless) {
        if let Err(e) = std::fs::rename(&tmp_video_path, &cfg.output_path) {
            if let Err(e2) = std::fs::copy(&tmp_video_path, &cfg.output_path) {
                set_status(&status, frame_idx, false, false, format!("Save failed: {e} / {e2}"), None);
                return;
            }
        }
        {
            let mut g = status.lock().unwrap();
            g.total_frames = frame_idx.max(1);
            g.current_frame = frame_idx;
            g.is_running = false;
            g.finished_ok = true;
            g.message = "Render done".to_string();
        }
        return;
    }

    {
        let mut g = status.lock().unwrap();
        g.total_frames = frame_idx.max(1);
        g.current_frame = frame_idx;
        g.is_running = true;
        g.finished_ok = false;
        g.message = "Muxing audio...".to_string();
    }
    let mut mux_cmd = Command::new(&cfg.tools.ffmpeg);
    mux_cmd
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(&tmp_video_path)
        .arg("-i")
        .arg(&cfg.input.path);

    if cfg.audio.audio_process {
        let srate = cfg.input.audio_sample_rate.unwrap_or(44100);
        let filter = build_vhs_audio_filter(&cfg.audio, srate);
        let acodec = if cfg.lossless { "flac" } else { "aac" };
        mux_cmd.args([
            "-filter_complex",
            &filter,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            acodec,
            "-shortest",
        ]);
    } else {
        let codec_name = cfg.input.audio_codec.as_deref().unwrap_or("");
        let mp4_safe = matches!(codec_name, "aac" | "mp3" | "ac3" | "eac3" | "alac");
        let acodec = if cfg.lossless || mp4_safe { "copy" } else { "aac" };
        mux_cmd.args(["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", acodec, "-shortest"]);
    }

    mux_cmd
        .arg(&cfg.output_path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    configure_hidden_cmd(&mut mux_cmd);

    let mux_child = match mux_cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            set_status(&status, frame_idx, false, false, format!("Audio mux spawn failed: {e}"), None);
            return;
        }
    };
    let mut mux_guard = ChildGuard(Some(mux_child));
    loop {
        if stop_flag.load(Ordering::Relaxed) {
            drop(mux_guard);
            let _ = std::fs::remove_file(&cfg.output_path);
            set_status(&status, frame_idx, false, false, "Render stopped".to_string(), None);
            return;
        }
        match mux_guard.0.as_mut().unwrap().try_wait() {
            Ok(Some(exit_status)) => {
                let mut err_buf = String::new();
                if let Some(mut se) = mux_guard.0.as_mut().unwrap().stderr.take() {
                    let _ = se.read_to_string(&mut err_buf);
                }
                mux_guard.0 = None;
                if exit_status.success() {
                    set_status(&status, frame_idx, false, true, "Render done".to_string(), None);
                } else {
                    set_status(&status, frame_idx, false, false, format!("Audio mux failed: {err_buf}"), None);
                }
                return;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
            Err(e) => {
                set_status(&status, frame_idx, false, false, format!("Audio mux wait failed: {e}"), None);
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::params::{AudioParams, NtscParams};
    use crate::media::ffmpeg::{FfmpegTools, HwEncoder};
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, RwLock};

    #[test]
    fn exports_opus_webm_to_mp4_with_vhs_audio_and_no_temp_leftovers() {
        let tools = FfmpegTools::discover().expect("ffmpeg required");
        let dir = std::env::temp_dir().join("ntsc_rust_export_test");
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("opus_in.webm");
        let out = dir.join("out.mp4");
        std::process::Command::new(&tools.ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=160x120:rate=24:duration=0.5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.5",
                "-c:v",
                "libvpx",
                "-c:a",
                "libopus",
                src.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let info = tools.probe_video(&src).unwrap();
        let live_params = Arc::new(RwLock::new(NtscParams::default()));
        let handle = VideoExportHandle::start(
            ExportConfig {
                tools: tools.clone(),
                input: info.clone(),
                output_path: out.clone(),
                render_w: 160,
                render_h: 120,
                upscale_2x: false,
                lossless: false,
                encoder: HwEncoder::Libx264,
                effect_enabled: Arc::new(AtomicBool::new(true)),
                live_preview_frames: Arc::new(AtomicBool::new(false)),
                audio: AudioParams {
                    audio_process: true,
                    ..Default::default()
                },
            },
            live_params,
        );
        let final_status = handle.wait();
        assert!(final_status.finished_ok, "{:?}", final_status.message);
        let out_info = tools.probe_video(&out).unwrap();
        assert!(out_info.has_audio);

        let out_mkv = dir.join("out.mkv");
        let mkv_handle = VideoExportHandle::start(
            ExportConfig {
                tools: tools.clone(),
                input: info,
                output_path: out_mkv.clone(),
                render_w: 160,
                render_h: 120,
                upscale_2x: false,
                lossless: true,
                encoder: HwEncoder::Libx264,
                effect_enabled: Arc::new(AtomicBool::new(true)),
                live_preview_frames: Arc::new(AtomicBool::new(false)),
                audio: AudioParams {
                    audio_process: false,
                    ..Default::default()
                },
            },
            Arc::new(RwLock::new(NtscParams::default())),
        );
        assert!(mkv_handle.wait().finished_ok);
        assert!(tools.probe_video(&out_mkv).unwrap().has_audio);

        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with("tmp_"))
            .collect();
        assert!(leftovers.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn poll_status_taking_preview_clears_buffer_and_vhs_audio_works_without_duration() {
        let st = Arc::new(Mutex::new(ExportStatus {
            current_frame: 1,
            total_frames: 10,
            is_running: true,
            finished_ok: false,
            message: String::new(),
            preview_rgba: Some((vec![0u8; 16], 2, 2)),
        }));
        let h = VideoExportHandle {
            paused: Arc::new(AtomicBool::new(false)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            status: st,
            worker: None,
        };
        assert!(h.poll_status_taking_preview().preview_rgba.is_some());
        assert!(h.poll_status_taking_preview().preview_rgba.is_none());
        let f = build_vhs_audio_filter(&AudioParams::default(), 44100);
        assert!(!f.contains("duration=0.1"));
        assert!(f.contains("asoftclip=type=tanh"));
        assert!(f.contains("vibrato="));
        assert!(f.contains("normalize=0"));

        let tools = FfmpegTools::discover().expect("ffmpeg required");
        let dir = std::env::temp_dir().join("ntsc_rust_vhs_audio_fx_test");
        let _ = std::fs::create_dir_all(&dir);
        let out_wav = dir.join("vhs_fx.wav");
        let out_res = std::process::Command::new(&tools.ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "nullsrc=size=160x120:rate=24:duration=0.5",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc=0.4*sin(2*PI*440*t)+0.4*sin(2*PI*9500*t):sample_rate=44100:channel_layout=stereo:duration=0.5",
                "-filter_complex",
                &f,
                "-map",
                "[aout]",
                "-c:a",
                "pcm_s16le",
                "-t",
                "0.5",
                out_wav.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out_res.status.success(),
            "vhs audio filter failed: {}",
            String::from_utf8_lossy(&out_res.stderr)
        );
        let meta = std::fs::metadata(&out_wav).unwrap();
        assert!(meta.len() > 20_000);

        let mut hf_audio = AudioParams::default();
        hf_audio.audio_process = true;
        hf_audio.audio_noise_volume = 0.0;
        hf_audio.audio_wow_flutter = 0.0;
        hf_audio.audio_lowpass = 3500;
        let f_hf = build_vhs_audio_filter(&hf_audio, 44100);
        let hf_wav = dir.join("hf_attenuated.wav");
        let hf_res = std::process::Command::new(&tools.ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "nullsrc=size=160x120:rate=24:duration=0.4",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc=0.6*sin(2*PI*9500*t):sample_rate=44100:channel_layout=stereo:duration=0.4",
                "-filter_complex",
                &f_hf,
                "-map",
                "[aout]",
                "-c:a",
                "pcm_s16le",
                "-t",
                "0.4",
                hf_wav.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(hf_res.status.success());
        let bytes = std::fs::read(&hf_wav).unwrap();
        let samples = &bytes[44..];
        let peak = samples
            .chunks_exact(2)
            .skip(1000)
            .map(|c| i16::from_le_bytes([c[0], c[1]]).unsigned_abs())
            .max()
            .unwrap_or(u16::MAX);
        assert!(peak < 1500, "9.5 kHz was not strongly attenuated: peak={peak}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exports_gif_2x_upscale_and_silent_video_without_temp_leftovers() {
        let tools = FfmpegTools::discover().expect("ffmpeg required");
        let dir = std::env::temp_dir().join("ntsc_rust_gif_silent_test");
        let _ = std::fs::create_dir_all(&dir);

        let src_gif = dir.join("in.gif");
        let out_gif = dir.join("out_2x.gif");
        let st_gen_gif = std::process::Command::new(&tools.ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=161x120:rate=12:duration=0.4",
                src_gif.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st_gen_gif.status.success());

        let gif_info = tools.probe_video(&src_gif).unwrap();
        assert!(gif_info.is_gif);
        let gif_handle = VideoExportHandle::start(
            ExportConfig {
                tools: tools.clone(),
                input: gif_info,
                output_path: out_gif.clone(),
                render_w: 161,
                render_h: 120,
                upscale_2x: true,
                lossless: false,
                encoder: HwEncoder::Libx264,
                effect_enabled: Arc::new(AtomicBool::new(true)),
                live_preview_frames: Arc::new(AtomicBool::new(false)),
                audio: AudioParams::default(),
            },
            Arc::new(RwLock::new(NtscParams::default())),
        );
        let gif_res = gif_handle.wait();
        assert!(gif_res.finished_ok, "{:?}", gif_res.message);
        let out_gif_info = tools.probe_video(&out_gif).unwrap();
        assert_eq!((out_gif_info.width, out_gif_info.height), (322, 240));
        assert!(!out_gif_info.has_audio);

        let src_silent = dir.join("silent.mp4");
        let out_silent = dir.join("out_silent.mp4");
        let st_gen_silent = std::process::Command::new(&tools.ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=160x120:rate=24:duration=0.4",
                "-c:v",
                "libx264",
                src_silent.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st_gen_silent.status.success());

        let silent_info = tools.probe_video(&src_silent).unwrap();
        assert!(!silent_info.has_audio);
        let silent_handle = VideoExportHandle::start(
            ExportConfig {
                tools: tools.clone(),
                input: silent_info,
                output_path: out_silent.clone(),
                render_w: 160,
                render_h: 120,
                upscale_2x: false,
                lossless: false,
                encoder: HwEncoder::Libx264,
                effect_enabled: Arc::new(AtomicBool::new(true)),
                live_preview_frames: Arc::new(AtomicBool::new(false)),
                audio: AudioParams {
                    audio_process: true,
                    ..Default::default()
                },
            },
            Arc::new(RwLock::new(NtscParams::default())),
        );
        let silent_res = silent_handle.wait();
        assert!(silent_res.finished_ok, "{:?}", silent_res.message);
        let out_silent_info = tools.probe_video(&out_silent).unwrap();
        assert!(!out_silent_info.has_audio);

        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with("tmp_"))
            .collect();
        assert!(leftovers.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stop_and_drop_clean_up_active_export_without_temp_leftovers() {
        let tools = FfmpegTools::discover().expect("ffmpeg required");
        let dir = std::env::temp_dir().join("ntsc_rust_stop_drop_test");
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("long.mp4");
        let st_gen = std::process::Command::new(&tools.ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=320x240:rate=24:duration=4.0",
                "-c:v",
                "libx264",
                src.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st_gen.status.success());
        let info = tools.probe_video(&src).unwrap();

        let out_stop = dir.join("stopped.mp4");
        let handle_stop = VideoExportHandle::start(
            ExportConfig {
                tools: tools.clone(),
                input: info.clone(),
                output_path: out_stop.clone(),
                render_w: 320,
                render_h: 240,
                upscale_2x: false,
                lossless: false,
                encoder: HwEncoder::Libx264,
                effect_enabled: Arc::new(AtomicBool::new(true)),
                live_preview_frames: Arc::new(AtomicBool::new(false)),
                audio: AudioParams::default(),
            },
            Arc::new(RwLock::new(NtscParams::default())),
        );
        std::thread::sleep(std::time::Duration::from_millis(80));
        handle_stop.stop();
        let stop_res = handle_stop.wait();
        assert!(!stop_res.finished_ok);

        let out_drop = dir.join("dropped.mp4");
        let handle_drop = VideoExportHandle::start(
            ExportConfig {
                tools,
                input: info,
                output_path: out_drop,
                render_w: 320,
                render_h: 240,
                upscale_2x: false,
                lossless: false,
                encoder: HwEncoder::Libx264,
                effect_enabled: Arc::new(AtomicBool::new(true)),
                live_preview_frames: Arc::new(AtomicBool::new(false)),
                audio: AudioParams::default(),
            },
            Arc::new(RwLock::new(NtscParams::default())),
        );
        std::thread::sleep(std::time::Duration::from_millis(80));
        drop(handle_drop);

        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with("tmp_"))
            .collect();
        assert!(leftovers.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
