use ntsc_rust::engine::cpu::CpuProcessor;
use ntsc_rust::engine::gpu::GpuProcessor;
use ntsc_rust::engine::params::{builtin_presets, AudioParams, NtscParams};
use ntsc_rust::engine::FrameJob;
use ntsc_rust::media::export::{ExportConfig, VideoExportHandle};
use ntsc_rust::media::ffmpeg::{FfmpegTools, FrameScrubber, HwEncoder};
use ntsc_rust::media::image_io::save_image_rgba;
use ntsc_rust::media::resize_to_height;
use ntsc_rust::media::stream::LivePreviewStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, RwLock};

fn walk_source_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            walk_source_files(&p, out);
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            if ext == "rs" || ext == "wgsl" {
                out.push(p);
            }
        }
    }
}

#[test]
fn zero_comments_in_all_rust_and_wgsl_files() {
    let mut files = Vec::new();
    walk_source_files(Path::new("src"), &mut files);
    walk_source_files(Path::new("tests"), &mut files);
    assert!(!files.is_empty());
    for entry in files {
        let text = std::fs::read_to_string(&entry).unwrap();
        for (idx, line) in text.lines().enumerate() {
            let t = line.trim_start();
            let sl = concat!("/", "/");
            let bl = concat!("/", "*");
            let has_slash_comment =
                t.starts_with(sl) || (t.contains(sl) && !t.contains("https:"));
            assert!(
                !has_slash_comment && !t.contains(bl),
                "comment found at {}:{}",
                entry.display(),
                idx + 1
            );
        }
    }
}

fn make_smpte_like_card(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w * h * 4) as usize];
    let bars: [[u8; 3]; 7] = [
        [192, 192, 192],
        [192, 192, 0],
        [0, 192, 192],
        [0, 192, 0],
        [192, 0, 192],
        [192, 0, 0],
        [0, 0, 192],
    ];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let bar_idx = ((x * 7) / w).min(6) as usize;
            let [mut r, mut g, mut b] = bars[bar_idx];
            if y > (h * 2) / 3 {
                let ramp = ((x * 255) / w.max(1)) as u8;
                r = ramp;
                g = ramp;
                b = ramp;
            } else if ((x / 16) + (y / 16)) % 2 == 0 && y > h / 2 {
                r = 240;
                g = 240;
                b = 240;
            }
            out[idx] = r;
            out[idx + 1] = g;
            out[idx + 2] = b;
            out[idx + 3] = 255;
        }
    }
    out
}

#[test]
fn end_to_end_gpu_benchmark_and_lossless_mkv_export() {
    let mut gpu = GpuProcessor::try_standalone().expect("GPU adapter required");
    let (_, rgm) = builtin_presets()
        .into_iter()
        .find(|(n, _)| n == "RGM")
        .unwrap();

    for (w, h, label) in [(1066u32, 600u32, "600p"), (1920u32, 1080u32, "1080p")] {
        let frame = make_smpte_like_card(w, h);
        let base_job = FrameJob {
            frame1: &frame,
            frame2: None,
            width: w,
            height: h,
            frame_index: 1,
            params: &rgm,
            compare_split: None,
        };
        let _ = gpu.process_to_rgba(&base_job);
        let start = std::time::Instant::now();
        for idx in 0..30u32 {
            let mut j = base_job;
            j.frame_index = idx;
            let _ = gpu.process_to_rgba(&j);
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / 30.0;
        println!(
            "{label} ({}) GPU avg frame time: {ms:.2} ms ({:.1} fps)",
            gpu.adapter_name(),
            1000.0 / ms
        );
        assert!(ms < 50.0, "{label} too slow: {ms:.2} ms");
    }

    let qa_dir = std::env::temp_dir().join("ntsc_rust_e2e_qa");
    let _ = std::fs::create_dir_all(&qa_dir);
    let card = make_smpte_like_card(640, 360);
    let card2 = make_smpte_like_card(640, 360);
    save_image_rgba(&qa_dir.join("qa_orig.png"), &card, 640, 360, false).unwrap();
    let rgm_out = gpu.process_to_rgba(&FrameJob {
        frame1: &card,
        frame2: None,
        width: 640,
        height: 360,
        frame_index: 4,
        params: &rgm,
        compare_split: None,
    });
    save_image_rgba(&qa_dir.join("qa_rgm.png"), &rgm_out, 640, 360, false).unwrap();

    let mut interlaced_p = rgm.clone();
    interlaced_p.interlaced = true;
    interlaced_p._vhs_head_switching = true;
    let cmp_out = gpu.process_to_rgba(&FrameJob {
        frame1: &card,
        frame2: Some(&card2),
        width: 640,
        height: 360,
        frame_index: 5,
        params: &interlaced_p,
        compare_split: Some(0.5),
    });
    save_image_rgba(
        &qa_dir.join("qa_compare_interlaced.png"),
        &cmp_out,
        640,
        360,
        false,
    )
    .unwrap();

    if let Some(tools) = FfmpegTools::discover() {
        let dir = std::env::temp_dir().join("ntsc_rust_e2e_video");
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("input.mp4");
        let status = std::process::Command::new(&tools.ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "smptebars=size=320x240:rate=24:duration=0.5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=44100:duration=0.5",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                src.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(status.status.success());

        let info = tools.probe_video(&src).unwrap();
        let out_mp4 = dir.join("out_vhs.mp4");
        let h1 = VideoExportHandle::start(
            ExportConfig {
                tools: tools.clone(),
                input: info.clone(),
                output_path: out_mp4.clone(),
                render_w: 320,
                render_h: 240,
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
            Arc::new(RwLock::new(rgm.clone())),
        );
        let st1 = h1.wait();
        assert!(st1.finished_ok, "{:?}", st1.message);
        let p1 = tools.probe_video(&out_mp4).unwrap();
        assert!(p1.has_audio);
        assert_eq!(p1.audio_codec.as_deref(), Some("aac"));

        let out_mkv = dir.join("out_lossless.mkv");
        let h2 = VideoExportHandle::start(
            ExportConfig {
                tools: tools.clone(),
                input: info,
                output_path: out_mkv.clone(),
                render_w: 320,
                render_h: 240,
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
        let st2 = h2.wait();
        assert!(st2.finished_ok, "{:?}", st2.message);
        let p2 = tools.probe_video(&out_mkv).unwrap();
        assert!(p2.has_audio);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn real_video_e2e_when_env_set() {
    let Ok(video_path_str) = std::env::var("NTSC_REAL_VIDEO_PATH") else {
        return;
    };
    let video_path = Path::new(&video_path_str);
    assert!(video_path.exists(), "missing video: {}", video_path.display());
    let tools = FfmpegTools::discover().expect("ffmpeg required");
    let info = tools.probe_video(video_path).expect("probe real video");
    assert!(info.width > 0 && info.height > 0);
    assert!(info.fps > 1.0 && info.frame_count > 100);

    let (w600, h600) = resize_to_height(info.width, info.height, 600);
    let mut scrubber = FrameScrubber::new(tools.clone(), info.clone());
    let mid_frame = info.frame_count / 2;
    let end_frame = info.frame_count.saturating_sub(240);
    for idx in [0u32, mid_frame, end_frame] {
        let (f1, f2) = scrubber.get_frame_pair(idx, w600, h600, true).unwrap();
        assert_eq!(f1.len(), (w600 * h600 * 4) as usize);
        assert!(f2.is_some());
    }
    let (cached_f1, _) = scrubber.get_frame_pair(mid_frame, w600, h600, false).unwrap();
    assert_eq!(cached_f1.len(), (w600 * h600 * 4) as usize);

    let mut stream = LivePreviewStream::start(&tools, &info, 0, w600, h600).unwrap();
    let mut popped = 0u32;
    let stream_start = std::time::Instant::now();
    while popped < 12 && stream_start.elapsed() < std::time::Duration::from_secs(5) {
        if stream.try_pop_next_pair(true).is_some() {
            popped += 1;
        } else {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    assert!(popped >= 1, "expected live stream frames");
    stream.stop();
    drop(stream);

    let mut gpu = GpuProcessor::try_standalone().expect("GPU adapter required");
    let cpu = CpuProcessor::new();
    let (_, rgm) = builtin_presets()
        .into_iter()
        .find(|(n, _)| n == "RGM")
        .unwrap();
    let mut rgm_no_hs = rgm.clone();
    rgm_no_hs._vhs_head_switching = false;

    let out_dir = std::env::var("NTSC_REAL_VIDEO_OUT_DIR").ok().map(PathBuf::from);
    if let Some(ref od) = out_dir {
        let _ = std::fs::create_dir_all(od);
    }

    for (target_h, tag) in [(600u32, "600p"), (720u32, "720p")] {
        let (tw, th) = resize_to_height(info.width, info.height, target_h);
        let (rf1, _) = scrubber.get_frame_pair(mid_frame, tw, th, false).unwrap();
        let job_hs = FrameJob {
            frame1: &rf1,
            frame2: None,
            width: tw,
            height: th,
            frame_index: 0,
            params: &rgm,
            compare_split: None,
        };
        let gpu_hs = gpu.process_to_rgba(&job_hs);
        let cpu_hs = cpu.process_rgba(&job_hs);
        let mae: f64 = gpu_hs
            .iter()
            .zip(&cpu_hs)
            .map(|(&a, &b)| (a as i32 - b as i32).abs() as f64)
            .sum::<f64>()
            / gpu_hs.len() as f64;
        assert!(mae < 2.0, "{tag} GPU vs CPU MAE {mae}");

        let gpu_no_hs = gpu.process_to_rgba(&FrameJob {
            frame1: &rf1,
            frame2: None,
            width: tw,
            height: th,
            frame_index: 0,
            params: &rgm_no_hs,
            compare_split: None,
        });
        let split_row = (th * 90) / 100;
        let top_diff = gpu_hs[..(split_row * tw * 4) as usize]
            .iter()
            .zip(&gpu_no_hs[..(split_row * tw * 4) as usize])
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let bot_diff = gpu_hs[(split_row * tw * 4) as usize..]
            .iter()
            .zip(&gpu_no_hs[(split_row * tw * 4) as usize..])
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert_eq!(top_diff, 0, "{tag} RGM head switching leaked into top 90%");
        assert!(bot_diff > 10, "{tag} RGM head switching missing in bottom 10%");

        if let Some(ref od) = out_dir {
            save_image_rgba(&od.join(format!("rgm_{tag}_gpu.png")), &gpu_hs, tw, th, false).unwrap();
            if target_h == 600 {
                let cmp = gpu.process_to_rgba(&FrameJob {
                    frame1: &rf1,
                    frame2: None,
                    width: tw,
                    height: th,
                    frame_index: 0,
                    params: &rgm,
                    compare_split: Some(0.5),
                });
                save_image_rgba(&od.join("rgm_600p_compare.png"), &cmp, tw, th, false).unwrap();
            }
        }
    }

    let tmp_dir = std::env::temp_dir().join("ntsc_rust_real_video_e2e");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let clip_mp4 = tmp_dir.join("Türkçe_Önizleme_ŞĞÜİÇö.mp4");
    let st_clip = std::process::Command::new(&tools.ffmpeg)
        .args(["-y", "-ss", "120", "-t", "10", "-i"])
        .arg(video_path)
        .args(["-c", "copy"])
        .arg(&clip_mp4)
        .output()
        .unwrap();
    assert!(st_clip.status.success());
    let clip_info = tools.probe_video(&clip_mp4).unwrap();

    let encs = tools.probe_hw_encoders();
    let hw_enc = encs
        .iter()
        .copied()
        .find(|&e| e == HwEncoder::Nvenc)
        .unwrap_or(HwEncoder::Libx264);

    let mut interlaced_rgm = rgm.clone();
    interlaced_rgm.interlaced = true;

    let out_mp4 = tmp_dir.join("out_hw_vhs.mp4");
    let h_mp4 = VideoExportHandle::start(
        ExportConfig {
            tools: tools.clone(),
            input: clip_info.clone(),
            output_path: out_mp4.clone(),
            render_w: w600,
            render_h: h600,
            upscale_2x: false,
            lossless: false,
            encoder: hw_enc,
            effect_enabled: Arc::new(AtomicBool::new(true)),
            live_preview_frames: Arc::new(AtomicBool::new(false)),
            audio: AudioParams {
                audio_process: true,
                ..Default::default()
            },
        },
        Arc::new(RwLock::new(interlaced_rgm)),
    );
    let st_mp4 = h_mp4.wait();
    assert!(st_mp4.finished_ok, "{:?}", st_mp4.message);
    assert_eq!(st_mp4.current_frame, st_mp4.total_frames);
    let p_mp4 = tools.probe_video(&out_mp4).unwrap();
    assert!(p_mp4.has_audio);
    assert_eq!((p_mp4.width, p_mp4.height), (w600, h600));
    assert!(p_mp4.duration_secs > 8.0);

    let out_mkv = tmp_dir.join("out_lossless_2x.mkv");
    let h_mkv = VideoExportHandle::start(
        ExportConfig {
            tools: tools.clone(),
            input: clip_info.clone(),
            output_path: out_mkv.clone(),
            render_w: w600,
            render_h: h600,
            upscale_2x: true,
            lossless: true,
            encoder: HwEncoder::Libx264,
            effect_enabled: Arc::new(AtomicBool::new(true)),
            live_preview_frames: Arc::new(AtomicBool::new(false)),
            audio: AudioParams::default(),
        },
        Arc::new(RwLock::new(rgm.clone())),
    );
    let st_mkv = h_mkv.wait();
    assert!(st_mkv.finished_ok, "{:?}", st_mkv.message);
    let p_mkv = tools.probe_video(&out_mkv).unwrap();
    assert!(p_mkv.has_audio);
    assert_eq!((p_mkv.width, p_mkv.height), (w600 * 2, h600 * 2));

    let clip_gif = tmp_dir.join("Türkçe_Önizleme_ŞĞÜİÇö.gif");
    let st_gif_in = std::process::Command::new(&tools.ffmpeg)
        .args(["-y", "-ss", "120", "-t", "2", "-i"])
        .arg(video_path)
        .args(["-vf", "fps=12,scale=426:240"])
        .arg(&clip_gif)
        .output()
        .unwrap();
    assert!(st_gif_in.status.success());
    let gif_info = tools.probe_video(&clip_gif).unwrap();
    let out_gif = tmp_dir.join("out_2x.gif");
    let h_gif = VideoExportHandle::start(
        ExportConfig {
            tools: tools.clone(),
            input: gif_info,
            output_path: out_gif.clone(),
            render_w: 426,
            render_h: 240,
            upscale_2x: true,
            lossless: false,
            encoder: HwEncoder::Libx264,
            effect_enabled: Arc::new(AtomicBool::new(true)),
            live_preview_frames: Arc::new(AtomicBool::new(false)),
            audio: AudioParams::default(),
        },
        Arc::new(RwLock::new(rgm.clone())),
    );
    let st_gif = h_gif.wait();
    assert!(st_gif.finished_ok, "{:?}", st_gif.message);
    let p_gif = tools.probe_video(&out_gif).unwrap();
    assert_eq!((p_gif.width, p_gif.height), (852, 480));
    assert!(!p_gif.has_audio);

    let out_cancel = tmp_dir.join("cancelled.mp4");
    let h_cancel = VideoExportHandle::start(
        ExportConfig {
            tools,
            input: clip_info,
            output_path: out_cancel,
            render_w: w600,
            render_h: h600,
            upscale_2x: false,
            lossless: false,
            encoder: HwEncoder::Libx264,
            effect_enabled: Arc::new(AtomicBool::new(true)),
            live_preview_frames: Arc::new(AtomicBool::new(false)),
            audio: AudioParams::default(),
        },
        Arc::new(RwLock::new(rgm)),
    );
    std::thread::sleep(std::time::Duration::from_millis(120));
    h_cancel.stop();
    let st_cancel = h_cancel.wait();
    assert!(!st_cancel.finished_ok);

    let leftovers: Vec<_> = std::fs::read_dir(&tmp_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("tmp_"))
        .collect();
    assert!(leftovers.is_empty());
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
