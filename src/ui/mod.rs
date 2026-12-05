pub mod controls;
pub mod export_dialog;
pub mod theme;
pub mod viewport;
pub mod widgets;

use crate::engine::cpu::CpuProcessor;
use crate::engine::gpu::GpuProcessor;
use crate::engine::params::{builtin_presets, random_ntsc, AudioParams, NtscParams};
use crate::engine::{BackendKind, FrameJob};
use crate::media::export::{ExportConfig, VideoExportHandle};
use crate::media::ffmpeg::{FfmpegTools, FrameScrubber, HwEncoder, VideoInfo};
use crate::media::image_io::{load_image_from_url, load_image_rgba, resize_rgba_bilinear, save_image_rgba};
use crate::media::stream::LivePreviewStream;
use crate::media::{is_image_path, is_video_path, resize_to_height, IMAGE_EXTENSIONS, IMAGE_SAVE_EXTENSIONS, VIDEO_EXTENSIONS};
use controls::{default_height_for, render_controls_panel, MediaCapabilities};
use export_dialog::ConfigJsonDialogState;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use viewport::{render_bottom_dock, render_canvas, ViewportActions, ViewportState};

struct ScrubRequest {
    frame_idx: u32,
    w: u32,
    h: u32,
    need_next: bool,
}

struct ScrubResult {
    w: u32,
    h: u32,
    res: Result<(Vec<u8>, Option<Vec<u8>>), String>,
}

struct ScrubWorker {
    pending: Arc<(Mutex<Option<ScrubRequest>>, Condvar)>,
    stopped: Arc<AtomicBool>,
    rx: crossbeam_channel::Receiver<ScrubResult>,
    handle: Option<JoinHandle<()>>,
}

impl ScrubWorker {
    fn new(mut scrubber: FrameScrubber, ctx: egui::Context) -> Self {
        let pending: Arc<(Mutex<Option<ScrubRequest>>, Condvar)> =
            Arc::new((Mutex::new(None), Condvar::new()));
        let stopped = Arc::new(AtomicBool::new(false));
        let (tx, rx) = crossbeam_channel::unbounded();
        let p_c = Arc::clone(&pending);
        let s_c = Arc::clone(&stopped);
        let handle = std::thread::spawn(move || loop {
            let req = {
                let (lock, cvar) = &*p_c;
                let mut guard = lock.lock().unwrap();
                while guard.is_none() && !s_c.load(Ordering::Relaxed) {
                    guard = cvar.wait(guard).unwrap();
                }
                if s_c.load(Ordering::Relaxed) {
                    return;
                }
                guard.take().unwrap()
            };
            if s_c.load(Ordering::Relaxed) {
                return;
            }
            let res = scrubber.get_frame_pair(req.frame_idx, req.w, req.h, req.need_next);
            let _ = tx.send(ScrubResult {
                w: req.w,
                h: req.h,
                res,
            });
            ctx.request_repaint();
        });
        Self {
            pending,
            stopped,
            rx,
            handle: Some(handle),
        }
    }

    fn request(&self, req: ScrubRequest) {
        let (lock, cvar) = &*self.pending;
        let mut guard = lock.lock().unwrap();
        *guard = Some(req);
        cvar.notify_one();
    }

    fn try_recv_latest(&self) -> Option<ScrubResult> {
        let mut latest = None;
        while let Ok(item) = self.rx.try_recv() {
            latest = Some(item);
        }
        latest
    }
}

impl Drop for ScrubWorker {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::SeqCst);
        let (lock, cvar) = &*self.pending;
        let _g = lock.lock().unwrap();
        cvar.notify_all();
        drop(_g);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

enum LoadedMedia {
    None,
    Image {
        orig_rgba: Vec<u8>,
        orig_w: u32,
        orig_h: u32,
        work_rgba: Vec<u8>,
        work_w: u32,
        work_h: u32,
    },
    Video {
        info: VideoInfo,
        scrub_worker: ScrubWorker,
        cur_f1: Vec<u8>,
        cur_f2: Option<Vec<u8>>,
        work_w: u32,
        work_h: u32,
        live_stream: Option<LivePreviewStream>,
        last_live_tick: Instant,
    },
}

enum PreviewTex {
    GpuNative {
        tex_id: egui::TextureId,
        w: u32,
        h: u32,
    },
    CpuHandle {
        handle: egui::TextureHandle,
        w: u32,
        h: u32,
    },
}

#[derive(Debug, Clone, Default)]
pub struct StartupOptions {
    pub open_path: Option<PathBuf>,
    pub preset_name: Option<String>,
    pub compare_mode: bool,
}

pub struct NtscStudioApp {
    gpu: Option<GpuProcessor>,
    cpu: CpuProcessor,
    backend: BackendKind,
    adapter_label: String,
    tools: Option<FfmpegTools>,
    available_encoders: Vec<HwEncoder>,
    selected_encoder: HwEncoder,

    params: NtscParams,
    live_params: Arc<RwLock<NtscParams>>,
    audio: AudioParams,
    presets: Vec<(String, NtscParams)>,
    pro_mode: bool,

    media: LoadedMedia,
    preview_tex: Option<PreviewTex>,
    render_height: u32,
    upscale_2x: bool,
    effect_on: Arc<AtomicBool>,
    compare_mode: bool,
    compare_split: f32,
    lossless: bool,
    live_play: bool,
    current_frame: u32,
    render_live_view: Arc<AtomicBool>,
    frame_ms: f32,

    export_job: Option<VideoExportHandle>,
    export_paused: bool,
    export_progress: f32,
    status_text: String,

    json_dialog: ConfigJsonDialogState,
    url_dialog_open: bool,
    url_input: String,
    url_error: Option<String>,
    url_fetch_rx: Option<crossbeam_channel::Receiver<Result<(Vec<u8>, u32, u32), String>>>,
    encoder_probe_rx: Option<crossbeam_channel::Receiver<Vec<HwEncoder>>>,
    height_dirty: bool,
    pending_startup: Option<StartupOptions>,
}

impl NtscStudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::new_with_options(cc, StartupOptions::default())
    }

    pub fn new_with_options(cc: &eframe::CreationContext<'_>, opts: StartupOptions) -> Self {
        theme::apply_studio_theme(&cc.egui_ctx);

        let gpu = cc.wgpu_render_state.as_ref().and_then(|rs| {
            let name = rs.adapter.get_info().name;
            GpuProcessor::try_with_adapter_name(
                Arc::new(rs.device.clone()),
                Arc::new(rs.queue.clone()),
                name,
            )
        });
        let (backend, adapter_label) = match &gpu {
            Some(g) => (BackendKind::Gpu, format!("GPU: {}", g.adapter_name())),
            None => (BackendKind::Cpu, "CPU".to_string()),
        };

        let tools = FfmpegTools::discover();
        let available_encoders = vec![HwEncoder::Libx264];
        let selected_encoder = HwEncoder::Libx264;
        let encoder_probe_rx = tools.as_ref().map(|t| {
            let t_c = t.clone();
            let ctx_c = cc.egui_ctx.clone();
            let (tx, rx) = crossbeam_channel::bounded(1);
            std::thread::spawn(move || {
                let encs = t_c.probe_hw_encoders();
                let _ = tx.send(encs);
                ctx_c.request_repaint();
            });
            rx
        });

        let presets = builtin_presets();
        let mut params = random_ntsc(18);
        if let Some(name) = &opts.preset_name {
            if let Some((_, preset)) = presets.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)) {
                let keep_seed = params.seed;
                params = preset.clone();
                params.seed = keep_seed;
            }
        }
        let compare_mode = opts.compare_mode;
        let pending_startup = opts.open_path.clone().map(|p| StartupOptions {
            open_path: Some(p),
            preset_name: None,
            compare_mode,
        });
        let live_params = Arc::new(RwLock::new(params.clone()));

        Self {
            gpu,
            cpu: CpuProcessor::new(),
            backend,
            adapter_label,
            tools,
            available_encoders,
            selected_encoder,
            params,
            live_params,
            audio: AudioParams::default(),
            presets,
            pro_mode: false,
            media: LoadedMedia::None,
            preview_tex: None,
            render_height: 600,
            upscale_2x: false,
            effect_on: Arc::new(AtomicBool::new(true)),
            compare_mode,
            compare_split: 0.5,
            lossless: false,
            live_play: false,
            current_frame: 0,
            render_live_view: Arc::new(AtomicBool::new(false)),
            frame_ms: 0.0,
            export_job: None,
            export_paused: false,
            export_progress: 0.0,
            status_text: "Ready".to_string(),
            json_dialog: ConfigJsonDialogState::closed(),
            url_dialog_open: false,
            url_input: String::new(),
            url_error: None,
            url_fetch_rx: None,
            encoder_probe_rx,
            height_dirty: false,
            pending_startup,
        }
    }

    fn sync_live_params(&self) {
        if let Ok(mut g) = self.live_params.write() {
            *g = self.params.clone();
        }
    }

    fn stop_live_stream(&mut self) {
        self.live_play = false;
        if let LoadedMedia::Video { live_stream, .. } = &mut self.media {
            if let Some(mut s) = live_stream.take() {
                s.stop();
            }
        }
    }

    fn open_path(&mut self, path: PathBuf, frame: &eframe::Frame, ctx: &egui::Context) {
        if self.export_job.is_some() {
            return;
        }
        self.height_dirty = false;
        self.stop_live_stream();
        if is_image_path(&path) {
            match load_image_rgba(&path) {
                Ok((orig_rgba, orig_w, orig_h)) => {
                    self.render_height = default_height_for(orig_h);
                    let (work_w, work_h) = resize_to_height(orig_w, orig_h, self.render_height);
                    let work_rgba = resize_rgba_bilinear(&orig_rgba, orig_w, orig_h, work_w, work_h);
                    self.media = LoadedMedia::Image {
                        orig_rgba,
                        orig_w,
                        orig_h,
                        work_rgba,
                        work_w,
                        work_h,
                    };
                    self.current_frame = 0;
                    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("image");
                    self.status_text = format!("Loaded image: {fname}");
                    self.reprocess_current_frame(frame, ctx);
                }
                Err(e) => self.status_text = e,
            }
        } else if is_video_path(&path) {
            let Some(tools) = self.tools.clone() else {
                self.status_text = "ffmpeg/ffprobe missing — cannot open video".to_string();
                return;
            };
            match tools.probe_video(&path) {
                Ok(info) => {
                    self.render_height = default_height_for(info.height);
                    let (work_w, work_h) = resize_to_height(info.width, info.height, self.render_height);
                    let mut scrubber = FrameScrubber::new(tools, info.clone());
                    match scrubber.get_frame_pair(0, work_w, work_h, self.params.interlaced) {
                        Ok((cur_f1, cur_f2)) => {
                            let scrub_worker = ScrubWorker::new(scrubber, ctx.clone());
                            self.current_frame = 0;
                            self.media = LoadedMedia::Video {
                                info,
                                scrub_worker,
                                cur_f1,
                                cur_f2,
                                work_w,
                                work_h,
                                live_stream: None,
                                last_live_tick: Instant::now(),
                            };
                            self.status_text = format!(
                                "Loaded video: {}",
                                path.file_name().and_then(|n| n.to_str()).unwrap_or("video")
                            );
                            self.reprocess_current_frame(frame, ctx);
                        }
                        Err(e) => self.status_text = e,
                    }
                }
                Err(e) => self.status_text = e,
            }
        } else {
            self.status_text = format!(
                "Unsupported file type: {}",
                path.file_name().and_then(|n| n.to_str()).unwrap_or("file")
            );
        }
    }

    fn reload_working_resolution(&mut self, frame: &eframe::Frame, ctx: &egui::Context) {
        if self.export_job.is_some() {
            return;
        }
        self.stop_live_stream();
        match &mut self.media {
            LoadedMedia::None => return,
            LoadedMedia::Image {
                orig_rgba,
                orig_w,
                orig_h,
                work_rgba,
                work_w,
                work_h,
            } => {
                let (nw, nh) = resize_to_height(*orig_w, *orig_h, self.render_height);
                *work_w = nw;
                *work_h = nh;
                *work_rgba = resize_rgba_bilinear(orig_rgba, *orig_w, *orig_h, nw, nh);
                self.reprocess_current_frame(frame, ctx);
            }
            LoadedMedia::Video {
                info,
                scrub_worker,
                ..
            } => {
                let (nw, nh) = resize_to_height(info.width, info.height, self.render_height);
                scrub_worker.request(ScrubRequest {
                    frame_idx: self.current_frame,
                    w: nw,
                    h: nh,
                    need_next: self.params.interlaced,
                });
            }
        }
    }

    fn fetch_scrub_frame(&mut self) {
        self.stop_live_stream();
        if let LoadedMedia::Video {
            info,
            scrub_worker,
            ..
        } = &mut self.media
        {
            let (nw, nh) = resize_to_height(info.width, info.height, self.render_height);
            scrub_worker.request(ScrubRequest {
                frame_idx: self.current_frame,
                w: nw,
                h: nh,
                need_next: self.params.interlaced,
            });
        }
    }

    fn upload_cpu_rgba_texture(
        preview_tex: &mut Option<PreviewTex>,
        rs: Option<&egui_wgpu::RenderState>,
        rgba: &[u8],
        w: u32,
        h: u32,
        ctx: &egui::Context,
    ) {
        let color_img = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba);
        match preview_tex {
            Some(PreviewTex::CpuHandle { handle, w: cw, h: ch }) if *cw == w && *ch == h => {
                handle.set(color_img, egui::TextureOptions::LINEAR);
            }
            _ => {
                if let (Some(PreviewTex::GpuNative { tex_id, .. }), Some(render_state)) =
                    (preview_tex.take(), rs)
                {
                    render_state.renderer.write().free_texture(&tex_id);
                }
                let handle = ctx.load_texture("ntsc_cpu_preview", color_img, egui::TextureOptions::LINEAR);
                *preview_tex = Some(PreviewTex::CpuHandle { handle, w, h });
            }
        }
    }

    fn reprocess_current_frame(&mut self, frame: &eframe::Frame, ctx: &egui::Context) {
        let t0 = Instant::now();
        let effect = self.effect_on.load(Ordering::Relaxed);
        let compare = if self.compare_mode {
            Some(self.compare_split)
        } else {
            None
        };

        let (f1, f2, w, h) = match &self.media {
            LoadedMedia::None => return,
            LoadedMedia::Image {
                work_rgba,
                work_w,
                work_h,
                ..
            } => (work_rgba.as_slice(), None, *work_w, *work_h),
            LoadedMedia::Video {
                cur_f1,
                cur_f2,
                work_w,
                work_h,
                ..
            } => (cur_f1.as_slice(), cur_f2.as_deref(), *work_w, *work_h),
        };

        if !effect {
            Self::upload_cpu_rgba_texture(&mut self.preview_tex, frame.wgpu_render_state(), f1, w, h, ctx);
            self.frame_ms = t0.elapsed().as_secs_f32() * 1000.0;
            return;
        }

        let job = FrameJob {
            frame1: f1,
            frame2: if self.params.interlaced { f2 } else { None },
            width: w,
            height: h,
            frame_index: self.current_frame,
            params: &self.params,
            compare_split: compare,
        };

        if let (Some(gpu), Some(rs)) = (self.gpu.as_mut(), frame.wgpu_render_state()) {
            gpu.process_to_texture(&job);
            let view = gpu.ensure_output_texture(w, h);
            let mut renderer = rs.renderer.write();
            match &mut self.preview_tex {
                Some(PreviewTex::GpuNative { tex_id, w: tw, h: th }) if *tw == w && *th == h => {
                    renderer.update_egui_texture_from_wgpu_texture(
                        &rs.device,
                        view,
                        wgpu::FilterMode::Linear,
                        *tex_id,
                    );
                }
                _ => {
                    if let Some(PreviewTex::GpuNative { tex_id, .. }) = self.preview_tex.take() {
                        renderer.free_texture(&tex_id);
                    }
                    let tex_id = renderer.register_native_texture(
                        &rs.device,
                        view,
                        wgpu::FilterMode::Linear,
                    );
                    self.preview_tex = Some(PreviewTex::GpuNative { tex_id, w, h });
                }
            }
        } else {
            let out = self.cpu.process_rgba(&job);
            Self::upload_cpu_rgba_texture(&mut self.preview_tex, frame.wgpu_render_state(), &out, w, h, ctx);
        }

        self.frame_ms = t0.elapsed().as_secs_f32() * 1000.0;
    }

    fn save_current_image(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Images", IMAGE_SAVE_EXTENSIONS)
            .set_file_name("ntsc_out.png")
            .save_file()
        else {
            return;
        };

        let (f1, f2, w, h) = match &self.media {
            LoadedMedia::None => return,
            LoadedMedia::Image {
                orig_rgba,
                orig_w,
                orig_h,
                ..
            } => {
                let (rw, rh) = resize_to_height(*orig_w, *orig_h, self.render_height);
                (resize_rgba_bilinear(orig_rgba, *orig_w, *orig_h, rw, rh), None, rw, rh)
            }
            LoadedMedia::Video {
                cur_f1,
                cur_f2,
                work_w,
                work_h,
                ..
            } => (cur_f1.clone(), cur_f2.clone(), *work_w, *work_h),
        };

        let out_rgba = if !self.effect_on.load(Ordering::Relaxed) {
            f1
        } else {
            let job = FrameJob {
                frame1: &f1,
                frame2: if self.params.interlaced { f2.as_deref() } else { None },
                width: w,
                height: h,
                frame_index: self.current_frame,
                params: &self.params,
                compare_split: None,
            };
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.process_to_rgba(&job)
            } else {
                self.cpu.process_rgba(&job)
            }
        };

        match save_image_rgba(&path, &out_rgba, w, h, self.upscale_2x) {
            Ok(()) => self.status_text = format!(
                "Image saved: {}",
                path.file_name().and_then(|n| n.to_str()).unwrap_or("image")
            ),
            Err(e) => self.status_text = e,
        }
    }

    fn start_video_render(&mut self) {
        self.stop_live_stream();
        let Some(tools) = self.tools.clone() else {
            self.status_text = "ffmpeg missing".to_string();
            return;
        };
        let LoadedMedia::Video { info, .. } = &self.media else {
            return;
        };
        let (render_w, render_h) = resize_to_height(info.width, info.height, self.render_height);
        let default_ext = if self.lossless {
            "mkv"
        } else if info.is_gif {
            "gif"
        } else {
            "mp4"
        };
        let Some(mut out_path) = rfd::FileDialog::new()
            .add_filter("Video", &[default_ext])
            .set_file_name(format!("ntsc_render.{default_ext}"))
            .save_file()
        else {
            return;
        };
        if out_path.extension().is_none() {
            out_path.set_extension(default_ext);
        }
        self.sync_live_params();
        let cfg = ExportConfig {
            tools,
            input: info.clone(),
            output_path: out_path,
            render_w,
            render_h,
            upscale_2x: self.upscale_2x,
            lossless: self.lossless,
            encoder: self.selected_encoder,
            effect_enabled: Arc::clone(&self.effect_on),
            live_preview_frames: Arc::clone(&self.render_live_view),
            audio: self.audio.clone(),
        };
        self.export_paused = false;
        self.export_progress = 0.0;
        self.current_frame = 0;
        self.status_text = "Starting render...".to_string();
        self.export_job = Some(VideoExportHandle::start(cfg, Arc::clone(&self.live_params)));
    }
}

impl eframe::App for NtscStudioApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if let Some(startup) = self.pending_startup.take() {
            self.compare_mode = startup.compare_mode;
            if let Some(path) = startup.open_path {
                self.open_path(path, frame, ctx);
            }
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if let Some(path) = dropped.into_iter().next() {
            if self.export_job.is_none() {
                self.open_path(path, frame, ctx);
            }
        }

        if let Some(rx) = &self.encoder_probe_rx {
            match rx.try_recv() {
                Ok(encs) => {
                    self.encoder_probe_rx = None;
                    if !encs.is_empty() && self.export_job.is_none() {
                        self.available_encoders = encs;
                        self.selected_encoder = self.available_encoders[0];
                    }
                }
                Err(crossbeam_channel::TryRecvError::Empty) => {}
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    self.encoder_probe_rx = None;
                }
            }
        }

        if let Some(rx) = &self.url_fetch_rx {
            match rx.try_recv() {
                Ok(res) => {
                    self.url_fetch_rx = None;
                    if self.export_job.is_none() {
                        match res {
                            Ok((orig_rgba, orig_w, orig_h)) => {
                                self.stop_live_stream();
                                self.render_height = default_height_for(orig_h);
                                self.height_dirty = false;
                                let (work_w, work_h) = resize_to_height(orig_w, orig_h, self.render_height);
                                let work_rgba = resize_rgba_bilinear(&orig_rgba, orig_w, orig_h, work_w, work_h);
                                self.media = LoadedMedia::Image {
                                    orig_rgba,
                                    orig_w,
                                    orig_h,
                                    work_rgba,
                                    work_w,
                                    work_h,
                                };
                                self.current_frame = 0;
                                self.url_error = None;
                                self.url_dialog_open = false;
                                self.status_text = "Loaded image from URL".to_string();
                                self.reprocess_current_frame(frame, ctx);
                            }
                            Err(e) => {
                                self.url_error = Some(e.clone());
                                self.status_text = e;
                            }
                        }
                    }
                }
                Err(crossbeam_channel::TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(50));
                }
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    self.url_fetch_rx = None;
                    let msg = "URL fetch failed".to_string();
                    self.url_error = Some(msg.clone());
                    self.status_text = msg;
                }
            }
        }

        if self.export_job.is_none() && !self.live_play {
            let mut scrub_update: Option<ScrubResult> = None;
            if let LoadedMedia::Video { scrub_worker, .. } = &self.media {
                scrub_update = scrub_worker.try_recv_latest();
            }
            if let Some(sr) = scrub_update {
                match sr.res {
                    Ok((f1, f2)) => {
                        if let LoadedMedia::Video {
                            cur_f1,
                            cur_f2,
                            work_w,
                            work_h,
                            ..
                        } = &mut self.media
                        {
                            *work_w = sr.w;
                            *work_h = sr.h;
                            *cur_f1 = f1;
                            *cur_f2 = f2;
                        }
                        self.reprocess_current_frame(frame, ctx);
                    }
                    Err(e) => self.status_text = e,
                }
            }
        }

        if let Some(job) = &self.export_job {
            let st = job.poll_status_taking_preview();
            let total_f = st.total_frames.max(1);
            self.export_progress = (st.current_frame as f32) / (total_f as f32);
            self.status_text = st.message;
            let clamp_max = match &self.media {
                LoadedMedia::Video { info, .. } => info.frame_count.max(total_f),
                _ => total_f,
            };
            self.current_frame = st.current_frame.min(clamp_max);
            if let Some((rgba, pw, ph)) = st.preview_rgba {
                Self::upload_cpu_rgba_texture(&mut self.preview_tex, frame.wgpu_render_state(), &rgba, pw, ph, ctx);
            }
            if !st.is_running {
                self.export_job = None;
                self.export_paused = false;
                self.current_frame = self.current_frame.min(clamp_max.saturating_sub(1));
                ctx.request_repaint();
            } else {
                ctx.request_repaint_after(Duration::from_millis(33));
            }
        } else if self.live_play {
            let mut stepped = false;
            if let LoadedMedia::Video {
                info,
                cur_f1,
                cur_f2,
                live_stream,
                last_live_tick,
                ..
            } = &mut self.media
            {
                let frame_dur = Duration::from_secs_f64(1.0 / info.fps.max(1.0));
                if last_live_tick.elapsed() >= frame_dur {
                    if let Some(stream) = live_stream.as_mut() {
                        if let Some((idx, f1, f2)) = stream.try_pop_next_pair(self.params.interlaced) {
                            self.current_frame = idx;
                            *cur_f1 = f1;
                            *cur_f2 = f2;
                            *last_live_tick = Instant::now();
                            stepped = true;
                        } else if stream.is_eof() {
                            self.live_play = false;
                            if let Some(mut s) = live_stream.take() {
                                s.stop();
                            }
                        }
                    } else {
                        self.live_play = false;
                    }
                }
                if self.live_play {
                    ctx.request_repaint_after(Duration::from_millis(8));
                }
            }
            if stepped {
                self.reprocess_current_frame(frame, ctx);
            }
        }

        let mut params_changed = false;
        let mut seed_changed = false;
        let mut open_json = false;

        egui::TopBottomPanel::top("studio_header")
            .exact_height(44.0)
            .frame(
                egui::Frame::NONE
                    .fill(theme::BG_DOCK)
                    .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(14, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("NTSC Studio")
                            .color(theme::TEXT_PRIMARY)
                            .size(14.5)
                            .strong(),
                    );
                    let badge_col = match self.backend {
                        BackendKind::Gpu => theme::STATUS_OK,
                        BackendKind::Cpu => theme::ACCENT_AMBER,
                    };
                    egui::Frame::NONE
                        .fill(theme::BG_SURFACE)
                        .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                        .corner_radius(egui::CornerRadius::same(12))
                        .inner_margin(egui::Margin::symmetric(9, 3))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 5.0;
                                let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), egui::Sense::hover());
                                ui.painter().circle_filled(dot_rect.center(), 3.2, badge_col);
                                ui.label(egui::RichText::new(&self.adapter_label).color(theme::TEXT_SECONDARY).size(11.0));
                            });
                        });

                    match &self.media {
                        LoadedMedia::Image {
                            orig_w,
                            orig_h,
                            work_w,
                            work_h,
                            ..
                        } => {
                            let fps = if self.frame_ms > 0.01 { 1000.0 / self.frame_ms } else { 0.0 };
                            ui.label(
                                egui::RichText::new(format!(
                                    "{orig_w}x{orig_h} -> {work_w}x{work_h}  ·  {:.1} ms ({fps:.0} fps)",
                                    self.frame_ms
                                ))
                                .color(theme::TEXT_MUTED)
                                .size(11.5)
                                .monospace(),
                            );
                        }
                        LoadedMedia::Video {
                            info,
                            work_w,
                            work_h,
                            ..
                        } => {
                            let fps = if self.frame_ms > 0.01 { 1000.0 / self.frame_ms } else { 0.0 };
                            ui.label(
                                egui::RichText::new(format!(
                                    "{}x{} -> {work_w}x{work_h}  ·  {:.1} ms ({fps:.0} fps)",
                                    info.width, info.height, self.frame_ms
                                ))
                                .color(theme::TEXT_MUTED)
                                .size(11.5)
                                .monospace(),
                            );
                        }
                        LoadedMedia::None => {}
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        widgets::toggle_chip(ui, &mut self.pro_mode, "Pro Mode", true);
                        let has_media_any = !matches!(&self.media, LoadedMedia::None);
                        if ui
                            .add_enabled(has_media_any && self.export_job.is_none(), egui::Button::new("Save Image"))
                            .clicked()
                        {
                            self.save_current_image();
                        }
                        if ui.add_enabled(self.export_job.is_none(), egui::Button::new("URL")).clicked() {
                            self.url_dialog_open = true;
                            self.url_error = None;
                        }
                        if ui.add_enabled(self.export_job.is_none(), egui::Button::new("Open File")).clicked() {
                            let mut all_exts: Vec<&str> = Vec::new();
                            all_exts.extend_from_slice(VIDEO_EXTENSIONS);
                            all_exts.extend_from_slice(IMAGE_EXTENSIONS);
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("Supported Media", &all_exts)
                                .add_filter("Videos", VIDEO_EXTENSIONS)
                                .add_filter("Images", IMAGE_EXTENSIONS)
                                .pick_file()
                            {
                                self.open_path(p, frame, ctx);
                            }
                        }
                    });
                });
            });

        egui::SidePanel::left("left_controls")
            .resizable(true)
            .default_width(370.0)
            .width_range(330.0..=500.0)
            .frame(
                egui::Frame::NONE
                    .fill(theme::BG_SIDEBAR)
                    .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10, 10)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    params_changed |= render_controls_panel(
                        ui,
                        &mut self.params,
                        &mut self.audio,
                        &mut self.pro_mode,
                        &self.presets,
                        &mut seed_changed,
                        &mut open_json,
                    );
                });
            });

        if open_json && !self.json_dialog.open {
            self.json_dialog = ConfigJsonDialogState::from_params(&self.params);
        }
        if self.json_dialog.show(ctx, &mut self.params) {
            params_changed = true;
        }

        if seed_changed {
            let s = self.params.seed;
            let keep_interlaced = self.params.interlaced;
            self.params = random_ntsc(s);
            self.params.interlaced = keep_interlaced;
            params_changed = true;
        }
        if params_changed {
            self.sync_live_params();
            if self.export_job.is_none() && !self.live_play {
                let needs_f2 = matches!(&self.media, LoadedMedia::Video { cur_f2: None, .. }) && self.params.interlaced;
                if needs_f2 {
                    self.fetch_scrub_frame();
                } else {
                    self.reprocess_current_frame(frame, ctx);
                }
            }
        }

        if self.url_dialog_open {
            let mut do_fetch = false;
            let mut do_close = false;
            let is_fetching = self.url_fetch_rx.is_some();
            let can_load = !is_fetching && self.export_job.is_none();
            egui::Window::new("Open Image from URL")
                .collapsible(false)
                .show(ctx, |ui| {
                    let url_resp = ui.add_enabled(
                        !is_fetching,
                        egui::TextEdit::singleline(&mut self.url_input)
                            .hint_text("https://...")
                            .desired_width(360.0),
                    );
                    if url_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        do_fetch = true;
                    }
                    if is_fetching {
                        ui.label("Fetching image...");
                    }
                    if let Some(err) = &self.url_error {
                        ui.label(egui::RichText::new(err).color(theme::STATUS_ERR));
                    }
                    ui.horizontal(|ui| {
                        if ui.add_enabled(can_load, egui::Button::new("Load")).clicked() {
                            do_fetch = true;
                        }
                        if ui.button("Cancel").clicked() {
                            do_close = true;
                        }
                    });
                });
            if do_close {
                self.url_dialog_open = false;
                self.url_fetch_rx = None;
                self.url_error = None;
                if self.status_text == "Fetching image from URL..." {
                    self.status_text = "Ready".to_string();
                }
            }
            if do_fetch && can_load {
                self.url_error = None;
                let url = self.url_input.trim().to_string();
                let (tx, rx) = crossbeam_channel::bounded(1);
                let ctx_c = ctx.clone();
                std::thread::spawn(move || {
                    let res = load_image_from_url(&url);
                    let _ = tx.send(res);
                    ctx_c.request_repaint();
                });
                self.url_fetch_rx = Some(rx);
                self.status_text = "Fetching image from URL...".to_string();
            }
        }

        let caps = MediaCapabilities::new(self.tools.as_ref(), self.backend);
        let tex_info = self.preview_tex.as_ref().map(|t| match t {
            PreviewTex::GpuNative { tex_id, w, h } => (*tex_id, *w, *h),
            PreviewTex::CpuHandle { handle, w, h } => (handle.id(), *w, *h),
        });
        let (has_media, has_video, orig_wh, render_wh, total_frames, fps) = match &self.media {
            LoadedMedia::None => (false, false, (0, 0), (0, 0), 0, 24.0),
            LoadedMedia::Image {
                orig_w,
                orig_h,
                work_w,
                work_h,
                ..
            } => (true, false, (*orig_w, *orig_h), (*work_w, *work_h), 0, 24.0),
            LoadedMedia::Video {
                info, work_w, work_h, ..
            } => (true, true, (info.width, info.height), (*work_w, *work_h), info.frame_count, info.fps),
        };

        let mut effect_val = self.effect_on.load(Ordering::Relaxed);
        let mut live_render_val = self.render_live_view.load(Ordering::Relaxed);

        let mut vst = ViewportState {
            texture: tex_info,
            has_media,
            has_video,
            orig_wh,
            render_wh,
            frame_ms: self.frame_ms,
            fps,
            live_play: &mut self.live_play,
            current_frame: &mut self.current_frame,
            total_frames,
            render_live_view: &mut live_render_val,
            render_height: &mut self.render_height,
            upscale_2x: &mut self.upscale_2x,
            effect_on: &mut effect_val,
            compare_mode: &mut self.compare_mode,
            compare_split: &mut self.compare_split,
            lossless: &mut self.lossless,
            available_encoders: &self.available_encoders,
            selected_encoder: &mut self.selected_encoder,
            is_rendering: self.export_job.is_some(),
            is_paused: self.export_paused,
            render_progress: self.export_progress,
            status_text: &self.status_text,
            ffmpeg_warning: caps.ffmpeg_warning(),
        };

        let mut act = ViewportActions::default();
        let dock_act = egui::TopBottomPanel::bottom("studio_dock")
            .frame(
                egui::Frame::NONE
                    .fill(theme::BG_DOCK)
                    .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(14, 10)),
            )
            .show(ctx, |ui| render_bottom_dock(ui, &mut vst))
            .inner;
        act.merge(dock_act);

        let canvas_act = egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(theme::BG_CANVAS))
            .show(ctx, |ui| render_canvas(ui, &mut vst))
            .inner;
        act.merge(canvas_act);

        self.effect_on.store(effect_val, Ordering::Relaxed);
        self.render_live_view.store(live_render_val, Ordering::Relaxed);

        if act.open_file && self.export_job.is_none() {
            let mut all_exts: Vec<&str> = Vec::new();
            all_exts.extend_from_slice(VIDEO_EXTENSIONS);
            all_exts.extend_from_slice(IMAGE_EXTENSIONS);
            if let Some(p) = rfd::FileDialog::new()
                .add_filter("Supported Media", &all_exts)
                .add_filter("Videos", VIDEO_EXTENSIONS)
                .add_filter("Images", IMAGE_EXTENSIONS)
                .pick_file()
            {
                self.open_path(p, frame, ctx);
            }
        }
        if act.open_url && self.export_job.is_none() {
            self.url_dialog_open = true;
            self.url_error = None;
        }
        if act.height_changed {
            if act.height_committed || !act.height_interacting {
                self.height_dirty = false;
                self.reload_working_resolution(frame, ctx);
            } else {
                self.height_dirty = true;
            }
        } else if act.height_committed && self.height_dirty {
            self.height_dirty = false;
            self.reload_working_resolution(frame, ctx);
        }
        if act.scrub_changed {
            self.fetch_scrub_frame();
        }
        if act.toggle_live_play {
            if self.live_play {
                if let (Some(tools), LoadedMedia::Video { info, work_w, work_h, live_stream, last_live_tick, .. }) =
                    (&self.tools, &mut self.media)
                {
                    match LivePreviewStream::start(tools, info, self.current_frame, *work_w, *work_h) {
                        Ok(stream) => {
                            *live_stream = Some(stream);
                            *last_live_tick = Instant::now();
                        }
                        Err(e) => {
                            self.live_play = false;
                            self.status_text = e;
                        }
                    }
                }
            } else {
                self.stop_live_stream();
            }
        }
        if act.refresh_frame || act.compare_changed || act.effect_toggled {
            if self.export_job.is_none() && !self.live_play {
                let needs_f2 = matches!(&self.media, LoadedMedia::Video { cur_f2: None, .. }) && self.params.interlaced;
                if needs_f2 {
                    self.fetch_scrub_frame();
                } else {
                    self.reprocess_current_frame(frame, ctx);
                }
            }
        }
        if act.save_image {
            self.save_current_image();
        }
        if act.render_video {
            if self.height_dirty {
                self.height_dirty = false;
                self.reload_working_resolution(frame, ctx);
            }
            self.start_video_render();
        }
        if act.toggle_pause {
            if let Some(job) = &self.export_job {
                self.export_paused = !self.export_paused;
                job.set_paused(self.export_paused);
            }
        }
        if act.stop_render {
            if let Some(job) = &self.export_job {
                job.stop();
            }
        }
    }

    fn on_exit(&mut self) {
        self.stop_live_stream();
        self.media = LoadedMedia::None;
        if let Some(job) = self.export_job.take() {
            job.stop();
            let _ = job.wait();
        }
    }
}
