use crate::media::ffmpeg::{configure_hidden_cmd, FfmpegTools, VideoInfo};
use crossbeam_channel::{bounded, Receiver, RecvTimeoutError, SendTimeoutError, TryRecvError};
use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

pub struct LivePreviewStream {
    rx: Option<Receiver<(u32, Vec<u8>)>>,
    stop_flag: Arc<AtomicBool>,
    child: Option<Child>,
    reader_thread: Option<JoinHandle<()>>,
    pending_next: Option<(u32, Vec<u8>)>,
    eof: bool,
}

impl LivePreviewStream {
    pub fn start(
        tools: &FfmpegTools,
        info: &VideoInfo,
        start_frame: u32,
        target_w: u32,
        target_h: u32,
    ) -> Result<Self, String> {
        let clamped_start = start_frame.min(info.frame_count.saturating_sub(1));
        let ts = (clamped_start as f64) / info.fps.max(1.0);
        let vf = format!("scale={target_w}:{target_h}:flags=bilinear");

        let mut cmd = Command::new(&tools.ffmpeg);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            &format!("{ts:.6}"),
            "-i",
        ])
        .arg(&info.path)
        .args([
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
        configure_hidden_cmd(&mut cmd);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to start Live Preview stream: {e}"))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Missing ffmpeg stdout".to_string())?;

        let frame_bytes = (target_w * target_h * 4) as usize;
        let (tx, rx) = bounded::<(u32, Vec<u8>)>(4);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);

        let reader_thread = std::thread::spawn(move || {
            let mut idx = clamped_start;
            while !stop_clone.load(Ordering::Relaxed) {
                let mut buf = vec![0u8; frame_bytes];
                let mut filled = 0;
                while filled < frame_bytes && !stop_clone.load(Ordering::Relaxed) {
                    match stdout.read(&mut buf[filled..]) {
                        Ok(0) => return,
                        Ok(n) => filled += n,
                        Err(_) => return,
                    }
                }
                if stop_clone.load(Ordering::Relaxed) {
                    return;
                }
                let mut msg = Some((idx, buf));
                while let Some(item) = msg.take() {
                    if stop_clone.load(Ordering::Relaxed) {
                        return;
                    }
                    match tx.send_timeout(item, std::time::Duration::from_millis(20)) {
                        Ok(()) => break,
                        Err(SendTimeoutError::Timeout(returned)) => {
                            msg = Some(returned);
                        }
                        Err(SendTimeoutError::Disconnected(_)) => return,
                    }
                }
                idx = idx.saturating_add(1);
            }
        });

        Ok(Self {
            rx: Some(rx),
            stop_flag,
            child: Some(child),
            reader_thread: Some(reader_thread),
            pending_next: None,
            eof: false,
        })
    }

    pub fn try_pop_next_pair(&mut self, need_next: bool) -> Option<(u32, Vec<u8>, Option<Vec<u8>>)> {
        let Some(rx) = self.rx.as_ref() else {
            self.eof = true;
            return None;
        };
        let cur = if let Some(p) = self.pending_next.take() {
            p
        } else {
            match rx.try_recv() {
                Ok(v) => v,
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => {
                    self.eof = true;
                    return None;
                }
            }
        };

        if !need_next {
            return Some((cur.0, cur.1, None));
        }

        let next_opt = match rx.try_recv() {
            Ok(nxt) => {
                let bytes = nxt.1.clone();
                self.pending_next = Some(nxt);
                Some(bytes)
            }
            Err(TryRecvError::Disconnected) => Some(cur.1.clone()),
            Err(TryRecvError::Empty) => match rx.recv_timeout(std::time::Duration::from_millis(5)) {
                Ok(nxt) => {
                    let bytes = nxt.1.clone();
                    self.pending_next = Some(nxt);
                    Some(bytes)
                }
                Err(RecvTimeoutError::Disconnected) => Some(cur.1.clone()),
                Err(RecvTimeoutError::Timeout) => {
                    self.pending_next = Some(cur);
                    return None;
                }
            },
        };
        Some((cur.0, cur.1, next_opt))
    }

    pub fn is_eof(&self) -> bool {
        self.eof
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        drop(self.rx.take());
        self.pending_next = None;
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(handle) = self.reader_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LivePreviewStream {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::ffmpeg::FfmpegTools;

    #[test]
    fn live_preview_stream_reads_frames_and_cleans_child_on_drop() {
        let tools = FfmpegTools::discover().expect("ffmpeg required");
        let dir = std::env::temp_dir().join("ntsc_rust_stream_test");
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("clip.mp4");
        std::process::Command::new(&tools.ffmpeg)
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
        let info = tools.probe_video(&src).unwrap();
        let mut stream = LivePreviewStream::start(&tools, &info, 0, 160, 120).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(250));
        let popped = stream.try_pop_next_pair(true);
        assert!(popped.is_some());
        drop(stream);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_preview_stream_stop_does_not_deadlock_when_buffer_is_full() {
        let tools = FfmpegTools::discover().expect("ffmpeg required");
        let dir = std::env::temp_dir().join("ntsc_rust_stream_full_stop_test");
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("clip_long.mp4");
        let gen = std::process::Command::new(&tools.ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=160x120:rate=24:duration=2",
                "-c:v",
                "libx264",
                src.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(gen.status.success());
        let info = tools.probe_video(&src).unwrap();
        let mut stream = LivePreviewStream::start(&tools, &info, 0, 160, 120).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(400));
        let t0 = std::time::Instant::now();
        stream.stop();
        assert!(t0.elapsed() < std::time::Duration::from_secs(2));
        drop(stream);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
