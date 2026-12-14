//! Worker — runs the capture -> matte -> composite -> virtual-cam loop in a thread so a
//! GUI (or the CLI) can start/stop it and change options live.

use crate::background::{blur_background_image, load_background_image, solid_color_background};
use crate::camera::{FrameGrabber, FrameReader};
use crate::color::{apply_dell_color, DEFAULT_COLOR_PRESET};
use crate::compositor::Compositor;
use crate::engine::rvm::default_dsr;
use crate::engine::{make_engine, Device, EngineParams};
use crate::geometry::{crop_pixels, fit_rect, normalize_rotation, ZOOM_MAX, ZOOM_MIN};
use crate::imgproc::{self, Bgr, Interp};
use crate::models::DEFAULT_MODEL;
use crate::pipeline::{Job, OutputPipeline, OutputShared};
use crate::util::{file_name, panic_text, LockExt};
use crate::virtualcam::VirtualCam;
use crate::vlog;
use anyhow::{anyhow, bail, Result};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BgMode {
    /// Virtual background OFF: the raw camera frame on a black canvas.
    Off,
    /// Blur the real background.
    Blur,
    /// A background picture (falls back to blur when it cannot be read).
    Image,
    /// A solid colour.
    Color,
}

/// What to do about the virtual camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VcamMode {
    /// Fail when it cannot be opened (GUI).
    Required,
    /// Warn and continue preview-only (CLI default).
    Optional,
    /// Never open it (`--no-virtualcam`).
    Disabled,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub camera: usize,
    pub width: u32,
    pub height: u32,
    pub out_width: Option<u32>,
    pub out_height: Option<u32>,
    pub fps: u32,
    pub mode: BgMode,
    pub bg_path: Option<PathBuf>,
    /// BGR
    pub color: (u8, u8, u8),
    pub blur_image: bool,
    pub blur_strength: f32,
    pub mirror: bool,
    pub multi_person: bool,
    pub downsample: Option<f32>,
    pub threads: Option<usize>,
    pub device: Device,
    pub model: Option<String>,
    /// Normalized (x0, y0, x1, y1) of the camera frame to use, or `None` for all of it.
    pub crop: Option<[f32; 4]>,
    pub color_preset: String,
    /// brightness, contrast, warmth, tint, saturation (used by "Custom Color")
    pub color_values: [i32; 5],
    /// degrees clockwise
    pub rotation: u32,
    pub zoom: f32,
    /// Matte threshold, 0 = off (see `Compositor::set_threshold`). Live.
    pub threshold: f32,
    pub vcam: VcamMode,
    /// Run the webcam and the model only while a video app is using the virtual camera.
    /// In between, the virtual camera stays published with a black frame (standby).
    /// Needs the virtual camera (ignored with `VcamMode::Disabled`).
    pub on_demand: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            camera: 0,
            width: 1280,
            height: 720,
            out_width: None,
            out_height: None,
            fps: 30,
            mode: BgMode::Image,
            bg_path: None,
            color: (64, 177, 0),
            blur_image: false,
            blur_strength: 1.0,
            mirror: false,
            multi_person: false,
            downsample: None,
            threads: None,
            device: Device::Auto,
            model: Some(DEFAULT_MODEL.to_string()),
            crop: None,
            color_preset: DEFAULT_COLOR_PRESET.to_string(),
            color_values: [0; 5],
            rotation: 0,
            zoom: 1.0,
            threshold: 0.0,
            vcam: VcamMode::Required,
            on_demand: false,
        }
    }
}

impl Config {
    /// True when going from `self` to `other` needs the capture / engine / virtual-cam
    /// pipeline rebuilt (vs applied in place each frame). Everything else (mirror,
    /// downsample, one-person, background, colour, zoom) applies live on the next frame.
    fn needs_restart(&self, other: &Config) -> bool {
        self.crop != other.crop
            || self.camera != other.camera
            || self.width != other.width
            || self.height != other.height
            || self.out_width != other.out_width
            || self.out_height != other.out_height
            || self.fps != other.fps
            || self.threads != other.threads
            || self.device != other.device
            || self.rotation != other.rotation
            || self.model != other.model
            || self.vcam != other.vcam
            || self.on_demand != other.on_demand
    }

    /// True when this config runs the camera only while an app is watching.
    fn standby_enabled(&self) -> bool {
        self.on_demand && self.vcam != VcamMode::Disabled
    }

    /// The virtual-camera size in on-demand mode. It must be known before the webcam is
    /// opened (the queue stays open across sessions), so it is the output size when one
    /// is set, else the requested capture size.
    fn on_demand_size(&self) -> (usize, usize) {
        let w = self.out_width.filter(|v| *v > 0).unwrap_or(self.width) as usize;
        let h = self.out_height.filter(|v| *v > 0).unwrap_or(self.height) as usize;
        ((w & !1).max(2), (h & !1).max(2))
    }

    fn engine_params(&self) -> EngineParams {
        EngineParams {
            model: self.model.clone(),
            downsample: self.downsample,
            threads: self.threads,
            device: self.device,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunState {
    Stopped,
    /// On-demand mode, no app watching: the virtual camera is published, the webcam
    /// and the model are off.
    Standby,
    Starting,
    Running,
    Error,
}

/// On-demand mode: how long no app may be watching before the webcam and the model are
/// turned off. Rides out the brief drops of the consumer count while an app streams.
const IDLE_STOP: Duration = Duration::from_secs(5);

/// A snapshot of the worker for the UI.
#[derive(Clone, Debug)]
pub struct Status {
    pub state: RunState,
    pub running: bool,
    pub error: Option<String>,
    pub fps: f32,
    /// Name of the virtual camera device in use.
    pub device: Option<String>,
    /// Set when the image background fell back to blur.
    pub bg_warning: Option<String>,
    pub provider: String,
    pub device_note: String,
    /// (w, h) of the full camera frame (after rotation).
    pub raw_size: Option<(usize, usize)>,
    /// (x, y, w, h) of the camera inside the output, or `None`.
    pub cam_rect: Option<(usize, usize, usize, usize)>,
    /// (w, h) the camera delivers after rotation and crop.
    pub cap_size: Option<(usize, usize)>,
    /// (w, h) of the frame sent to the virtual camera.
    pub out_size: Option<(usize, usize)>,
}

impl Default for Status {
    fn default() -> Self {
        Status {
            state: RunState::Stopped,
            running: false,
            error: None,
            fps: 0.0,
            device: None,
            bg_warning: None,
            provider: String::new(),
            device_note: String::new(),
            raw_size: None,
            cam_rect: None,
            cap_size: None,
            out_size: None,
        }
    }
}

struct Inner {
    cfg: Mutex<Config>,
    status: Mutex<Status>,
    stop: AtomicBool,
    restart: AtomicBool,
    bg_dirty: AtomicBool,
    /// On-demand mode: run the webcam for the preview even with no app watching.
    preview: AtomicBool,
    /// newest FULL camera frame (after rotation), for the crop tab
    raw: Mutex<Option<Arc<Bgr>>>,
    output: Mutex<Option<Arc<OutputShared>>>,
}

pub struct VCamWorker {
    inner: Arc<Inner>,
    done: Mutex<Option<mpsc::Receiver<()>>>,
}

impl Default for VCamWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl VCamWorker {
    pub fn new() -> Self {
        VCamWorker {
            inner: Arc::new(Inner {
                cfg: Mutex::new(Config::default()),
                status: Mutex::new(Status::default()),
                stop: AtomicBool::new(false),
                restart: AtomicBool::new(false),
                bg_dirty: AtomicBool::new(false),
                preview: AtomicBool::new(false),
                raw: Mutex::new(None),
                output: Mutex::new(None),
            }),
            done: Mutex::new(None),
        }
    }

    // ---- public, thread-safe ----

    /// Change settings. A pipeline-shape change while live reconnects automatically
    /// (no manual OFF/ON).
    pub fn configure<F: FnOnce(&mut Config)>(&self, f: F) {
        let restart = {
            let mut cfg = self.inner.cfg.locked();
            let old = cfg.clone();
            f(&mut *cfg);
            old.needs_restart(&*cfg)
        };
        if restart && self.status().running {
            self.inner.restart.store(true, Ordering::SeqCst);
        }
    }

    pub fn config(&self) -> Config {
        self.inner.cfg.locked().clone()
    }

    pub fn set_background(&self, mode: BgMode, path: Option<PathBuf>, color: Option<(u8, u8, u8)>, blur_image: Option<bool>) {
        {
            let mut cfg = self.inner.cfg.locked();
            cfg.mode = mode;
            if let Some(p) = path {
                cfg.bg_path = Some(p);
            }
            if let Some(c) = color {
                cfg.color = c;
            }
            if let Some(b) = blur_image {
                cfg.blur_image = b;
            }
        }
        self.inner.bg_dirty.store(true, Ordering::SeqCst);
    }

    /// Blur intensity for both the live blur mode and a blurred image background.
    /// Rebuilds the compositor (like `set_background`) rather than applying per-frame,
    /// since the sigma is baked into the compositor.
    pub fn set_blur_strength(&self, strength: f32) {
        self.inner.cfg.locked().blur_strength = strength;
        self.inner.bg_dirty.store(true, Ordering::SeqCst);
    }

    /// Live quality/speed balance (RVM downsample_ratio). Takes effect on the next
    /// frame while running; also remembered for the next start.
    /// On-demand mode: keep the webcam running for the preview, as if an app were
    /// watching (so the picture can be checked before a meeting). Turning it off goes
    /// back to standby 5 seconds later unless an app is using the camera. No effect
    /// on the always-on mode.
    pub fn set_preview(&self, on: bool) {
        self.inner.preview.store(on, Ordering::SeqCst);
    }

    pub fn preview(&self) -> bool {
        self.inner.preview.load(Ordering::SeqCst)
    }

    pub fn set_quality(&self, downsample: f32) {
        self.inner.cfg.locked().downsample = Some(downsample);
    }

    pub fn status(&self) -> Status {
        let mut st = self.inner.status.locked().clone();
        if let Some(out) = self.inner.output.locked().as_ref() {
            if let Ok(r) = out.cam_rect.lock() {
                st.cam_rect = *r;
            }
        }
        st
    }

    /// The latest processed (output) frame, or `None` when stopped.
    pub fn latest_frame(&self) -> Option<Arc<Bgr>> {
        let out = self.inner.output.locked().clone()?;
        out.preview_reads.fetch_add(1, Ordering::Relaxed); // someone is watching
        let frame = out.latest.lock().ok()?.clone();
        frame
    }

    /// The newest full (uncropped, unmirrored) camera frame, or `None` when stopped.
    pub fn latest_raw_frame(&self) -> Option<Arc<Bgr>> {
        self.inner.raw.locked().clone()
    }

    pub fn start(&self) {
        {
            let st = self.inner.status.locked();
            if st.running || st.state == RunState::Starting {
                return;
            }
        }
        self.inner.stop.store(false, Ordering::SeqCst);
        {
            let mut st = self.inner.status.locked();
            st.error = None;
            st.state = RunState::Starting;
        }
        let (done_tx, done_rx) = mpsc::channel::<()>();
        *self.done.locked() = Some(done_rx);
        let inner = self.inner.clone();
        let spawned = thread::Builder::new().name("vcam-worker".into()).spawn(move || {
            worker_loop(&inner);
            let _ = done_tx.send(());
        });
        if let Err(e) = spawned {
            let mut st = self.inner.status.locked();
            st.error = Some(format!("could not start the worker thread: {}", e));
            st.state = RunState::Error;
        }
    }

    pub fn stop(&self) {
        self.inner.preview.store(false, Ordering::SeqCst);
        self.inner.stop.store(true, Ordering::SeqCst);
        if let Some(rx) = self.done.locked().take() {
            let _ = rx.recv_timeout(Duration::from_secs(3));
        }
    }
}

impl Drop for VCamWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---- internal ----

/// `cam` = the (cropped) camera image, `full` = the uncropped camera frame that sets
/// the scale, so cropping never enlarges what is left.
fn build_compositor(
    cfg: &Config,
    cam: (usize, usize),
    full: (usize, usize),
    out: (usize, usize),
) -> (Compositor, Option<String>) {
    let (mut comp, warning) = build_compositor_for(cfg, cam, out);
    comp.set_scale_reference(full);
    (comp, warning)
}

fn build_compositor_for(cfg: &Config, cam: (usize, usize), out: (usize, usize)) -> (Compositor, Option<String>) {
    let (width, height) = out;
    match cfg.mode {
        BgMode::Off => {
            // Virtual background OFF: the raw camera frame on a black canvas.
            let bg = solid_color_background((0, 0, 0), width, height);
            return (Compositor::new(width, height, Some(bg), false, 1.0, cam), None);
        }
        BgMode::Color => {
            let bg = solid_color_background(cfg.color, width, height);
            return (Compositor::new(width, height, Some(bg), false, 1.0, cam), None);
        }
        _ => {}
    }
    let strength = cfg.blur_strength;
    let mut warning = None;
    if cfg.mode == BgMode::Image {
        if let Some(path) = cfg.bg_path.as_ref() {
            if !path.is_file() {
                warning = Some(format!("background image not found: {}", file_name(path)));
            } else {
                match load_background_image(path, width, height) {
                    Ok(mut bg) => {
                        if cfg.blur_image {
                            bg = blur_background_image(&bg, strength);
                        }
                        return (Compositor::new(width, height, Some(bg), false, 1.0, cam), None);
                    }
                    Err(_) => {
                        warning = Some(format!("can't read background image: {}", file_name(path)));
                    }
                }
            }
            // missing/unreadable image -> fall back to blur (warning shown in the UI)
        }
    }
    // blur (and fallback when no image chosen)
    (Compositor::new(width, height, None, true, strength, cam), warning)
}

/// Waits before retrying after a failure: the 1st, 2nd, 3rd and later failures in a row.
const RETRY_DELAYS: [u64; 4] = [3, 10, 30, 60];

/// A session that ran this long before failing counts as a fresh failure (the retry
/// delay starts over).
const HEALTHY_RUN: Duration = Duration::from_secs(60);

/// One pass of the outer loop: standby (on demand) and then a session.
/// `Ok(())` = ended normally (stop, a setting changed, or no app is watching anymore).
fn run_once(inner: &Arc<Inner>, keep: &mut Option<VirtualCam>) -> Result<()> {
    let cfg = inner.cfg.locked().clone();
    if cfg.standby_enabled() {
        if !standby(inner, &cfg, keep)? {
            return Ok(()); // stop, or a setting changed
        }
    } else {
        *keep = None;
    }
    inner.status.locked().state = RunState::Starting;
    run_session(inner, keep)
}

fn worker_loop(inner: &Arc<Inner>) {
    // Outer loop: a session runs until stop or until a pipeline-shape change
    // (camera/resolution/engine) requests a reconnect, then rebuilds — so the user can
    // change any option without clicking OFF/ON.
    //
    // A failure (camera unplugged or busy in another app, GPU reset, a panic in the
    // processing code) does not turn vcam off: the error is shown and the session is
    // tried again after a short wait, so the virtual camera comes back by itself.
    let mut failures: usize = 0;
    // On-demand mode keeps the virtual camera open between sessions: a video app holds
    // the queue while it streams, so closing and re-creating it would fail.
    let mut keep: Option<VirtualCam> = None;
    while !inner.stop.load(Ordering::SeqCst) {
        inner.restart.store(false, Ordering::SeqCst);
        let started = Instant::now();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_once(inner, &mut keep)));
        let msg = match outcome {
            Ok(Ok(())) => {
                failures = 0;
                continue;
            }
            Ok(Err(e)) => e.to_string(),
            Err(payload) => {
                keep = None; // don't trust what a panic left half-done
                format!("internal error: {}", panic_text(payload.as_ref()))
            }
        };
        if started.elapsed() >= HEALTHY_RUN {
            failures = 0;
        }
        let wait = RETRY_DELAYS[failures.min(RETRY_DELAYS.len() - 1)];
        failures += 1;
        vlog!("[vcam] ERROR: {} (retrying in {} s)", msg, wait);
        *inner.raw.locked() = None;
        *inner.output.locked() = None;
        {
            let mut st = inner.status.locked();
            // still "on": Turn OFF stops the retries
            st.running = true;
            st.state = RunState::Error;
            st.fps = 0.0;
            st.cam_rect = None;
            st.error = Some(format!("{} \u{2014} retrying in {} s", msg, wait));
        }
        let until = Instant::now() + Duration::from_secs(wait);
        while Instant::now() < until && !inner.stop.load(Ordering::SeqCst) && !inner.restart.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(100));
        }
    }
    drop(keep); // closes the virtual camera
    *inner.raw.locked() = None;
    *inner.output.locked() = None;
    let mut st = inner.status.locked();
    st.running = false;
    st.device = None;
    st.cam_rect = None;
    st.error = None;
    st.state = RunState::Stopped;
}

/// On-demand mode: publish the virtual camera with a black frame (no webcam, no model)
/// and wait until a video app opens it. `Ok(true)` = an app is watching; `Ok(false)` =
/// stop or a setting change was requested.
fn standby(inner: &Arc<Inner>, cfg: &Config, keep: &mut Option<VirtualCam>) -> Result<bool> {
    let (w, h) = cfg.on_demand_size();
    if keep.as_ref().is_some_and(|c| c.size() != (w, h)) {
        *keep = None; // output size changed while idle
    }
    if keep.is_none() {
        *keep = Some(VirtualCam::open(w, h, cfg.fps as f64)?);
    }
    let cam = keep.as_mut().expect("opened above");
    *inner.output.locked() = None; // no preview while idle
    *inner.raw.locked() = None;
    {
        let mut st = inner.status.locked();
        st.state = RunState::Standby;
        st.running = true;
        st.error = None;
        st.fps = 0.0;
        st.device = Some(cam.device().to_string());
        st.out_size = Some((w, h));
        st.cam_rect = None;
    }
    vlog!("[vcam] Standby: the webcam starts when an app uses '{}'", cam.device());
    let black = Bgr::new(w, h);
    let mut last_send: Option<Instant> = None;
    while !inner.stop.load(Ordering::SeqCst) && !inner.restart.load(Ordering::SeqCst) {
        if cam.consumers() > 0 {
            vlog!("[vcam] An app opened the virtual camera -> starting");
            return Ok(true);
        }
        if inner.preview.load(Ordering::SeqCst) {
            vlog!("[vcam] Preview requested -> starting");
            return Ok(true);
        }
        // One frame a second keeps the camera visible to apps (OBS repeats it).
        if last_send.map_or(true, |t| t.elapsed() >= Duration::from_secs(1)) {
            cam.send(&black);
            last_send = Some(Instant::now());
        }
        thread::sleep(Duration::from_millis(250));
    }
    Ok(false)
}

/// Where the camera image goes in this session (fixed until the session restarts).
#[derive(Clone, Copy)]
struct FrameGeom {
    crop_px: Option<(usize, usize, usize, usize)>,
    /// camera image size after the crop
    width: usize,
    height: usize,
    scale_ref: (usize, usize),
    out_w: usize,
    out_h: usize,
}

/// A camera frame made ready for the model, with the live settings read for it.
struct Prepared {
    seq: u64,
    frame: Bgr,
    dsr: f32,
    multi: bool,
    bg_off: bool,
    zoom: f32,
    threshold: f32,
    /// how long preparing took
    cost: Duration,
}

/// Crop, mirror, colour, and shrink to the size it is shown at: everything the frame
/// needs before the model sees it.
fn prepare(inner: &Inner, raw: Arc<Bgr>, seq: u64, g: &FrameGeom) -> Prepared {
    let started = Instant::now();
    *inner.raw.locked() = Some(raw.clone()); // full frame, for the crop tab
    let (mirror, want_dsr, multi, bg_off, preset, color_values, zoom, threshold) = {
        let c = inner.cfg.locked();
        (
            c.mirror,
            c.downsample,
            c.multi_person,
            c.mode == BgMode::Off,
            c.color_preset.clone(),
            c.color_values,
            c.zoom,
            c.threshold,
        )
    };
    // the rest of the camera frame is dropped
    let mut frame: Bgr = match (g.crop_px, mirror) {
        (Some((x0, y0, x1, y1)), false) => imgproc::crop(&raw, x0, y0, x1, y1),
        (Some((x0, y0, x1, y1)), true) => imgproc::flip_horizontal(&imgproc::crop(&raw, x0, y0, x1, y1)),
        // mirror straight from the camera frame (one full-frame copy less)
        (None, true) => imgproc::flip_horizontal(&raw),
        (None, false) => (*raw).clone(),
    };
    // Dell-style colour management: after the mirror, before matting.
    apply_dell_color(&mut frame, &preset, color_values);
    // Matte at the size the person is shown. With zoom > 1 (or an output smaller than
    // the camera) the compositor shrinks the result anyway, so shrink the frame first:
    // the same output pixels for much less work (GTX 1050 Ti, dsr 0.375: 1280x720
    // 49 ms, 854x480 24 ms), and no resampling blur on the matte afterwards.
    // downsample_ratio is scaled up by the same factor so the coarse pass keeps the
    // resolution the Quality setting asks for.
    let base_dsr = want_dsr.unwrap_or_else(|| default_dsr(g.width, g.height));
    let (_, _, rw, rh) = fit_rect(g.width, g.height, g.scale_ref, g.out_w, g.out_h, true, zoom.clamp(ZOOM_MIN, ZOOM_MAX));
    let (tw, th) = (rw.max(16) as usize, rh.max(16) as usize);
    let (frame, dsr) = if !bg_off && tw < frame.w && th < frame.h {
        let small = imgproc::resize_bgr(&frame, tw, th, Interp::Area);
        (small, (base_dsr * g.width as f32 / tw as f32).min(1.0))
    } else {
        (frame, base_dsr)
    };
    Prepared { seq, frame, dsr, multi, bg_off, zoom, threshold, cost: started.elapsed() }
}

/// Sets the flag when dropped, also when the inference panics (so the helper thread,
/// which the scope waits for, always finishes).
struct SetOnDrop<'a>(&'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Runs on a helper thread while the model works on the current frame: prepares the
/// camera frame that will be matted next, so the GPU doesn't wait for the CPU.
///
/// To keep the latency, it prepares the newest frame, not the first one to arrive; and
/// to save CPU, it skips a frame when another one will still arrive before the model
/// is done (`busy_until`, from the measured inference time). A skipped frame is picked
/// up anyway if the model finishes early. `done` = the model has finished.
#[allow(clippy::too_many_arguments)]
fn prepare_next(
    inner: &Inner,
    reader: &FrameReader,
    mut last_seq: u64,
    g: &FrameGeom,
    done: &AtomicBool,
    busy_until: Instant,
    frame_interval: Duration,
    prep_cost: Duration,
) -> Option<Prepared> {
    let mut best: Option<Prepared> = None;
    let mut done_at: Option<Instant> = None;
    loop {
        if inner.stop.load(Ordering::SeqCst) || inner.restart.load(Ordering::SeqCst) || !reader.running() {
            return best;
        }
        let finished = done.load(Ordering::SeqCst);
        let (seq, frame) = reader.read();
        if let Some(raw) = frame {
            // Skip this frame only if a newer one will still arrive (and be ready)
            // before the model is done.
            let another_will_come = Instant::now() + frame_interval + prep_cost < busy_until;
            let worth_it = finished || best.is_some() || !another_will_come;
            if seq != last_seq && worth_it {
                last_seq = seq;
                best = Some(prepare(inner, raw, seq, g));
                continue; // a newer frame may have come meanwhile
            }
        }
        if finished {
            if best.is_some() {
                return best;
            }
            // The model was faster than the camera: wait here for the next frame.
            if done_at.get_or_insert_with(Instant::now).elapsed() > Duration::from_millis(500) {
                return None;
            }
        }
        thread::sleep(Duration::from_millis(1));
    }
}

fn run_session(inner: &Arc<Inner>, keep: &mut Option<VirtualCam>) -> Result<()> {
    let cfg = inner.cfg.locked().clone();
    let on_demand = cfg.standby_enabled();
    let rot = normalize_rotation(cfg.rotation as i64)?;
    let grabber = FrameGrabber::start(cfg.camera, cfg.width, cfg.height, cfg.fps, rot)?;
    let (raw_w, raw_h) = grabber.size(); // the full camera frame, 90/270 already swapped
    let crop_px = crop_pixels(cfg.crop, raw_w, raw_h, 16);
    // only this part of the frame is used from here on
    let (width, height) = match crop_px {
        Some((x0, y0, x1, y1)) => (x1 - x0, y1 - y0),
        None => (raw_w, raw_h),
    };
    let fps_note = if grabber.reported_fps() > 0.0 {
        format!(" (reports {:.0} fps)", grabber.reported_fps())
    } else {
        String::new()
    };
    vlog!("[vcam] Capturing {}x{} from camera {}{}", raw_w, raw_h, cfg.camera, fps_note);

    let mut engine = make_engine(&cfg.engine_params(), width, height)?;

    // Output canvas: independent of the camera size. The FULL camera frame would fit
    // inside it (never clipped); a crop keeps the size it has in that full frame, so
    // cropping only drops pixels and never enlarges the rest. Zoom scales from there.
    // The rest of the canvas is filled with the background.
    // On demand, the size is fixed up front (the virtual camera is already open).
    let demand_size = if on_demand { Some(cfg.on_demand_size()) } else { None };
    let out_set = demand_size.is_some()
        || (cfg.out_width.filter(|v| *v > 0).is_some() && cfg.out_height.filter(|v| *v > 0).is_some());
    let out_w = demand_size.map(|s| s.0).unwrap_or_else(|| cfg.out_width.map(|v| v as usize).filter(|v| *v > 0).unwrap_or(width));
    let out_h = demand_size.map(|s| s.1).unwrap_or_else(|| cfg.out_height.map(|v| v as usize).filter(|v| *v > 0).unwrap_or(height));
    if (out_w, out_h) != (width, height) {
        vlog!("[vcam] Scaling output to {}x{}", out_w, out_h);
    }
    // With no output size given, the output IS the crop's size: fit the crop to it.
    let scale_ref = if out_set { (raw_w, raw_h) } else { (width, height) };
    let (compositor, warning) = build_compositor(&cfg, (width, height), scale_ref, (out_w, out_h));
    inner.bg_dirty.store(false, Ordering::SeqCst);
    let mut pending_compositor = Some(compositor);

    // Reuse the virtual camera standby kept open, when it has the right size.
    let reused = match keep.take() {
        Some(c) if c.size() == (out_w, out_h) && cfg.vcam != VcamMode::Disabled => Some(c),
        _ => None,
    };
    let cam = match cfg.vcam {
        _ if reused.is_some() => reused,
        VcamMode::Disabled => None,
        VcamMode::Required => Some(VirtualCam::open(out_w, out_h, cfg.fps as f64)?),
        VcamMode::Optional => match VirtualCam::open(out_w, out_h, cfg.fps as f64) {
            Ok(c) => Some(c),
            Err(exc) => {
                vlog!("[vcam] WARNING: could not start a virtual camera: {}", exc);
                vlog!("[vcam] Install OBS Studio (provides 'OBS Virtual Camera') and retry.");
                vlog!("[vcam] Continuing in preview-only mode.");
                None
            }
        },
    };
    let device = cam.as_ref().map(|c| c.device().to_string());
    if let Some(d) = device.as_ref() {
        vlog!("[vcam] Virtual camera live -> '{}' (select it in your video app)", d);
    }

    // Compositing + cam.send run on a worker thread, overlapping the next frame's
    // inference (identical output, higher fps).
    let shared = Arc::new(OutputShared::default());
    *inner.output.locked() = Some(shared.clone());
    let mut pipeline = OutputPipeline::new(cam, shared)?;

    {
        let mut st = inner.status.locked();
        st.raw_size = Some((raw_w, raw_h));
        st.cap_size = Some((width, height));
        st.out_size = Some((out_w, out_h));
        st.provider = engine.provider_label();
        st.device_note = engine.note();
        st.bg_warning = warning;
        st.device = device;
        st.fps = 0.0;
        st.running = true;
        st.error = None;
        st.state = RunState::Running;
    }

    let mut frames: u64 = 0;
    let t0 = Instant::now();
    let mut last_seq: u64 = 0;
    let mut ones: Vec<f32> = Vec::new();
    let mut last_watched = Instant::now();
    let mut last_fps_log = Instant::now();
    let reader = grabber.reader();
    let geom = FrameGeom { crop_px, width, height, scale_ref, out_w, out_h };
    let cam_fps = if grabber.reported_fps() > 0.0 { grabber.reported_fps().clamp(5.0, 120.0) } else { 30.0 };
    let frame_interval = Duration::from_secs_f64(1.0 / cam_fps);
    // Measured as it runs (exponential averages), to time the helper thread.
    let mut infer_time = Duration::from_millis(30);
    let mut prep_time = Duration::from_millis(5);
    // The next frame, prepared while the model worked on the current one.
    let mut ahead: Option<Prepared> = None;
    let result = (|| -> Result<()> {
        while !inner.stop.load(Ordering::SeqCst) && !inner.restart.load(Ordering::SeqCst) {
            if let Some(e) = pipeline.error() {
                bail!("{}", e);
            }
            if on_demand {
                if pipeline.shared.consumers.load(Ordering::Relaxed) > 0 || inner.preview.load(Ordering::SeqCst) {
                    last_watched = Instant::now();
                } else if last_watched.elapsed() >= IDLE_STOP {
                    vlog!("[vcam] No app is using the virtual camera -> standby");
                    break;
                }
            }
            let cur = match ahead.take() {
                Some(p) => p,
                None => {
                    let (seq, frame) = reader.read();
                    match frame {
                        Some(raw) if seq != last_seq => prepare(inner, raw, seq, &geom),
                        _ => {
                            if !reader.running() {
                                bail!("camera stopped delivering frames");
                            }
                            thread::sleep(Duration::from_millis(2)); // no new frame yet
                            continue;
                        }
                    }
                }
            };
            last_seq = cur.seq;
            prep_time = (prep_time * 3 + cur.cost) / 4;

            if inner.bg_dirty.swap(false, Ordering::SeqCst) {
                let cfg_now = inner.cfg.locked().clone();
                let (c, warning) = build_compositor(&cfg_now, (width, height), scale_ref, (out_w, out_h));
                pending_compositor = Some(c);
                inner.status.locked().bg_warning = warning;
            }

            // The model works on `cur` here while a helper thread prepares the next
            // camera frame (crop, mirror, colour, resize), so the GPU never waits for
            // that CPU work. Same frames, same order, same output.
            let started = Instant::now();
            let done = AtomicBool::new(false);
            let busy_until = started + infer_time;
            let cur_seq = cur.seq;
            let (outcome, next) = thread::scope(|scope| {
                let helper = scope.spawn(|| {
                    prepare_next(inner, &reader, cur_seq, &geom, &done, busy_until, frame_interval, prep_time)
                });
                let outcome = {
                    let _finished = SetOnDrop(&done);
                    (|| -> Result<()> {
                        let Prepared { frame, dsr, multi, bg_off, zoom, threshold, .. } = cur;
                        engine.set_downsample(dsr); // RVM quality dial (live)
                        let (alpha, fg) = if bg_off {
                            // Virtual background OFF: no matting at all - the raw frame goes
                            // to the compositor with a fully opaque matte, so it shows
                            // exactly as captured (black everywhere else).
                            if ones.len() != frame.w * frame.h {
                                ones = vec![1.0f32; frame.w * frame.h];
                            }
                            (ones.clone(), None)
                        } else {
                            engine.process(&frame)?
                        };
                        // RVM's foreground goes on top; the camera frame itself is kept for
                        // the blur mode's background (moved, not copied).
                        let (source, blur_source) = match fg {
                            Some(fg) => (fg, Some(frame)),
                            None => (frame, None),
                        };
                        pipeline.submit(Job {
                            compositor: pending_compositor.take(),
                            source,
                            blur_source,
                            alpha,
                            zoom,
                            threshold,
                            single: !multi && !bg_off,
                        })
                    })()
                };
                (outcome, helper.join().ok().flatten())
            });
            infer_time = (infer_time * 3 + started.elapsed()) / 4;
            ahead = next;
            outcome?;
            frames += 1;
            if frames % 15 == 0 {
                let fps = frames as f64 / t0.elapsed().as_secs_f64().max(1e-6);
                inner.status.locked().fps = fps as f32;
                // once a minute is enough for the log (it used to be every 8 s)
                if last_fps_log.elapsed() >= Duration::from_secs(60) {
                    last_fps_log = Instant::now();
                    vlog!("[vcam] ~{:.1} fps", fps);
                }
            }
        }
        Ok(())
    })();

    grabber.stop();
    // Drain + join the output thread. On demand, keep the virtual camera open for the
    // next standby; otherwise dropping it closes it.
    let cam_back = pipeline.close();
    if on_demand {
        *keep = cam_back;
    }
    drop(engine);
    {
        let mut st = inner.status.locked();
        st.running = false;
        st.device = None;
    }
    *inner.raw.locked() = None;
    result.map_err(|e| anyhow!("{}", e))
}
