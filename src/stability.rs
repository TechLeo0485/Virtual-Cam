//! Keeping the control panel up: panic logging, one copy at a time, automatic restart
//! after a crash, and a clean exit.
//!
//! What the crash reports from 0.9.0/0.9.1 showed (Windows Application log):
//!   * `vcam.exe` exception 0xc0000409 / 7 = Rust "thread caused non-unwinding panic.
//!     aborting." — a panic inside a Windows callback (the tray icon's window
//!     procedure) or inside a destructor during unwinding. The windowed build has no
//!     console, so the panic message was lost. [`install_panic_hook`] now logs it.
//!   * `nvoglv64.dll` 0xc0000409 — the NVIDIA OpenGL driver aborting the process after
//!     a GPU reset ("Display driver nvlddmkm stopped responding", event 4101) or a
//!     sleep/wake. The window now draws with Direct3D 12 (see `ui::app::run`).

use crate::util::{app_data_dir, panic_text};
use crate::vlog;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Must match `AppGuid` in installer/vcam.iss (only for uniqueness of the names).
const MUTEX_NAME: &str = "Local\\vcam-control-panel-8E5F3C1A";
const SHOW_EVENT_NAME: &str = "Local\\vcam-show-window-8E5F3C1A";

static PREVIOUS_RUN_CRASHED: AtomicBool = AtomicBool::new(false);

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
mod ffi {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateMutexW(attrs: *const c_void, initial_owner: i32, name: *const u16) -> isize;
        pub fn CreateEventW(attrs: *const c_void, manual_reset: i32, initial_state: i32, name: *const u16) -> isize;
        pub fn OpenEventW(access: u32, inherit: i32, name: *const u16) -> isize;
        pub fn SetEvent(event: isize) -> i32;
        pub fn CloseHandle(handle: isize) -> i32;
        pub fn WaitForSingleObject(handle: isize, millis: u32) -> u32;
        pub fn GetCurrentProcess() -> isize;
        pub fn TerminateProcess(process: isize, code: u32) -> i32;
        pub fn RegisterApplicationRestart(command_line: *const u16, flags: u32) -> i32;
    }
    #[link(name = "user32")]
    extern "system" {
        pub fn AllowSetForegroundWindow(process_id: u32) -> i32;
    }
    pub const WAIT_OBJECT_0: u32 = 0;
    pub const WAIT_ABANDONED: u32 = 0x80;
    pub const INFINITE: u32 = 0xFFFF_FFFF;
    pub const EVENT_MODIFY_STATE: u32 = 0x0002;
    pub const ASFW_ANY: u32 = 0xFFFF_FFFF;
    pub const RESTART_NO_PATCH: u32 = 4;
    pub const RESTART_NO_REBOOT: u32 = 8;
}

/// Log every panic (thread, place, message) to vcam.log. Without this, a panic in the
/// windowed build leaves no trace. Panics that are caught (the worker restarts its
/// session) are logged too.
pub fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("unnamed").to_string();
        let place = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "unknown place".to_string());
        let msg = panic_text(info.payload());
        crate::logging::write_line_nonblocking(&format!("[vcam] PANIC in thread '{}' at {}: {}", name, place, msg));
        let trace = std::backtrace::Backtrace::force_capture().to_string();
        // Release builds ship without debug symbols: keep only the frames that resolved.
        let short: Vec<&str> =
            trace.lines().filter(|l| !l.trim().is_empty() && !l.contains("<unknown>")).take(40).collect();
        if !short.is_empty() {
            crate::logging::write_line_nonblocking(&format!("[vcam] backtrace:\n{}", short.join("\n")));
        }
    }));
}

fn marker_path() -> PathBuf {
    app_data_dir().join("running.marker")
}

/// Note that the control panel is running. If the marker of an earlier run is still
/// there, that run did not exit cleanly (crash, killed, power loss): remembered for
/// [`previous_run_crashed`].
pub fn mark_running() {
    let path = marker_path();
    if path.exists() {
        PREVIOUS_RUN_CRASHED.store(true, Ordering::Relaxed);
        let when = std::fs::read_to_string(&path).unwrap_or_default();
        vlog!("[vcam] The previous run did not exit cleanly (started {}). See the lines above.", when.trim());
    }
    let _ = std::fs::create_dir_all(app_data_dir());
    let _ = std::fs::write(&path, crate::logging::timestamp());
}

/// The control panel is exiting normally.
pub fn mark_clean_exit() {
    let _ = std::fs::remove_file(marker_path());
}

/// True when the last run ended unexpectedly, or this run was started by the restart
/// after a crash (`--restarted`).
pub fn previous_run_crashed() -> bool {
    PREVIOUS_RUN_CRASHED.load(Ordering::Relaxed)
}

pub fn set_previous_run_crashed() {
    PREVIOUS_RUN_CRASHED.store(true, Ordering::Relaxed);
}

/// Become the only running control panel. Waits up to `wait` for another copy to exit
/// (used after an automatic restart, while the crashed copy is still closing).
/// Returns false when another copy keeps running.
#[cfg(windows)]
pub fn acquire_single_instance(wait: Duration) -> bool {
    let name = wide(MUTEX_NAME);
    unsafe {
        let handle = ffi::CreateMutexW(std::ptr::null(), 0, name.as_ptr());
        if handle == 0 {
            return true; // cannot tell: don't block the app
        }
        let millis = wait.as_millis().min(u32::MAX as u128 - 1) as u32;
        let r = ffi::WaitForSingleObject(handle, millis);
        // The handle stays open (and the mutex owned) for the life of the process.
        r == ffi::WAIT_OBJECT_0 || r == ffi::WAIT_ABANDONED
    }
}

#[cfg(not(windows))]
pub fn acquire_single_instance(_wait: Duration) -> bool {
    true
}

/// Ask the running copy to show its window (it may be hidden in the tray).
#[cfg(windows)]
pub fn signal_show_existing() -> bool {
    let name = wide(SHOW_EVENT_NAME);
    unsafe {
        let ev = ffi::OpenEventW(ffi::EVENT_MODIFY_STATE, 0, name.as_ptr());
        if ev == 0 {
            return false;
        }
        // Let the other copy bring its window to the front.
        ffi::AllowSetForegroundWindow(ffi::ASFW_ANY);
        let ok = ffi::SetEvent(ev) != 0;
        ffi::CloseHandle(ev);
        ok
    }
}

#[cfg(not(windows))]
pub fn signal_show_existing() -> bool {
    false
}

/// Run `on_show` (on a background thread) each time another copy is started.
#[cfg(windows)]
pub fn listen_for_show(on_show: impl Fn() + Send + 'static) {
    let name = wide(SHOW_EVENT_NAME);
    let ev = unsafe { ffi::CreateEventW(std::ptr::null(), 0, 0, name.as_ptr()) };
    if ev == 0 {
        return;
    }
    let _ = std::thread::Builder::new().name("vcam-show-listener".into()).spawn(move || loop {
        let r = unsafe { ffi::WaitForSingleObject(ev, ffi::INFINITE) };
        if r != ffi::WAIT_OBJECT_0 {
            break;
        }
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(&on_show)).is_err() {
            vlog!("[vcam] could not show the window");
        }
    });
}

#[cfg(not(windows))]
pub fn listen_for_show(_on_show: impl Fn() + Send + 'static) {}

/// Ask Windows to start vcam again (in the tray) if it crashes or hangs after running
/// for at least a minute. Not after a reboot or an update (the startup entry and the
/// installer start it then).
#[cfg(windows)]
pub fn register_restart() {
    let cmd = wide("--tray --restarted");
    let hr = unsafe { ffi::RegisterApplicationRestart(cmd.as_ptr(), ffi::RESTART_NO_PATCH | ffi::RESTART_NO_REBOOT) };
    if hr != 0 {
        vlog!("[vcam] could not register for restart after a crash (0x{:08X})", hr as u32);
    }
}

#[cfg(not(windows))]
pub fn register_restart() {}

#[cfg(windows)]
mod session {
    //! A hidden top-level window that only listens for Windows logging off or shutting
    //! down (WM_QUERYENDSESSION / WM_ENDSESSION are sent to top-level windows only), so
    //! that being closed by a shutdown is not reported as a crash next time.
    use std::ffi::c_void;

    type WndProc = unsafe extern "system" fn(isize, u32, usize, isize) -> isize;

    #[repr(C)]
    struct WndClassW {
        style: u32,
        wnd_proc: Option<WndProc>,
        cls_extra: i32,
        wnd_extra: i32,
        instance: isize,
        icon: isize,
        cursor: isize,
        background: isize,
        menu_name: *const u16,
        class_name: *const u16,
    }

    #[repr(C)]
    struct Msg {
        hwnd: isize,
        message: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        pt: [i32; 2],
        _spare: [u32; 4],
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassW(class: *const WndClassW) -> u16;
        fn CreateWindowExW(
            ex_style: u32,
            class_name: *const u16,
            window_name: *const u16,
            style: u32,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            parent: isize,
            menu: isize,
            instance: isize,
            param: *const c_void,
        ) -> isize;
        fn DefWindowProcW(hwnd: isize, msg: u32, wparam: usize, lparam: isize) -> isize;
        fn GetMessageW(msg: *mut Msg, hwnd: isize, min: u32, max: u32) -> i32;
        fn TranslateMessage(msg: *const Msg) -> i32;
        fn DispatchMessageW(msg: *const Msg) -> isize;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> isize;
    }

    const WM_QUERYENDSESSION: u32 = 0x0011;
    const WM_ENDSESSION: u32 = 0x0016;
    const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;

    unsafe extern "system" fn wnd_proc(hwnd: isize, msg: u32, wparam: usize, lparam: isize) -> isize {
        match msg {
            WM_QUERYENDSESSION => 1, // fine to end the session
            WM_ENDSESSION => {
                if wparam != 0 {
                    // No logging or anything that could panic here: a callback.
                    super::mark_clean_exit();
                }
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn listen() {
        let _ = std::thread::Builder::new().name("vcam-session".into()).spawn(|| unsafe {
            let class = super::wide("vcam-session-watch");
            let instance = GetModuleHandleW(std::ptr::null());
            let wc = WndClassW {
                style: 0,
                wnd_proc: Some(wnd_proc),
                cls_extra: 0,
                wnd_extra: 0,
                instance,
                icon: 0,
                cursor: 0,
                background: 0,
                menu_name: std::ptr::null(),
                class_name: class.as_ptr(),
            };
            if RegisterClassW(&wc) == 0 {
                return;
            }
            let hwnd = CreateWindowExW(
                WS_EX_TOOLWINDOW,
                class.as_ptr(),
                class.as_ptr(),
                0, // never shown
                0,
                0,
                0,
                0,
                0,
                0,
                instance,
                std::ptr::null(),
            );
            if hwnd == 0 {
                return;
            }
            let mut msg: Msg = std::mem::zeroed();
            while GetMessageW(&mut msg, 0, 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        });
    }
}

/// Don't report the next start as "after a crash" when Windows logs off or shuts down
/// while vcam runs.
pub fn watch_session_end() {
    #[cfg(windows)]
    session::listen();
}

/// Start a new copy of this program (`--tray --restarted`), e.g. after the window
/// failed. The new copy waits until this one has exited.
pub fn relaunch_self() -> bool {
    let Ok(exe) = std::env::current_exe() else {
        return false;
    };
    match std::process::Command::new(exe).args(["--tray", "--restarted"]).spawn() {
        Ok(_) => true,
        Err(e) => {
            vlog!("[vcam] could not restart vcam: {}", e);
            false
        }
    }
}

/// End the process now, without unloading DLLs (ONNX Runtime, CUDA, the GPU drivers)
/// or running destructors: their shutdown code can itself crash, and by the time this
/// is called the camera and the virtual camera have been closed and the settings saved.
pub fn exit_now(code: i32) -> ! {
    #[cfg(windows)]
    unsafe {
        ffi::TerminateProcess(ffi::GetCurrentProcess(), code as u32);
    }
    std::process::exit(code)
}

/// How long the process has been running (for the restart-loop guard).
pub fn uptime() -> Duration {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed()
}
