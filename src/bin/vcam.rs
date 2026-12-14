//! vcam.exe — the control panel.
//!
//! Run it, then in Google Meet: Settings -> Video -> Camera -> "OBS Virtual Camera".
//! `vcam.exe --selftest` exercises the bundle (ONNX Runtime + RVM model) without a
//! camera or window and writes the result to `vcam_selftest.txt`.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use vcam::engine::rvm::RvmEngine;
use vcam::engine::{Device, Engine, EngineParams};
use vcam::imgproc::Bgr;
use vcam::models::DEFAULT_MODEL;

/// Exercise the bundle without a camera/GUI, writing the result to vcam_selftest.txt
/// (handy because the windowed build has no console).
fn selftest() -> i32 {
    let mut lines: Vec<String> = Vec::new();
    let mut ok = true;
    let params = EngineParams {
        model: Some(DEFAULT_MODEL.to_string()),
        downsample: None,
        threads: None,
        device: Device::Auto,
    };
    let result = (|| -> anyhow::Result<String> {
        let mut eng = RvmEngine::new(640, 480, &params, DEFAULT_MODEL)?;
        // pseudo-random frame (xorshift), no extra dependency needed
        let mut frame = Bgr::new(640, 480);
        let mut s: u32 = 0x1234_5678;
        for v in frame.data.iter_mut() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *v = (s >> 24) as u8;
        }
        let (alpha, fg) = eng.process(&frame)?;
        let fg_len = fg.map(|f| f.data.len()).unwrap_or(0);
        Ok(format!(
            "RVM OK: alpha[{}] fg[{}] dsr={} provider={} note={:?}",
            alpha.len(),
            fg_len,
            eng.dsr,
            eng.provider.name(),
            eng.note
        ))
    })();
    match result {
        Ok(line) => lines.push(line),
        Err(exc) => {
            ok = false;
            lines.push(format!("RVM FAIL: {}", exc));
        }
    }
    lines.push(format!("virtualcam_installed={}", vcam::virtualcam::virtualcam_installed()));
    let report = format!("{}\n{}", if ok { "PASS" } else { "FAIL" }, lines.join("\n"));
    let _ = std::fs::write("vcam_selftest.txt", &report);
    println!("{}", report);
    if ok {
        0
    } else {
        1
    }
}

fn main() {
    use std::time::Duration;
    use vcam::stability;

    stability::uptime(); // start the clock
    vcam::util::init_thread_pool();
    // The windowed build has no console: keep every [vcam] message in the log file,
    // panics included.
    vcam::logging::init_file_log();
    stability::install_panic_hook();
    if std::env::args().any(|a| a == "--selftest") {
        std::process::exit(selftest());
    }
    // `--tray`: start hidden in the system tray (e.g. from a Windows startup shortcut).
    let start_hidden = std::env::args().any(|a| a == "--tray");
    // `--restarted`: started again after a crash (by Windows or by the copy that failed).
    let restarted = std::env::args().any(|a| a == "--restarted");

    // One control panel at a time: two would fight over the webcam and the virtual
    // camera. Starting vcam again brings the running copy's window up instead.
    // After a crash, wait for the failed copy to finish exiting.
    let wait = if restarted { Duration::from_secs(20) } else { Duration::ZERO };
    if !stability::acquire_single_instance(wait) {
        if !start_hidden {
            stability::signal_show_existing();
        }
        return;
    }
    vcam::vlog!(
        "[vcam] vcam {} starting{}{}",
        vcam::update::VERSION,
        if start_hidden { " in the tray" } else { "" },
        if restarted { " (restarted after a problem)" } else { "" }
    );
    stability::mark_running();
    stability::watch_session_end();
    if restarted {
        stability::set_previous_run_crashed();
    }
    stability::register_restart();
    // Keep matting at full speed when the window is minimized or covered.
    vcam::power::disable_power_throttling();

    let result = std::panic::catch_unwind(|| vcam::ui::app::run(start_hidden));
    match result {
        Ok(Ok(())) => {
            vcam::vlog!("[vcam] vcam closed");
            stability::mark_clean_exit();
            stability::exit_now(0);
        }
        Ok(Err(e)) => {
            vcam::vlog!("[vcam] UI error: {}", e);
            stability::mark_clean_exit();
            rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Error)
                .set_title("vcam")
                .set_description(format!("vcam could not start its window:\n\n{}", e))
                .show();
            stability::exit_now(1);
        }
        Err(_) => {
            // The window failed (the panic is in the log). Start a fresh copy in the tray
            // so the virtual camera keeps working, unless this copy failed right away
            // (that would only loop).
            vcam::vlog!("[vcam] The window stopped after an internal error");
            if stability::uptime() >= Duration::from_secs(60) && stability::relaunch_self() {
                vcam::vlog!("[vcam] Restarting vcam in the tray");
            }
            stability::exit_now(2);
        }
    }
}
