pub mod audio;
#[cfg(feature = "tauri-app")]
pub mod commands;
pub mod ffi;
pub mod ml;
pub mod sinks;
pub mod storage;
pub mod tracker;
pub mod types;

#[cfg(feature = "tauri-app")]
use std::sync::Arc;
#[cfg(feature = "tauri-app")]
use std::thread;
#[cfg(feature = "tauri-app")]
use std::time::Duration;

#[cfg(feature = "tauri-app")]
use tauri::{Emitter, Manager};

#[cfg(feature = "tauri-app")]
use crate::audio::pipeline::VoiceLockRuntime;

#[cfg(feature = "tauri-app")]
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            let data_dir = app
                .path()
                .app_data_dir()
                .unwrap_or_else(|_| std::env::temp_dir().join("hearus"))
                .join("voicebook");
            let res_dir = app.path().resource_dir().ok();
            let runtime = VoiceLockRuntime::start(&data_dir, res_dir.as_deref());
            let shared_arc = Arc::clone(&runtime.shared);
            app.manage(runtime);

            let handle = app.handle().clone();
            thread::spawn(move || loop {
                let enrolling = shared_arc
                    .lock()
                    .map(|guard| {
                        let _ = handle.emit("voicelock://status", guard.status.clone());
                        guard.status.enrollment.active
                    })
                    .unwrap_or(false);
                thread::sleep(Duration::from_millis(if enrolling { 75 } else { 180 }));
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_status,
            commands::set_listening,
            commands::toggle_voice,
            commands::select_all_voices,
            commands::clear_guests,
            commands::update_settings,
            commands::list_voices,
            commands::start_enrollment,
            commands::cancel_enrollment,
            commands::finish_enrollment,
            commands::save_guest_as_voice,
            commands::rename_voice,
            commands::set_self_voice,
            commands::delete_voice,
            commands::play_voice_preview,
        ])
        .run(tauri::generate_context!())
        .expect("error while running HearUs Tauri application");
}
