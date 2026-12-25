pub mod audio;
pub mod commands;
pub mod ml;
pub mod sinks;
pub mod storage;
pub mod tracker;
pub mod types;

use std::sync::Arc;
use std::thread;
use std::time::Duration;

use tauri::{Emitter, Manager};

use crate::audio::pipeline::VoiceLockRuntime;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            let data_dir = app
                .path()
                .app_data_dir()
                .unwrap_or_else(|_| std::env::temp_dir().join("voicelock"))
                .join("voicebook");
            let res_dir = app.path().resource_dir().ok();
            let runtime = VoiceLockRuntime::start(&data_dir, res_dir.as_deref());
            let proc_arc = Arc::clone(&runtime.processor);
            app.manage(runtime);

            let handle = app.handle().clone();
            thread::spawn(move || loop {
                thread::sleep(Duration::from_millis(100));
                if let Ok(guard) = proc_arc.lock() {
                    let status = guard.snapshot_status();
                    let _ = handle.emit("voicelock://status", status);
                }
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
        .expect("error while running VoiceLock Tauri application");
}
