use tauri::State;

use crate::audio::pipeline::VoiceLockRuntime;
use crate::types::{EngineSettings, EngineStatus, VoiceProfile};

#[tauri::command]
pub fn get_status(runtime: State<'_, VoiceLockRuntime>) -> Result<EngineStatus, String> {
    runtime
        .processor
        .lock()
        .map(|p| p.snapshot_status())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn set_listening(runtime: State<'_, VoiceLockRuntime>, listening: bool) -> Result<EngineStatus, String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.listening = listening;
    Ok(p.snapshot_status())
}

#[tauri::command]
pub fn toggle_voice(runtime: State<'_, VoiceLockRuntime>, id: String) -> Result<EngineStatus, String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.tracker.toggle_selection(&id);
    Ok(p.snapshot_status())
}

#[tauri::command]
pub fn select_all_voices(runtime: State<'_, VoiceLockRuntime>) -> Result<EngineStatus, String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.tracker.select_all();
    Ok(p.snapshot_status())
}

#[tauri::command]
pub fn clear_guests(runtime: State<'_, VoiceLockRuntime>) -> Result<EngineStatus, String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.tracker.clear_guests();
    Ok(p.snapshot_status())
}

#[tauri::command]
pub fn update_settings(
    runtime: State<'_, VoiceLockRuntime>,
    settings: EngineSettings,
) -> Result<EngineStatus, String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    if p.settings.prefer_bluetooth_mic != settings.prefer_bluetooth_mic {
        crate::audio::io::configure_platform_audio_session(settings.prefer_bluetooth_mic);
    }
    p.settings = settings;
    Ok(p.snapshot_status())
}

#[tauri::command]
pub fn list_voices(runtime: State<'_, VoiceLockRuntime>) -> Result<Vec<VoiceProfile>, String> {
    runtime
        .processor
        .lock()
        .map(|p| p.voicebook.list_profiles())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn start_enrollment(
    runtime: State<'_, VoiceLockRuntime>,
    target_profile_id: Option<String>,
) -> Result<EngineStatus, String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.start_enrollment(target_profile_id);
    Ok(p.snapshot_status())
}

#[tauri::command]
pub fn cancel_enrollment(runtime: State<'_, VoiceLockRuntime>) -> Result<EngineStatus, String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.cancel_enrollment();
    Ok(p.snapshot_status())
}

#[tauri::command]
pub fn finish_enrollment(
    runtime: State<'_, VoiceLockRuntime>,
    name: String,
    is_self: bool,
    append: bool,
) -> Result<VoiceProfile, String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.finish_enrollment(name, is_self, append)
}

#[tauri::command]
pub fn save_guest_as_voice(
    runtime: State<'_, VoiceLockRuntime>,
    guest_id: String,
    name: String,
    is_self: bool,
) -> Result<VoiceProfile, String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.save_guest(&guest_id, name, is_self)
}

#[tauri::command]
pub fn rename_voice(
    runtime: State<'_, VoiceLockRuntime>,
    id: String,
    name: String,
) -> Result<VoiceProfile, String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.voicebook.rename_voice(&id, name).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn set_self_voice(
    runtime: State<'_, VoiceLockRuntime>,
    id: String,
    is_self: bool,
) -> Result<VoiceProfile, String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.voicebook.set_self_voice(&id, is_self).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn delete_voice(runtime: State<'_, VoiceLockRuntime>, id: String) -> Result<(), String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.voicebook.delete_voice(&id).map_err(|e| e.to_string())?;
    p.tracker.remove_familiar_id(&id);
    Ok(())
}

#[tauri::command]
pub fn play_voice_preview(runtime: State<'_, VoiceLockRuntime>, id: String) -> Result<(), String> {
    let mut p = runtime.processor.lock().map_err(|e| e.to_string())?;
    p.queue_preview(&id)
}
