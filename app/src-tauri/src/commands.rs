use std::sync::mpsc;

use tauri::State;

use crate::audio::pipeline::{VoiceLockRuntime, WorkerCmd};
use crate::types::{EngineSettings, EngineStatus, VoiceProfile};

#[tauri::command]
pub fn get_status(runtime: State<'_, VoiceLockRuntime>) -> Result<EngineStatus, String> {
    runtime
        .shared
        .lock()
        .map(|s| s.status.clone())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn set_listening(
    runtime: State<'_, VoiceLockRuntime>,
    listening: bool,
) -> Result<EngineStatus, String> {
    runtime.send_cmd(WorkerCmd::SetListening(listening))?;
    let mut s = runtime.shared.lock().map_err(|e| e.to_string())?;
    s.status.listening = listening;
    Ok(s.status.clone())
}

#[tauri::command]
pub fn toggle_voice(
    runtime: State<'_, VoiceLockRuntime>,
    id: String,
) -> Result<EngineStatus, String> {
    runtime.send_cmd(WorkerCmd::ToggleVoice(id.clone()))?;
    let mut s = runtime.shared.lock().map_err(|e| e.to_string())?;
    if let Some(pos) = s.status.selected_ids.iter().position(|x| x == &id) {
        s.status.selected_ids.remove(pos);
    } else {
        s.status.selected_ids.push(id);
        s.status.selected_ids.sort();
    }
    s.status.all_voices_mode = s.status.selected_ids.is_empty();
    let sel = s.status.selected_ids.clone();
    for v in &mut s.status.room_voices {
        v.selected = sel.contains(&v.id);
    }
    Ok(s.status.clone())
}

#[tauri::command]
pub fn select_all_voices(runtime: State<'_, VoiceLockRuntime>) -> Result<EngineStatus, String> {
    runtime.send_cmd(WorkerCmd::SelectAll)?;
    let mut s = runtime.shared.lock().map_err(|e| e.to_string())?;
    s.status.selected_ids.clear();
    s.status.all_voices_mode = true;
    for v in &mut s.status.room_voices {
        v.selected = false;
    }
    Ok(s.status.clone())
}

#[tauri::command]
pub fn clear_guests(runtime: State<'_, VoiceLockRuntime>) -> Result<EngineStatus, String> {
    runtime.send_cmd(WorkerCmd::ClearGuests)?;
    let mut s = runtime.shared.lock().map_err(|e| e.to_string())?;
    s.status.room_voices.retain(|v| !v.is_guest);
    Ok(s.status.clone())
}

#[tauri::command]
pub fn update_settings(
    runtime: State<'_, VoiceLockRuntime>,
    settings: EngineSettings,
) -> Result<EngineStatus, String> {
    runtime.send_cmd(WorkerCmd::UpdateSettings(settings.clone()))?;
    let mut s = runtime.shared.lock().map_err(|e| e.to_string())?;
    s.status.settings = settings;
    Ok(s.status.clone())
}

#[tauri::command]
pub fn list_voices(runtime: State<'_, VoiceLockRuntime>) -> Result<Vec<VoiceProfile>, String> {
    runtime
        .shared
        .lock()
        .map(|s| s.profiles.clone())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn start_enrollment(
    runtime: State<'_, VoiceLockRuntime>,
    target_profile_id: Option<String>,
) -> Result<EngineStatus, String> {
    runtime.send_cmd(WorkerCmd::StartEnrollment(target_profile_id.clone()))?;
    let mut s = runtime.shared.lock().map_err(|e| e.to_string())?;
    s.status.enrollment.active = true;
    s.status.enrollment.target_profile_id = target_profile_id;
    s.status.enrollment.speech_sec = 0.0;
    Ok(s.status.clone())
}

#[tauri::command]
pub fn cancel_enrollment(runtime: State<'_, VoiceLockRuntime>) -> Result<EngineStatus, String> {
    runtime.send_cmd(WorkerCmd::CancelEnrollment)?;
    let mut s = runtime.shared.lock().map_err(|e| e.to_string())?;
    s.status.enrollment.active = false;
    Ok(s.status.clone())
}

#[tauri::command]
pub fn finish_enrollment(
    runtime: State<'_, VoiceLockRuntime>,
    name: String,
    is_self: bool,
    append: bool,
) -> Result<VoiceProfile, String> {
    let (tx, rx) = mpsc::channel();
    runtime.send_cmd(WorkerCmd::FinishEnrollment {
        name,
        is_self,
        append,
        reply: tx,
    })?;
    rx.recv().map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn save_guest_as_voice(
    runtime: State<'_, VoiceLockRuntime>,
    guest_id: String,
    name: String,
    is_self: bool,
) -> Result<VoiceProfile, String> {
    let (tx, rx) = mpsc::channel();
    runtime.send_cmd(WorkerCmd::SaveGuest {
        guest_id,
        name,
        is_self,
        reply: tx,
    })?;
    rx.recv().map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn rename_voice(
    runtime: State<'_, VoiceLockRuntime>,
    id: String,
    name: String,
) -> Result<VoiceProfile, String> {
    let (tx, rx) = mpsc::channel();
    runtime.send_cmd(WorkerCmd::RenameVoice {
        id,
        name,
        reply: tx,
    })?;
    rx.recv().map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn set_self_voice(
    runtime: State<'_, VoiceLockRuntime>,
    id: String,
    is_self: bool,
) -> Result<VoiceProfile, String> {
    let (tx, rx) = mpsc::channel();
    runtime.send_cmd(WorkerCmd::SetSelfVoice {
        id,
        is_self,
        reply: tx,
    })?;
    rx.recv().map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn delete_voice(runtime: State<'_, VoiceLockRuntime>, id: String) -> Result<(), String> {
    let (tx, rx) = mpsc::channel();
    runtime.send_cmd(WorkerCmd::DeleteVoice { id, reply: tx })?;
    rx.recv().map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn play_voice_preview(runtime: State<'_, VoiceLockRuntime>, id: String) -> Result<(), String> {
    runtime.send_cmd(WorkerCmd::PlayPreview(id))
}
