//! Native C ABI bridge exposing `VoiceLockRuntime` directly to the native SwiftUI iOS app
//! with zero Tauri/WKWebView runtime overhead.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::PathBuf;
use std::ptr;
use std::sync::{OnceLock, mpsc};

use crate::audio::pipeline::{VoiceLockRuntime, WorkerCmd};
use crate::types::EngineSettings;

static RUNTIME: OnceLock<VoiceLockRuntime> = OnceLock::new();

fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(ptr) }.to_str().ok().map(|s| s.to_string())
}

fn to_c_string(s: String) -> *mut c_char {
    CString::new(s).map(CString::into_raw).unwrap_or(ptr::null_mut())
}

fn to_json_c_string<T: serde::Serialize>(val: &T) -> *mut c_char {
    serde_json::to_string(val)
        .map(to_c_string)
        .unwrap_or(ptr::null_mut())
}

fn runtime() -> Option<&'static VoiceLockRuntime> {
    RUNTIME.get()
}

/// Initialize the HearUs audio + CoreML ANE/ONNX runtime once.
#[no_mangle]
pub extern "C" fn hearus_init(
    data_dir: *const c_char,
    resource_dir: *const c_char,
) -> bool {
    let Some(data) = cstr_to_string(data_dir) else {
        return false;
    };
    let res = cstr_to_string(resource_dir).map(PathBuf::from);
    let voicebook_dir = PathBuf::from(data).join("voicebook");
    let _ = RUNTIME.get_or_init(|| VoiceLockRuntime::start(&voicebook_dir, res.as_deref()));
    true
}

/// Free any UTF-8 C string returned by a `hearus_*_json` function.
#[no_mangle]
pub extern "C" fn hearus_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

#[no_mangle]
pub extern "C" fn hearus_get_status_json() -> *mut c_char {
    let Some(rt) = runtime() else {
        return ptr::null_mut();
    };
    rt.shared
        .lock()
        .map(|s| to_json_c_string(&s.status))
        .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn hearus_list_voices_json() -> *mut c_char {
    let Some(rt) = runtime() else {
        return ptr::null_mut();
    };
    rt.shared
        .lock()
        .map(|s| to_json_c_string(&s.profiles))
        .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn hearus_set_listening(listening: bool) -> bool {
    let Some(rt) = runtime() else { return false };
    if rt.send_cmd(WorkerCmd::SetListening(listening)).is_err() {
        return false;
    }
    if let Ok(mut s) = rt.shared.lock() {
        s.status.listening = listening;
    }
    true
}

#[no_mangle]
pub extern "C" fn hearus_toggle_voice(id: *const c_char) -> bool {
    let (Some(rt), Some(id)) = (runtime(), cstr_to_string(id)) else {
        return false;
    };
    if rt.send_cmd(WorkerCmd::ToggleVoice(id.clone())).is_err() {
        return false;
    }
    if let Ok(mut s) = rt.shared.lock() {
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
    }
    true
}

#[no_mangle]
pub extern "C" fn hearus_select_all_voices() -> bool {
    let Some(rt) = runtime() else { return false };
    if rt.send_cmd(WorkerCmd::SelectAll).is_err() {
        return false;
    }
    if let Ok(mut s) = rt.shared.lock() {
        s.status.selected_ids.clear();
        s.status.all_voices_mode = true;
        for v in &mut s.status.room_voices {
            v.selected = false;
        }
    }
    true
}

#[no_mangle]
pub extern "C" fn hearus_clear_guests() -> bool {
    let Some(rt) = runtime() else { return false };
    if rt.send_cmd(WorkerCmd::ClearGuests).is_err() {
        return false;
    }
    if let Ok(mut s) = rt.shared.lock() {
        s.status.room_voices.retain(|v| !v.is_guest);
    }
    true
}

#[no_mangle]
pub extern "C" fn hearus_update_settings_json(settings_json: *const c_char) -> bool {
    let (Some(rt), Some(raw)) = (runtime(), cstr_to_string(settings_json)) else {
        return false;
    };
    let Ok(settings) = serde_json::from_str::<EngineSettings>(&raw) else {
        return false;
    };
    if rt.send_cmd(WorkerCmd::UpdateSettings(settings.clone())).is_err() {
        return false;
    }
    if let Ok(mut s) = rt.shared.lock() {
        s.status.settings = settings;
    }
    true
}

#[no_mangle]
pub extern "C" fn hearus_start_enrollment(target_profile_id: *const c_char) -> bool {
    let Some(rt) = runtime() else { return false };
    let target = cstr_to_string(target_profile_id).filter(|s| !s.is_empty());
    if rt.send_cmd(WorkerCmd::StartEnrollment(target.clone())).is_err() {
        return false;
    }
    if let Ok(mut s) = rt.shared.lock() {
        s.status.enrollment.active = true;
        s.status.enrollment.target_profile_id = target;
        s.status.enrollment.speech_sec = 0.0;
    }
    true
}

#[no_mangle]
pub extern "C" fn hearus_cancel_enrollment() -> bool {
    let Some(rt) = runtime() else { return false };
    if rt.send_cmd(WorkerCmd::CancelEnrollment).is_err() {
        return false;
    }
    if let Ok(mut s) = rt.shared.lock() {
        s.status.enrollment.active = false;
    }
    true
}

#[no_mangle]
pub extern "C" fn hearus_finish_enrollment_json(
    name: *const c_char,
    is_self: bool,
    append: bool,
) -> *mut c_char {
    let (Some(rt), Some(name)) = (runtime(), cstr_to_string(name)) else {
        return ptr::null_mut();
    };
    let (tx, rx) = mpsc::channel();
    if rt
        .send_cmd(WorkerCmd::FinishEnrollment {
            name,
            is_self,
            append,
            reply: tx,
        })
        .is_err()
    {
        return ptr::null_mut();
    }
    match rx.recv().ok().and_then(Result::ok) {
        Some(profile) => to_json_c_string(&profile),
        None => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn hearus_save_guest_json(
    guest_id: *const c_char,
    name: *const c_char,
    is_self: bool,
) -> *mut c_char {
    let (Some(rt), Some(guest_id), Some(name)) =
        (runtime(), cstr_to_string(guest_id), cstr_to_string(name))
    else {
        return ptr::null_mut();
    };
    let (tx, rx) = mpsc::channel();
    if rt
        .send_cmd(WorkerCmd::SaveGuest {
            guest_id,
            name,
            is_self,
            reply: tx,
        })
        .is_err()
    {
        return ptr::null_mut();
    }
    match rx.recv().ok().and_then(Result::ok) {
        Some(profile) => to_json_c_string(&profile),
        None => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn hearus_rename_voice_json(
    id: *const c_char,
    name: *const c_char,
) -> *mut c_char {
    let (Some(rt), Some(id), Some(name)) = (runtime(), cstr_to_string(id), cstr_to_string(name))
    else {
        return ptr::null_mut();
    };
    let (tx, rx) = mpsc::channel();
    if rt.send_cmd(WorkerCmd::RenameVoice { id, name, reply: tx }).is_err() {
        return ptr::null_mut();
    }
    match rx.recv().ok().and_then(Result::ok) {
        Some(profile) => to_json_c_string(&profile),
        None => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn hearus_set_self_voice_json(
    id: *const c_char,
    is_self: bool,
) -> *mut c_char {
    let (Some(rt), Some(id)) = (runtime(), cstr_to_string(id)) else {
        return ptr::null_mut();
    };
    let (tx, rx) = mpsc::channel();
    if rt
        .send_cmd(WorkerCmd::SetSelfVoice {
            id,
            is_self,
            reply: tx,
        })
        .is_err()
    {
        return ptr::null_mut();
    }
    match rx.recv().ok().and_then(Result::ok) {
        Some(profile) => to_json_c_string(&profile),
        None => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn hearus_delete_voice(id: *const c_char) -> bool {
    let (Some(rt), Some(id)) = (runtime(), cstr_to_string(id)) else {
        return false;
    };
    let (tx, rx) = mpsc::channel();
    if rt.send_cmd(WorkerCmd::DeleteVoice { id, reply: tx }).is_err() {
        return false;
    }
    rx.recv().ok().and_then(Result::ok).is_some()
}

#[no_mangle]
pub extern "C" fn hearus_play_voice_preview(id: *const c_char) -> bool {
    let (Some(rt), Some(id)) = (runtime(), cstr_to_string(id)) else {
        return false;
    };
    rt.send_cmd(WorkerCmd::PlayPreview(id)).is_ok()
}
