use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, Stream, StreamConfig};
use ringbuf::traits::{Consumer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};

use crate::types::AudioRouteInfo;

const RB_CAPACITY: usize = 48_000 * 2; // 2 s @ 48 kHz

pub struct AudioIoHandle {
    pub in_cons: HeapCons<f32>,
    pub out_prod: HeapProd<f32>,
    pub sample_rate: u32,
    pub route: AudioRouteInfo,
    _in_stream: Stream,
    _out_stream: Stream,
}

#[cfg(target_os = "ios")]
extern "C" {
    fn voicelock_ios_configure_audio_session(prefer_bluetooth_mic: bool);
    fn voicelock_ios_get_route(
        in_buf: *mut std::ffi::c_char,
        in_len: usize,
        out_buf: *mut std::ffi::c_char,
        out_len: usize,
        headphones: *mut bool,
        bt_a2dp: *mut bool,
        sample_rate: *mut u32,
    );
}

/// Configure platform audio session (no-op on desktop; sets `.measurement` + A2DP on iOS).
pub fn configure_platform_audio_session(prefer_bluetooth_mic: bool) {
    #[cfg(target_os = "ios")]
    unsafe {
        voicelock_ios_configure_audio_session(prefer_bluetooth_mic);
    }
    #[cfg(not(target_os = "ios"))]
    let _ = prefer_bluetooth_mic;
}

/// Inspect active input/output hardware routes and detect headphones / Bluetooth A2DP.
pub fn detect_audio_route() -> AudioRouteInfo {
    #[cfg(target_os = "ios")]
    {
        let mut in_buf = [0_i8; 128];
        let mut out_buf = [0_i8; 128];
        let mut headphones = false;
        let mut bt_a2dp = false;
        let mut sample_rate = 48_000_u32;
        unsafe {
            voicelock_ios_get_route(
                in_buf.as_mut_ptr(),
                in_buf.len(),
                out_buf.as_mut_ptr(),
                out_buf.len(),
                &mut headphones,
                &mut bt_a2dp,
                &mut sample_rate,
            );
        }
        let cstr = |buf: &[i8]| -> String {
            unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        };
        return AudioRouteInfo {
            input_name: cstr(&in_buf),
            output_name: cstr(&out_buf),
            headphones_connected: headphones,
            bluetooth_a2dp: bt_a2dp,
            feedback_detected: false,
            sample_rate_hz: sample_rate,
        };
    }

    #[cfg(not(target_os = "ios"))]
    {
        let host = cpal::default_host();
        let in_name = host
            .default_input_device()
            .and_then(|d| d.description().ok().map(|desc| desc.name().to_string()))
            .unwrap_or_else(|| "Built-in Mic".to_string());
        let out_name = host
            .default_output_device()
            .and_then(|d| d.description().ok().map(|desc| desc.name().to_string()))
            .unwrap_or_else(|| "System Speaker".to_string());
        let sample_rate_hz = host
            .default_input_device()
            .and_then(|d| d.default_input_config().ok())
            .map(|c| c.sample_rate())
            .unwrap_or(48_000);

        let lower = out_name.to_lowercase();
        let bluetooth_a2dp = lower.contains("airpods")
            || lower.contains("bluetooth")
            || lower.contains("buds")
            || lower.contains("bose")
            || lower.contains("sony")
            || lower.contains("beats");
        let headphones_connected = bluetooth_a2dp
            || lower.contains("headphone")
            || lower.contains("earphone")
            || lower.contains("headset")
            || lower.contains("external")
            || lower.contains("usb");

        AudioRouteInfo {
            input_name: in_name,
            output_name: out_name,
            headphones_connected,
            bluetooth_a2dp,
            feedback_detected: false,
            sample_rate_hz,
        }
    }
}

/// Start lock-free `cpal` capture + playback streams backed by SPSC ring buffers.
/// Real-time audio callbacks perform zero heap allocations and acquire zero locks.
pub fn start_audio_io() -> Result<AudioIoHandle, String> {
    configure_platform_audio_session(false);
    let host = cpal::default_host();
    let in_dev = host.default_input_device().ok_or("No default audio input device")?;
    let out_dev = host.default_output_device().ok_or("No default audio output device")?;

    let in_cfg = in_dev.default_input_config().map_err(|e| e.to_string())?;
    let out_cfg = out_dev.default_output_config().map_err(|e| e.to_string())?;
    let sample_rate = in_cfg.sample_rate();
    let in_ch = in_cfg.channels() as usize;
    let out_ch = out_cfg.channels() as usize;

    let (mut in_prod, in_cons) = HeapRb::<f32>::new(RB_CAPACITY).split();
    let (out_prod, mut out_cons) = HeapRb::<f32>::new(RB_CAPACITY).split();

    let in_stream = build_input_stream(&in_dev, in_cfg.into(), in_ch, move |data| {
        for frame in data.chunks(in_ch.max(1)) {
            let mono = frame.iter().copied().sum::<f32>() / frame.len().max(1) as f32;
            let _ = in_prod.try_push(mono);
        }
    })?;

    let out_stream = build_output_stream(&out_dev, out_cfg.into(), out_ch, move |data| {
        for frame in data.chunks_mut(out_ch.max(1)) {
            let sample = out_cons.try_pop().unwrap_or(0.0);
            for slot in frame.iter_mut() {
                *slot = sample;
            }
        }
    })?;

    in_stream.play().map_err(|e| e.to_string())?;
    out_stream.play().map_err(|e| e.to_string())?;

    let mut route = detect_audio_route();
    route.sample_rate_hz = sample_rate;
    Ok(AudioIoHandle {
        in_cons,
        out_prod,
        sample_rate,
        route,
        _in_stream: in_stream,
        _out_stream: out_stream,
    })
}

fn build_input_stream<F>(
    dev: &Device,
    cfg: StreamConfig,
    _channels: usize,
    mut cb: F,
) -> Result<Stream, String>
where
    F: FnMut(&[f32]) + Send + 'static,
{
    dev.build_input_stream(
        cfg,
        move |data: &[f32], _| cb(data),
        |err| log::warn!("cpal input stream error: {err}"),
        None,
    )
    .map_err(|e| e.to_string())
}

fn build_output_stream<F>(
    dev: &Device,
    cfg: StreamConfig,
    _channels: usize,
    mut cb: F,
) -> Result<Stream, String>
where
    F: FnMut(&mut [f32]) + Send + 'static,
{
    dev.build_output_stream(
        cfg,
        move |data: &mut [f32], _| cb(data),
        |err| log::warn!("cpal output stream error: {err}"),
        None,
    )
    .map_err(|e| e.to_string())
}
