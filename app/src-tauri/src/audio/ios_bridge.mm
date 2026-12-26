#import <AVFoundation/AVFoundation.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr size_t kRingCapacity = 65536;   // ~4.1 s @ 16 kHz (power of 2)
constexpr size_t kRingMask = kRingCapacity - 1;
constexpr size_t kPrimeOutSamples = 6400; // >1 hop (5120): holds 1 full 320 ms jitter cushion!
constexpr size_t kLowOutWater = 4000;     // 250 ms: nudge playback slightly slower
constexpr size_t kHighOutWater = 11200;   // 700 ms: nudge playback slightly faster
constexpr size_t kMaxOutLatency = 20000;  // 1.25 s hard cap after extreme OS stalls
constexpr size_t kTrimOutTarget = 7200;   // 450 ms recovery target
constexpr float kIosMicPreGain = 3.5f;    // clean preamp for unboosted iOS .measurement mic before SpeechLeveler AGC

struct SpscRing {
    float buf[kRingCapacity];
    std::atomic<size_t> head{0};
    std::atomic<size_t> tail{0};

    void clear() {
        tail.store(head.load(std::memory_order_acquire), std::memory_order_release);
    }

    size_t available_read() const {
        size_t h = head.load(std::memory_order_acquire);
        size_t t = tail.load(std::memory_order_relaxed);
        return h - t;
    }

    size_t write(const float *src, size_t n) {
        size_t h = head.load(std::memory_order_relaxed);
        size_t t = tail.load(std::memory_order_acquire);
        size_t free_space = kRingCapacity - (h - t);
        size_t to_write = n < free_space ? n : free_space;
        for (size_t i = 0; i < to_write; ++i) {
            buf[(h + i) & kRingMask] = src[i];
        }
        head.store(h + to_write, std::memory_order_release);
        return to_write;
    }

    size_t read(float *dst, size_t n) {
        size_t t = tail.load(std::memory_order_relaxed);
        size_t h = head.load(std::memory_order_acquire);
        size_t avail = h - t;
        size_t to_read = n < avail ? n : avail;
        for (size_t i = 0; i < to_read; ++i) {
            dst[i] = buf[(t + i) & kRingMask];
        }
        tail.store(t + to_read, std::memory_order_release);
        return to_read;
    }

    bool pop_one(float &val) {
        size_t t = tail.load(std::memory_order_relaxed);
        size_t h = head.load(std::memory_order_acquire);
        if (t == h) return false;
        val = buf[t & kRingMask];
        tail.store(t + 1, std::memory_order_release);
        return true;
    }

    void trim_to(size_t max_keep) {
        size_t h = head.load(std::memory_order_acquire);
        size_t t = tail.load(std::memory_order_relaxed);
        if (h - t > max_keep) {
            tail.store(h - max_keep, std::memory_order_release);
        }
    }
};

SpscRing g_in_rb;
SpscRing g_out_rb;
std::atomic<bool> g_prefer_bt_mic{false};
std::atomic<bool> g_session_configured{false};
std::atomic<bool> g_engine_running{false};
std::atomic<bool> g_want_running{false};
std::atomic<bool> g_perm_requested{false};

// Resampler state owned exclusively by each audio callback thread
double g_in_phase = 0.0;
float g_in_prev = 0.0f;
uint64_t g_tap_calls = 0;

double g_out_phase = 0.0;
float g_out_s0 = 0.0f;
float g_out_s1 = 0.0f;
bool g_out_primed = false;
uint64_t g_render_calls = 0;

AVAudioEngine *g_engine = nil;
AVAudioSourceNode *g_source_node = nil;
id g_route_observer = nil;
id g_interruption_observer = nil;
dispatch_queue_t g_audio_ctrl_queue = nil;
MLModel *g_coreml_sep = nil;
MLMultiArray *g_coreml_in_arr = nil;
MLDictionaryFeatureProvider *g_coreml_in_provider = nil;

dispatch_queue_t ctrl_queue() {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        g_audio_ctrl_queue = dispatch_queue_create("app.hearus.audioctrl", DISPATCH_QUEUE_SERIAL);
    });
    return g_audio_ctrl_queue;
}

void configure_session_locked(bool prefer_bt_mic, bool force) {
    bool prev_bt = g_prefer_bt_mic.exchange(prefer_bt_mic, std::memory_order_relaxed);
    if (!force && g_session_configured.load(std::memory_order_relaxed) && prev_bt == prefer_bt_mic) {
        return;
    }
    AVAudioSession *session = [AVAudioSession sharedInstance];
    AVAudioSessionCategoryOptions opts =
        AVAudioSessionCategoryOptionAllowBluetoothA2DP |
        AVAudioSessionCategoryOptionDefaultToSpeaker;
    if (prefer_bt_mic) {
        opts |= AVAudioSessionCategoryOptionAllowBluetoothHFP;
    }
    NSError *err = nil;
    [session setCategory:AVAudioSessionCategoryPlayAndRecord
                    mode:AVAudioSessionModeMeasurement
                 options:opts
                   error:&err];
    if (err != nil) {
        fprintf(stderr, "[HearUs iOS] setCategory error: %s\n", err.localizedDescription.UTF8String);
    }
    [session setPreferredSampleRate:48000.0 error:nil];
    [session setPreferredIOBufferDuration:0.010 error:nil];
    err = nil;
    [session setActive:YES error:&err];
    if (err != nil) {
        fprintf(stderr, "[HearUs iOS] setActive error: %s\n", err.localizedDescription.UTF8String);
    } else {
        g_session_configured.store(true, std::memory_order_relaxed);
    }
    fflush(stderr);
}

void stop_engine_locked() {
    g_engine_running.store(false, std::memory_order_release);
    if (g_engine != nil) {
        @try {
            [g_engine.inputNode removeTapOnBus:0];
        } @catch (NSException *ex) {
            fprintf(stderr, "[HearUs iOS] removeTap exception: %s\n", ex.reason.UTF8String);
        }
        [g_engine stop];
        [g_engine reset];
        g_engine = nil;
        g_source_node = nil;
    }
}

bool start_engine_locked(bool reconfigure_session) {
    stop_engine_locked();
    configure_session_locked(g_prefer_bt_mic.load(std::memory_order_relaxed), reconfigure_session);

    AVAudioEngine *engine = [[AVAudioEngine alloc] init];
    AVAudioInputNode *inputNode = engine.inputNode;
    AVAudioMixerNode *mixerNode = engine.mainMixerNode;
    AVAudioFormat *hwInFormat = [inputNode outputFormatForBus:0];
    AVAudioFormat *hwOutFormat = [engine.outputNode inputFormatForBus:0];
    if (hwInFormat == nil || hwInFormat.sampleRate <= 0.0 || hwInFormat.channelCount == 0) {
        fprintf(stderr, "[HearUs iOS] Invalid hwInFormat (sr=%.0f ch=%u)\n",
                hwInFormat ? hwInFormat.sampleRate : 0.0,
                hwInFormat ? (unsigned)hwInFormat.channelCount : 0);
        fflush(stderr);
        return false;
    }
    double sessionRate = [AVAudioSession sharedInstance].sampleRate;
    double outRate = (hwOutFormat != nil && hwOutFormat.sampleRate > 0.0)
                         ? hwOutFormat.sampleRate
                         : (sessionRate > 0.0 ? sessionRate : 48000.0);
    AVAudioChannelCount outCh =
        (hwOutFormat != nil && hwOutFormat.channelCount > 0) ? hwOutFormat.channelCount : 2;
    AVAudioFormat *srcFormat = [[AVAudioFormat alloc]
        initWithCommonFormat:AVAudioPCMFormatFloat32
                  sampleRate:outRate
                    channels:outCh
                 interleaved:NO];

    g_in_rb.clear();
    g_out_rb.clear();
    g_in_phase = 0.0;
    g_in_prev = 0.0f;
    g_out_phase = 0.0;
    g_out_s0 = 0.0f;
    g_out_s1 = 0.0f;
    g_out_primed = false;
    g_tap_calls = 0;
    g_render_calls = 0;

    // Native hardware-rate stereo AVAudioSourceNode: upsamples 16 kHz -> outRate lock-free
    // and fills all channels (L+R) for AirPods A2DP / wired headphones / speaker.
    double outStep = 16000.0 / outRate;
    AVAudioSourceNode *srcNode = [[AVAudioSourceNode alloc]
        initWithFormat:srcFormat
           renderBlock:^OSStatus(BOOL *isSilence,
                                 const AudioTimeStamp *timestamp,
                                 AVAudioFrameCount frameCount,
                                 AudioBufferList *outputData) {
               (void)timestamp;
               if (outputData == NULL || outputData->mNumberBuffers == 0) {
                   return noErr;
               }
               if (!g_out_primed) {
                   if (g_out_rb.available_read() < kPrimeOutSamples) {
                       for (UInt32 b = 0; b < outputData->mNumberBuffers; ++b) {
                           if (outputData->mBuffers[b].mData != NULL) {
                               memset(outputData->mBuffers[b].mData, 0,
                                      outputData->mBuffers[b].mDataByteSize);
                           }
                       }
                       if (isSilence != NULL) *isSilence = YES;
                       return noErr;
                   }
                   g_out_rb.pop_one(g_out_s0);
                   g_out_rb.pop_one(g_out_s1);
                   g_out_phase = 0.0;
                   g_out_primed = true;
               }

               // Gentle adaptive clock-drift tracking (+/- 0.4%, inaudible < 7 cents)
               // keeps playback buffer centered without ever dropping chunks or underrunning.
               size_t avail = g_out_rb.available_read();
               double step = outStep;
               if (avail > kHighOutWater) {
                   step = outStep * 1.004;
               } else if (avail < kLowOutWater) {
                   step = outStep * 0.996;
               }

               bool any_nonzero = false;
               bool underran = false;
               double energy = 0.0;
               for (AVAudioFrameCount i = 0; i < frameCount; ++i) {
                   while (g_out_phase >= 1.0) {
                       g_out_phase -= 1.0;
                       g_out_s0 = g_out_s1;
                       float next_s = 0.0f;
                       if (g_out_rb.pop_one(next_s)) {
                           g_out_s1 = next_s;
                       } else {
                           // Clickless smooth exponential decay instead of hard zero snap.
                           g_out_s1 *= 0.96f;
                           underran = true;
                       }
                   }
                   float sample = g_out_s0 + (float)g_out_phase * (g_out_s1 - g_out_s0);
                   g_out_phase += step;
                   if (fabsf(sample) > 1e-6f) any_nonzero = true;
                   energy += (double)sample * (double)sample;
                   for (UInt32 b = 0; b < outputData->mNumberBuffers; ++b) {
                       float *dst = (float *)outputData->mBuffers[b].mData;
                       if (dst == NULL) continue;
                       UInt32 ch = outputData->mBuffers[b].mNumberChannels;
                       if (ch <= 1) {
                           dst[i] = sample;
                       } else {
                           for (UInt32 c = 0; c < ch; ++c) dst[i * ch + c] = sample;
                       }
                   }
               }
               if (underran && g_out_rb.available_read() == 0) {
                   // Re-enter priming so we rebuild a clean 200 ms jitter cushion instead of
                   // stuttering on the edge of an empty buffer.
                   g_out_primed = false;
               }
               if (isSilence != NULL) *isSilence = !any_nonzero;
               ++g_render_calls;
               if ((g_render_calls % 200) == 1) {
                   fprintf(stderr, "[HearUs iOS] render #%llu out_rms=%.4f out_rb=%zu\n",
                           (unsigned long long)g_render_calls,
                           sqrt(energy / fmax((double)frameCount, 1.0)),
                           g_out_rb.available_read());
                   fflush(stderr);
               }
               return noErr;
           }];

    [engine attachNode:srcNode];
    [engine connect:srcNode to:mixerNode format:srcFormat];
    mixerNode.outputVolume = 1.0f;

    // Direct zero-allocation C++ tap resampler (native bus format -> 16 kHz mono).
    // Passing format:nil lets AVAudioEngine supply the exact live hardware bus format safely.
    [inputNode installTapOnBus:0
                    bufferSize:1024
                        format:nil
                         block:^(AVAudioPCMBuffer *buffer, AVAudioTime *when) {
                             (void)when;
                             if (buffer == nil || buffer.frameLength == 0) {
                                 return;
                             }
                             if (buffer.floatChannelData == NULL) {
                                 if (g_tap_calls == 0) {
                                     fprintf(stderr, "[HearUs iOS] tap floatChannelData is NULL (commonFmt=%lu)\n",
                                             (unsigned long)buffer.format.commonFormat);
                                     fflush(stderr);
                                 }
                                 return;
                             }
                             AVAudioFrameCount nIn = buffer.frameLength;
                             AVAudioChannelCount chCount = buffer.format.channelCount;
                             bool isInterleaved = buffer.format.isInterleaved;
                             double inRate = fmax(buffer.format.sampleRate, 8000.0);
                             double step = inRate / 16000.0;
                             float *const *channels = buffer.floatChannelData;

                             auto getMono = [&](AVAudioFrameCount idx) -> float {
                                 if (chCount <= 1) return channels[0][idx];
                                 float sum = 0.0f;
                                 if (isInterleaved) {
                                     const float *p = channels[0] + idx * chCount;
                                     for (AVAudioChannelCount c = 0; c < chCount; ++c) sum += p[c];
                                 } else {
                                     for (AVAudioChannelCount c = 0; c < chCount; ++c) sum += channels[c][idx];
                                 }
                                 return sum / (float)chCount;
                             };

                             float outChunk[2048];
                             size_t outCount = 0;
                             double energy = 0.0;
                             double nD = (double)nIn;

                             while (g_in_phase < nD && outCount < 2048) {
                                 long idx = (long)floor(g_in_phase);
                                 float frac = (float)(g_in_phase - (double)idx);
                                 float s0 = (idx < 0) ? g_in_prev : getMono((AVAudioFrameCount)idx);
                                 float s1 = ((idx + 1) >= (long)nIn)
                                                ? getMono(nIn - 1)
                                                : getMono((AVAudioFrameCount)(idx + 1));
                                 float v = (s0 + frac * (s1 - s0)) * kIosMicPreGain;
                                 v = fmaxf(-1.0f, fminf(1.0f, v));
                                 outChunk[outCount++] = v;
                                 energy += (double)v * (double)v;
                                 g_in_phase += step;
                             }
                             g_in_phase -= nD;
                             g_in_prev = getMono(nIn - 1);

                             if (outCount > 0) {
                                 g_in_rb.write(outChunk, outCount);
                             }
                             ++g_tap_calls;
                             if ((g_tap_calls % 50) == 1) {
                                 fprintf(stderr, "[HearUs iOS] tap #%llu in_frames=%u sr=%.0f -> 16k=%zu rms=%.4f in_rb=%zu\n",
                                         (unsigned long long)g_tap_calls,
                                         (unsigned)nIn,
                                         inRate,
                                         outCount,
                                         sqrt(energy / fmax((double)outCount, 1.0)),
                                         g_in_rb.available_read());
                                 fflush(stderr);
                             }
                         }];

    [engine prepare];
    NSError *startErr = nil;
    if (![engine startAndReturnError:&startErr]) {
        fprintf(stderr, "[HearUs iOS] AVAudioEngine start failed: %s\n",
                startErr.localizedDescription.UTF8String);
        fflush(stderr);
        [inputNode removeTapOnBus:0];
        return false;
    }

    g_engine = engine;
    g_source_node = srcNode;
    g_engine_running.store(true, std::memory_order_release);
    fprintf(stderr, "[HearUs iOS] AVAudioEngine STARTED (in=%.0fHz/%uch, out=%.0fHz/%uch)\n",
            hwInFormat.sampleRate, (unsigned)hwInFormat.channelCount,
            outRate, (unsigned)outCh);
    fflush(stderr);
    return true;
}

void install_observers_locked() {
    AVAudioSession *session = [AVAudioSession sharedInstance];
    if (g_route_observer == nil) {
        g_route_observer = [[NSNotificationCenter defaultCenter]
            addObserverForName:AVAudioSessionRouteChangeNotification
                        object:session
                         queue:nil
                    usingBlock:^(NSNotification *note) {
                        NSUInteger reason =
                            [note.userInfo[AVAudioSessionRouteChangeReasonKey] unsignedIntegerValue];
                        fprintf(stderr, "[HearUs iOS] Route changed (reason=%lu)\n",
                                (unsigned long)reason);
                        fflush(stderr);
                        // CRITICAL: Only restart on physical hardware plug/unplug (AirPods/headphones).
                        // Ignoring CategoryChange (3) & RouteConfigurationChange (8) prevents an
                        // infinite stop/start loop triggered by our own setCategory:/engine start!
                        if (reason != AVAudioSessionRouteChangeReasonNewDeviceAvailable &&
                            reason != AVAudioSessionRouteChangeReasonOldDeviceUnavailable) {
                            return;
                        }
                        dispatch_after(
                            dispatch_time(DISPATCH_TIME_NOW, (int64_t)(180 * NSEC_PER_MSEC)),
                            ctrl_queue(), ^{
                                if (g_want_running.load(std::memory_order_relaxed)) {
                                    start_engine_locked(false);
                                }
                            });
                    }];
    }
    if (g_interruption_observer == nil) {
        g_interruption_observer = [[NSNotificationCenter defaultCenter]
            addObserverForName:AVAudioSessionInterruptionNotification
                        object:session
                         queue:nil
                    usingBlock:^(NSNotification *note) {
                        NSNumber *typeNum = note.userInfo[AVAudioSessionInterruptionTypeKey];
                        if (typeNum.unsignedIntegerValue == AVAudioSessionInterruptionTypeBegan) {
                            dispatch_async(ctrl_queue(), ^{ stop_engine_locked(); });
                        } else if (typeNum.unsignedIntegerValue == AVAudioSessionInterruptionTypeEnded) {
                            dispatch_async(ctrl_queue(), ^{
                                if (g_want_running.load(std::memory_order_relaxed)) {
                                    start_engine_locked(true);
                                }
                            });
                        }
                    }];
    }
}

void copy_to_ml_array(const float *src, MLMultiArray *arr, size_t d1, size_t d2, size_t d3) {
    NSArray<NSNumber *> *strides = arr.strides;
    size_t s1 = (size_t)[strides[1] integerValue];
    size_t s2 = (size_t)[strides[2] integerValue];
    size_t s3 = (size_t)[strides[3] integerValue];

    if (arr.dataType == MLMultiArrayDataTypeFloat32) {
        float *dst = (float *)arr.dataPointer;
        for (size_t c = 0; c < d1; ++c) {
            for (size_t f = 0; f < d2; ++f) {
                const float *src_row = src + (c * d2 + f) * d3;
                float *dst_row = dst + c * s1 + f * s2;
                if (s3 == 1) {
                    memcpy(dst_row, src_row, d3 * sizeof(float));
                } else {
                    for (size_t t = 0; t < d3; ++t) dst_row[t * s3] = src_row[t];
                }
            }
        }
        return;
    }
    if (arr.dataType == MLMultiArrayDataTypeFloat16) {
        __fp16 *dst = (__fp16 *)arr.dataPointer;
        for (size_t c = 0; c < d1; ++c) {
            for (size_t f = 0; f < d2; ++f) {
                const float *src_row = src + (c * d2 + f) * d3;
                __fp16 *dst_row = dst + c * s1 + f * s2;
                for (size_t t = 0; t < d3; ++t) {
                    dst_row[t * s3] = (__fp16)src_row[t];
                }
            }
        }
    }
}

void copy_from_ml_array(MLMultiArray *arr, float *dst, size_t d1, size_t d2, size_t d3) {
    NSArray<NSNumber *> *strides = arr.strides;
    size_t s1 = (size_t)[strides[1] integerValue];
    size_t s2 = (size_t)[strides[2] integerValue];
    size_t s3 = (size_t)[strides[3] integerValue];

    if (arr.dataType == MLMultiArrayDataTypeFloat32) {
        const float *src = (const float *)arr.dataPointer;
        for (size_t c = 0; c < d1; ++c) {
            for (size_t f = 0; f < d2; ++f) {
                const float *src_row = src + c * s1 + f * s2;
                float *dst_row = dst + (c * d2 + f) * d3;
                if (s3 == 1) {
                    memcpy(dst_row, src_row, d3 * sizeof(float));
                } else {
                    for (size_t t = 0; t < d3; ++t) dst_row[t] = src_row[t * s3];
                }
            }
        }
        return;
    }
    if (arr.dataType == MLMultiArrayDataTypeFloat16) {
        const __fp16 *src = (const __fp16 *)arr.dataPointer;
        for (size_t c = 0; c < d1; ++c) {
            for (size_t f = 0; f < d2; ++f) {
                const __fp16 *src_row = src + c * s1 + f * s2;
                float *dst_row = dst + (c * d2 + f) * d3;
                for (size_t t = 0; t < d3; ++t) {
                    dst_row[t] = (float)src_row[t * s3];
                }
            }
        }
    }
}

} // namespace

extern "C" void voicelock_ios_configure_audio_session(bool prefer_bluetooth_mic) {
    dispatch_async(ctrl_queue(), ^{
        bool changed = (g_prefer_bt_mic.load(std::memory_order_relaxed) != prefer_bluetooth_mic);
        configure_session_locked(prefer_bluetooth_mic, changed);
        if (changed && g_want_running.load(std::memory_order_relaxed)) {
            start_engine_locked(false);
        }
    });
}

extern "C" bool voicelock_ios_audio_start(bool prefer_bluetooth_mic) {
    g_want_running.store(true, std::memory_order_release);
    g_prefer_bt_mic.store(prefer_bluetooth_mic, std::memory_order_relaxed);
    __block bool started = false;
    dispatch_sync(ctrl_queue(), ^{
        @autoreleasepool {
            install_observers_locked();
            AVAudioApplication *audioApp = [AVAudioApplication sharedInstance];
            AVAudioApplicationRecordPermission perm = audioApp.recordPermission;
            fprintf(stderr, "[HearUs iOS] voicelock_ios_audio_start perm=%ld\n", (long)perm);
            fflush(stderr);
            if (perm == AVAudioApplicationRecordPermissionGranted) {
                started = start_engine_locked(true);
            } else if (perm == AVAudioApplicationRecordPermissionUndetermined &&
                       !g_perm_requested.exchange(true)) {
                [AVAudioApplication requestRecordPermissionWithCompletionHandler:^(BOOL granted) {
                    fprintf(stderr, "[HearUs iOS] mic permission response: %d\n", granted ? 1 : 0);
                    fflush(stderr);
                    if (granted) {
                        dispatch_async(ctrl_queue(), ^{
                            if (g_want_running.load(std::memory_order_relaxed)) {
                                start_engine_locked(true);
                            }
                        });
                    }
                }];
            }
        }
    });
    return started || g_engine_running.load(std::memory_order_acquire);
}

extern "C" void voicelock_ios_audio_stop(void) {
    g_want_running.store(false, std::memory_order_release);
    dispatch_async(ctrl_queue(), ^{ stop_engine_locked(); });
}

extern "C" bool voicelock_ios_audio_is_running(void) {
    return g_engine_running.load(std::memory_order_acquire);
}

extern "C" size_t voicelock_ios_audio_read(float *dst, size_t max_len) {
    if (dst == NULL || max_len == 0) return 0;
    return g_in_rb.read(dst, max_len);
}

extern "C" size_t voicelock_ios_audio_write(const float *src, size_t len) {
    if (src == NULL || len == 0) return 0;
    if (g_out_rb.available_read() > kMaxOutLatency) {
        g_out_rb.trim_to(kTrimOutTarget);
    }
    return g_out_rb.write(src, len);
}

extern "C" void voicelock_ios_get_route(
    char *in_buf,
    size_t in_len,
    char *out_buf,
    size_t out_len,
    bool *headphones,
    bool *bt_a2dp,
    uint32_t *sample_rate
) {
    @autoreleasepool {
        AVAudioSession *session = [AVAudioSession sharedInstance];
        AVAudioSessionRouteDescription *route = session.currentRoute;
        AVAudioSessionPortDescription *inPort = route.inputs.firstObject;
        AVAudioSessionPortDescription *outPort = route.outputs.firstObject;

        const char *inName = inPort.portName ? inPort.portName.UTF8String : "iPhone Mic";
        const char *outName = outPort.portName ? outPort.portName.UTF8String : "iPhone Speaker";
        strlcpy(in_buf, inName, in_len);
        strlcpy(out_buf, outName, out_len);

        AVAudioSessionPort outType = outPort.portType;
        bool isA2DP = [outType isEqualToString:AVAudioSessionPortBluetoothA2DP];
        bool isHP = isA2DP ||
                    [outType isEqualToString:AVAudioSessionPortHeadphones] ||
                    [outType isEqualToString:AVAudioSessionPortBluetoothLE] ||
                    [outType isEqualToString:AVAudioSessionPortBluetoothHFP] ||
                    [outType isEqualToString:AVAudioSessionPortUSBAudio];
        if (headphones) *headphones = isHP;
        if (bt_a2dp) *bt_a2dp = isA2DP;
        if (sample_rate) *sample_rate = (uint32_t)(session.sampleRate > 0 ? session.sampleRate : 48000);
    }
}

extern "C" bool voicelock_ios_coreml_separate(
    const float *mix_spec,
    size_t count,
    float *stem0_out,
    float *stem1_out
);

extern "C" bool voicelock_ios_coreml_load(const char *compiled_model_path) {
    @autoreleasepool {
        if (!compiled_model_path) return false;
        NSString *path = [NSString stringWithUTF8String:compiled_model_path];
        NSURL *url = [NSURL fileURLWithPath:path];
        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsAll;
        NSError *err = nil;
        MLModel *model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        if (err != nil || model == nil) {
            fprintf(stderr, "[HearUs iOS] CoreML load failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "nil");
            fflush(stderr);
            return false;
        }
        g_coreml_sep = model;
        NSArray<NSNumber *> *shape = @[@1, @2, @257, @201];
        g_coreml_in_arr = [[MLMultiArray alloc] initWithShape:shape
                                                     dataType:MLMultiArrayDataTypeFloat32
                                                        error:&err];
        if (err != nil || g_coreml_in_arr == nil) {
            g_coreml_sep = nil;
            return false;
        }
        g_coreml_in_provider =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"mix_spec": g_coreml_in_arr}
                                                              error:&err];
        if (err != nil || g_coreml_in_provider == nil) {
            g_coreml_sep = nil;
            g_coreml_in_arr = nil;
            return false;
        }
        constexpr size_t kSpecCount = 2 * 257 * 201;
        float *zeros = (float *)calloc(kSpecCount, sizeof(float));
        float *s0 = (float *)malloc(kSpecCount * sizeof(float));
        float *s1 = (float *)malloc(kSpecCount * sizeof(float));
        bool ok = voicelock_ios_coreml_separate(zeros, kSpecCount, s0, s1);
        if (ok) {
            for (size_t i = 0; i < 64; ++i) {
                if (!isfinite(s0[i]) || !isfinite(s1[i])) {
                    ok = false;
                    break;
                }
            }
        }
        free(zeros);
        free(s0);
        free(s1);
        if (!ok) {
            fprintf(stderr, "[HearUs iOS] CoreML self-test failed — falling back to ONNX\n");
            fflush(stderr);
            g_coreml_sep = nil;
            return false;
        }
        fprintf(stderr, "[HearUs iOS] CoreML ANE separator loaded & self-tested OK!\n");
        fflush(stderr);
        return true;
    }
}

extern "C" bool voicelock_ios_coreml_separate(
    const float *mix_spec,
    size_t count,
    float *stem0_out,
    float *stem1_out
) {
    @autoreleasepool {
        constexpr size_t kExpected = 2 * 257 * 201;
        if (g_coreml_sep == nil || g_coreml_in_arr == nil || g_coreml_in_provider == nil ||
            mix_spec == NULL || stem0_out == NULL || stem1_out == NULL || count != kExpected) {
            return false;
        }
        NSError *err = nil;
        copy_to_ml_array(mix_spec, g_coreml_in_arr, 2, 257, 201);

        id<MLFeatureProvider> out =
            [g_coreml_sep predictionFromFeatures:g_coreml_in_provider error:&err];
        if (err != nil || out == nil) {
            fprintf(stderr, "[HearUs iOS] CoreML pred err: %s\n",
                    err ? err.localizedDescription.UTF8String : "nil");
            fflush(stderr);
            return false;
        }

        MLMultiArray *s0 = [out featureValueForName:@"stem0_spec"].multiArrayValue;
        MLMultiArray *s1 = [out featureValueForName:@"stem1_spec"].multiArrayValue;
        if (s0 == nil || s1 == nil) return false;

        copy_from_ml_array(s0, stem0_out, 2, 257, 201);
        copy_from_ml_array(s1, stem1_out, 2, 257, 201);
        return true;
    }
}
