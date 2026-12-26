#import <AVFoundation/AVFoundation.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <atomic>
#include <cmath>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr size_t kRingCapacity = 65536; // ~4.1 s @ 16 kHz (power of 2)
constexpr size_t kRingMask = kRingCapacity - 1;
constexpr size_t kMaxOutLatency = 14400; // cap playback buffer to ~0.9 s
constexpr size_t kTrimOutTarget = 6400;  // trim to ~0.4 s if drifted
constexpr float kIosMicPreGain = 2.6f;   // gentle preamp for unboosted .measurement mode

struct SpscRing {
    float buf[kRingCapacity];
    std::atomic<size_t> head{0}; // next write index
    std::atomic<size_t> tail{0}; // next read index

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
std::atomic<bool> g_engine_running{false};
std::atomic<bool> g_want_running{false};
std::atomic<bool> g_perm_requested{false};

AVAudioEngine *g_engine = nil;
AVAudioSourceNode *g_source_node = nil;
id g_route_observer = nil;
id g_interruption_observer = nil;
dispatch_queue_t g_audio_ctrl_queue = nil;
MLModel *g_coreml_sep = nil;

dispatch_queue_t ctrl_queue() {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        g_audio_ctrl_queue = dispatch_queue_create("app.hearus.audioctrl", DISPATCH_QUEUE_SERIAL);
    });
    return g_audio_ctrl_queue;
}

void configure_session_locked(bool prefer_bt_mic) {
    g_prefer_bt_mic.store(prefer_bt_mic, std::memory_order_relaxed);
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
        NSLog(@"[HearUs] AVAudioSession setCategory error: %@", err);
    }
    [session setPreferredSampleRate:48000.0 error:nil];
    [session setPreferredIOBufferDuration:0.010 error:nil];
    err = nil;
    [session setActive:YES error:&err];
    if (err != nil) {
        NSLog(@"[HearUs] AVAudioSession setActive error: %@", err);
    }
}

void stop_engine_locked() {
    g_engine_running.store(false, std::memory_order_release);
    if (g_engine != nil) {
        @try {
            [g_engine.inputNode removeTapOnBus:0];
        } @catch (NSException *ex) {
            NSLog(@"[HearUs] removeTap exception: %@", ex);
        }
        [g_engine stop];
        [g_engine reset];
        g_engine = nil;
        g_source_node = nil;
    }
}

bool start_engine_locked() {
    stop_engine_locked();
    configure_session_locked(g_prefer_bt_mic.load(std::memory_order_relaxed));

    AVAudioEngine *engine = [[AVAudioEngine alloc] init];
    AVAudioInputNode *inputNode = engine.inputNode;
    AVAudioFormat *hwInFormat = [inputNode outputFormatForBus:0];
    if (hwInFormat == nil || hwInFormat.sampleRate <= 0.0 || hwInFormat.channelCount == 0) {
        NSLog(@"[HearUs] Invalid input format: %@", hwInFormat);
        return false;
    }

    AVAudioFormat *fmt16k = [[AVAudioFormat alloc]
        initWithCommonFormat:AVAudioPCMFormatFloat32
                  sampleRate:16000.0
                    channels:1
                 interleaved:NO];
    AVAudioConverter *converter = [[AVAudioConverter alloc] initFromFormat:hwInFormat toFormat:fmt16k];
    if (converter == nil) {
        NSLog(@"[HearUs] Failed to create AVAudioConverter from %@", hwInFormat);
        return false;
    }

    AVAudioSourceNode *srcNode = [[AVAudioSourceNode alloc]
        initWithFormat:fmt16k
           renderBlock:^OSStatus(BOOL *isSilence,
                                 const AudioTimeStamp *timestamp,
                                 AVAudioFrameCount frameCount,
                                 AudioBufferList *outputData) {
               (void)timestamp;
               if (outputData->mNumberBuffers == 0 || outputData->mBuffers[0].mData == NULL) {
                   return noErr;
               }
               float *out = (float *)outputData->mBuffers[0].mData;
               size_t got = g_out_rb.read(out, (size_t)frameCount);
               if (got < (size_t)frameCount) {
                   memset(out + got, 0, ((size_t)frameCount - got) * sizeof(float));
               }
               if (isSilence != NULL) {
                   *isSilence = (got == 0);
               }
               return noErr;
           }];

    [engine attachNode:srcNode];
    [engine connect:srcNode to:engine.mainMixerNode format:fmt16k];
    engine.mainMixerNode.outputVolume = 1.0f;

    [inputNode installTapOnBus:0
                    bufferSize:1024
                        format:hwInFormat
                         block:^(AVAudioPCMBuffer *buffer, AVAudioTime *when) {
                             (void)when;
                             if (buffer == nil || buffer.frameLength == 0) return;
                             double ratio = 16000.0 / fmax(buffer.format.sampleRate, 1.0);
                             AVAudioFrameCount cap = (AVAudioFrameCount)(ceil(buffer.frameLength * ratio)) + 32;
                             AVAudioPCMBuffer *outBuf = [[AVAudioPCMBuffer alloc] initWithPCMFormat:fmt16k
                                                                                      frameCapacity:cap];
                             if (outBuf == nil) return;
                             __block BOOL consumed = NO;
                             NSError *convErr = nil;
                             AVAudioConverterOutputStatus status = [converter
                                 convertToBuffer:outBuf
                                           error:&convErr
                               withInputFromBlock:^AVAudioBuffer *(AVAudioPacketCount inPackets,
                                                                   AVAudioConverterInputStatus *outStatus) {
                                   (void)inPackets;
                                   if (consumed) {
                                       *outStatus = AVAudioConverterInputStatus_NoDataNow;
                                       return nil;
                                   }
                                   consumed = YES;
                                   *outStatus = AVAudioConverterInputStatus_HaveData;
                                   return buffer;
                               }];
                             if ((status == AVAudioConverterOutputStatus_HaveData ||
                                  status == AVAudioConverterOutputStatus_InputRanDry) &&
                                 outBuf.frameLength > 0 && outBuf.floatChannelData != NULL) {
                                 float *ch = outBuf.floatChannelData[0];
                                 size_t n = (size_t)outBuf.frameLength;
                                 for (size_t i = 0; i < n; ++i) {
                                     float v = ch[i] * kIosMicPreGain;
                                     ch[i] = fmaxf(-1.0f, fminf(1.0f, v));
                                 }
                                 g_in_rb.write(ch, n);
                             }
                         }];

    [engine prepare];
    NSError *startErr = nil;
    if (![engine startAndReturnError:&startErr]) {
        NSLog(@"[HearUs] AVAudioEngine start failed: %@", startErr);
        [inputNode removeTapOnBus:0];
        return false;
    }

    g_in_rb.clear();
    g_out_rb.clear();
    g_engine = engine;
    g_source_node = srcNode;
    g_engine_running.store(true, std::memory_order_release);
    NSLog(@"[HearUs] AVAudioEngine started (hwIn=%.0f Hz, ch=%u)",
          hwInFormat.sampleRate, (unsigned)hwInFormat.channelCount);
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
                        NSNumber *reason = note.userInfo[AVAudioSessionRouteChangeReasonKey];
                        NSLog(@"[HearUs] Audio route changed (reason=%@) — restarting engine", reason);
                        dispatch_async(ctrl_queue(), ^{
                            if (g_want_running.load(std::memory_order_relaxed)) {
                                start_engine_locked();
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
                            dispatch_async(ctrl_queue(), ^{
                                stop_engine_locked();
                            });
                        } else if (typeNum.unsignedIntegerValue == AVAudioSessionInterruptionTypeEnded) {
                            dispatch_async(ctrl_queue(), ^{
                                if (g_want_running.load(std::memory_order_relaxed)) {
                                    start_engine_locked();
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
        configure_session_locked(prefer_bluetooth_mic);
        if (changed && g_want_running.load(std::memory_order_relaxed)) {
            start_engine_locked();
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
            AVAudioSession *session = [AVAudioSession sharedInstance];
            AVAudioSessionRecordPermission perm = session.recordPermission;
            if (perm == AVAudioSessionRecordPermissionGranted) {
                started = start_engine_locked();
            } else if (perm == AVAudioSessionRecordPermissionUndetermined &&
                       !g_perm_requested.exchange(true)) {
                [session requestRecordPermission:^(BOOL granted) {
                    if (granted) {
                        dispatch_async(ctrl_queue(), ^{
                            if (g_want_running.load(std::memory_order_relaxed)) {
                                start_engine_locked();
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
    dispatch_async(ctrl_queue(), ^{
        stop_engine_locked();
    });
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
            NSLog(@"[HearUs] CoreML load failed: %@", err);
            return false;
        }
        g_coreml_sep = model;
        // Self-test one zero tensor to guarantee ANE compilation & strides work cleanly.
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
            NSLog(@"[HearUs] CoreML self-test failed; falling back to ONNX Runtime");
            g_coreml_sep = nil;
            return false;
        }
        NSLog(@"[HearUs] CoreML ANE separator loaded & self-tested OK");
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
        if (g_coreml_sep == nil || mix_spec == NULL || stem0_out == NULL ||
            stem1_out == NULL || count != kExpected) {
            return false;
        }
        NSError *err = nil;
        NSArray<NSNumber *> *shape = @[@1, @2, @257, @201];
        MLMultiArray *inArr = [[MLMultiArray alloc] initWithShape:shape
                                                         dataType:MLMultiArrayDataTypeFloat32
                                                            error:&err];
        if (err != nil || inArr == nil) return false;
        copy_to_ml_array(mix_spec, inArr, 2, 257, 201);

        MLDictionaryFeatureProvider *input =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"mix_spec": inArr}
                                                              error:&err];
        if (err != nil || input == nil) return false;

        id<MLFeatureProvider> out = [g_coreml_sep predictionFromFeatures:input error:&err];
        if (err != nil || out == nil) {
            NSLog(@"[HearUs] CoreML prediction error: %@", err);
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
