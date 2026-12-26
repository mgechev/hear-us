#import <AVFoundation/AVFoundation.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static bool g_prefer_bt_mic = false;
static id g_interruption_observer = nil;
static MLModel *g_coreml_sep = nil;

extern "C" void voicelock_ios_configure_audio_session(bool prefer_bluetooth_mic) {
    g_prefer_bt_mic = prefer_bluetooth_mic;
    @autoreleasepool {
        AVAudioSession *session = [AVAudioSession sharedInstance];
        AVAudioSessionCategoryOptions opts =
            AVAudioSessionCategoryOptionAllowBluetoothA2DP |
            AVAudioSessionCategoryOptionDefaultToSpeaker;
        if (prefer_bluetooth_mic) {
            opts |= AVAudioSessionCategoryOptionAllowBluetoothHFP;
        }
        NSError *err = nil;
        [session setCategory:AVAudioSessionCategoryPlayAndRecord
                        mode:AVAudioSessionModeMeasurement
                     options:opts
                       error:&err];
        [session setPreferredSampleRate:48000.0 error:nil];
        [session setPreferredIOBufferDuration:0.010 error:nil];
        [session setActive:YES error:&err];

        if (g_interruption_observer == nil) {
            g_interruption_observer = [[NSNotificationCenter defaultCenter]
                addObserverForName:AVAudioSessionInterruptionNotification
                            object:session
                             queue:nil
                        usingBlock:^(NSNotification *note) {
                            NSNumber *typeNum = note.userInfo[AVAudioSessionInterruptionTypeKey];
                            if (typeNum.unsignedIntegerValue == AVAudioSessionInterruptionTypeEnded) {
                                voicelock_ios_configure_audio_session(g_prefer_bt_mic);
                            }
                        }];
        }
    }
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

extern "C" bool voicelock_ios_coreml_load(const char *compiled_model_path) {
    @autoreleasepool {
        if (!compiled_model_path) return false;
        NSString *path = [NSString stringWithUTF8String:compiled_model_path];
        NSURL *url = [NSURL fileURLWithPath:path];
        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsAll; // Apple Neural Engine + GPU
        NSError *err = nil;
        MLModel *model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        if (err != nil || model == nil) {
            return false;
        }
        g_coreml_sep = model;
        return true;
    }
}

static void extract_ml_array(MLMultiArray *arr, float *dst, size_t count) {
    if (arr.dataType == MLMultiArrayDataTypeFloat32) {
        memcpy(dst, arr.dataPointer, count * sizeof(float));
        return;
    }
    if (arr.dataType == MLMultiArrayDataTypeFloat16) {
        const __fp16 *src = (const __fp16 *)arr.dataPointer;
        for (size_t i = 0; i < count; ++i) {
            dst[i] = (float)src[i];
        }
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        dst[i] = [[arr objectAtIndexedSubscript:(NSInteger)i] floatValue];
    }
}

extern "C" bool voicelock_ios_coreml_separate(
    const float *mix_spec,
    size_t count,
    float *stem0_out,
    float *stem1_out
) {
    @autoreleasepool {
        if (g_coreml_sep == nil || mix_spec == NULL || stem0_out == NULL || stem1_out == NULL) {
            return false;
        }
        NSError *err = nil;
        NSArray<NSNumber *> *shape = @[@1, @2, @257, @201];
        MLMultiArray *inArr = [[MLMultiArray alloc] initWithShape:shape
                                                         dataType:MLMultiArrayDataTypeFloat32
                                                            error:&err];
        if (err != nil || inArr == nil) return false;
        memcpy(inArr.dataPointer, mix_spec, count * sizeof(float));

        MLDictionaryFeatureProvider *input =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"mix_spec": inArr}
                                                              error:&err];
        if (err != nil || input == nil) return false;

        id<MLFeatureProvider> out = [g_coreml_sep predictionFromFeatures:input error:&err];
        if (err != nil || out == nil) return false;

        MLMultiArray *s0 = [out featureValueForName:@"stem0_spec"].multiArrayValue;
        MLMultiArray *s1 = [out featureValueForName:@"stem1_spec"].multiArrayValue;
        if (s0 == nil || s1 == nil) return false;

        extract_ml_array(s0, stem0_out, count);
        extract_ml_array(s1, stem1_out, count);
        return true;
    }
}
