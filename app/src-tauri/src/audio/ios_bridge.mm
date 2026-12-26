#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static bool g_prefer_bt_mic = false;
static id g_interruption_observer = nil;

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
