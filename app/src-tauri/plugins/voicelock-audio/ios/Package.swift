// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "VoiceLockAudioPlugin",
    platforms: [
        .iOS(.v16),
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "VoiceLockAudioPlugin",
            targets: ["VoiceLockAudioPlugin"]
        ),
    ],
    targets: [
        .target(
            name: "VoiceLockAudioPlugin",
            path: "Sources"
        ),
    ]
)
