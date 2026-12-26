fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        link_apple_clang_rt("clang_rt.osx");
    } else if target_os == "ios" {
        println!("cargo:rerun-if-changed=src/audio/ios_bridge.mm");
        cc::Build::new()
            .cpp(true)
            .file("src/audio/ios_bridge.mm")
            .flag("-fobjc-arc")
            .flag("-ObjC++")
            .compile("voicelock_ios_bridge");
        println!("cargo:rustc-link-lib=framework=AVFoundation");
        println!("cargo:rustc-link-lib=framework=CoreML");
    }
    #[cfg(feature = "tauri-app")]
    tauri_build::build();
}

fn link_apple_clang_rt(lib_name: &str) {
    if let Ok(output) = std::process::Command::new("xcrun")
        .args(["clang", "--print-resource-dir"])
        .output()
    {
        if output.status.success() {
            let dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let darwin_lib = format!("{dir}/lib/darwin");
            println!("cargo:rustc-link-search=native={darwin_lib}");
            println!("cargo:rustc-link-lib=static={lib_name}");
        }
    }
}
