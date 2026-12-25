fn main() {
    #[cfg(target_os = "macos")]
    link_macos_clang_rt();
    tauri_build::build();
}

#[cfg(target_os = "macos")]
fn link_macos_clang_rt() {
    if let Ok(output) = std::process::Command::new("xcrun")
        .args(["clang", "--print-resource-dir"])
        .output()
    {
        if output.status.success() {
            let dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let darwin_lib = format!("{dir}/lib/darwin");
            println!("cargo:rustc-link-search=native={darwin_lib}");
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
    }
}
