use tauri::Manager;

#[cfg(target_os = "macos")]
fn enable_media_devices(app: &mut tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    use objc2::msg_send;
    use objc2::runtime::AnyObject;
    use objc2_foundation::{NSNumber, NSString};

    let window = app
        .get_webview_window("main")
        .ok_or("no main webview window")?;

    window.with_webview(|webview| unsafe {
        // Tauri's PlatformWebview gives us the underlying WKWebView pointer on macOS.
        let wkwebview: *mut AnyObject = webview.inner().cast();
        let config: *mut AnyObject = msg_send![wkwebview, configuration];
        let prefs: *mut AnyObject = msg_send![config, preferences];

        // Both flags are required for navigator.mediaDevices.getUserMedia to be
        // exposed in WKWebView. They're private KVC keys but stable since macOS 10.13.
        let yes = NSNumber::numberWithBool(true);
        let media_key = NSString::from_str("mediaDevicesEnabled");
        let peer_key = NSString::from_str("peerConnectionEnabled");
        let _: () = msg_send![prefs, setValue: &*yes, forKey: &*media_key];
        let _: () = msg_send![prefs, setValue: &*yes, forKey: &*peer_key];
    })?;

    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            #[cfg(target_os = "macos")]
            enable_media_devices(app)?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
