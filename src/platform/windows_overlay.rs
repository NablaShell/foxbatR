//! Windows-specific overlay window flags (`WS_EX_LAYERED`, `WS_EX_TRANSPARENT`,
//! `WS_EX_TOPMOST`, `WS_EX_NOACTIVATE`, `WS_EX_TOOLWINDOW`) and dynamic
//! alpha-mask click-through toggling via `windows-rs`.

#![cfg(target_os = "windows")]

use windows::Win32::Foundation::{HWND, LPARAM, POINT};
use windows::Win32::Graphics::Gdi::{
    GetMonitorInfoW, MonitorFromPoint, MONITORINFO, MONITOR_DEFAULTTONEAREST,
};
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetCursorPos, GetWindowLongPtrW, GetWindowTextW, GetWindowThreadProcessId,
    SetWindowLongPtrW, SetWindowPos, GWL_EXSTYLE, HWND_TOPMOST, SWP_FRAMECHANGED, SWP_NOACTIVATE,
    SWP_NOMOVE, SWP_NOSIZE, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_EX_TRANSPARENT,
};

use super::mask::hit_test_scene;
use super::{OverlayAssetFrames, OverlayLayer, OverlayScene};

/// Find an overlay window's `HWND` owned by the current process matching `title`.
pub fn find_process_window_by_title(title: &str) -> Option<isize> {
    struct Search<'a> {
        pid: u32,
        target: &'a str,
        found: Option<isize>,
    }

    unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> windows::core::BOOL {
        let state = unsafe { &mut *(lparam.0 as *mut Search<'_>) };
        let mut pid = 0u32;
        unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };
        if pid != state.pid {
            return true.into();
        }
        let mut buf = [0u16; 256];
        let len = unsafe { GetWindowTextW(hwnd, &mut buf) };
        if len > 0 {
            let text = String::from_utf16_lossy(&buf[..len as usize]);
            if text == state.target {
                state.found = Some(hwnd.0 as isize);
                return false.into();
            }
        }
        true.into()
    }

    let mut search = Search {
        pid: std::process::id(),
        target: title,
        found: None,
    };
    unsafe {
        let _ = EnumWindows(Some(enum_proc), LPARAM(&mut search as *mut _ as isize));
    }
    search.found
}

/// Apply Win32 layered overlay styles and update `WS_EX_TRANSPARENT` dynamically.
pub fn apply_overlay_styles(hwnd_raw: isize, passthrough: bool, layer: OverlayLayer) {
    if hwnd_raw == 0 {
        return;
    }
    let hwnd = HWND(hwnd_raw as *mut _);
    unsafe {
        let current = GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32;
        let mut desired =
            current | WS_EX_LAYERED.0 | WS_EX_TOPMOST.0 | WS_EX_NOACTIVATE.0 | WS_EX_TOOLWINDOW.0;
        if passthrough {
            desired |= WS_EX_TRANSPARENT.0;
        } else {
            desired &= !WS_EX_TRANSPARENT.0;
        }
        if desired != current {
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, desired as isize);
        }
        let _ = layer;
        let _ = SetWindowPos(
            hwnd,
            Some(HWND_TOPMOST),
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
        );
    }
}

/// Update dynamic click-through (`WS_EX_TRANSPARENT`) on Windows by checking
/// whether the cursor currently sits over an opaque interactive sprite pixel.
pub fn sync_dynamic_passthrough(
    hwnd_raw: isize,
    scene: &OverlayScene,
    assets: &[Option<OverlayAssetFrames>],
    fallback_scale: f32,
) -> bool {
    if hwnd_raw == 0 {
        return true;
    }
    let has_interactive = scene.enabled
        && scene.tracks.iter().any(|t| {
            t.visible && !t.click_through && (scene.interactive_mode || t.interactive || t.draggable)
        });
    if !has_interactive {
        apply_overlay_styles(hwnd_raw, true, scene.layer);
        return true;
    }

    let hwnd = HWND(hwnd_raw as *mut _);
    let mut pt = POINT::default();
    let ok = unsafe { GetCursorPos(&mut pt) }.is_ok();
    if !ok {
        apply_overlay_styles(hwnd_raw, true, scene.layer);
        return true;
    }

    let dpi = unsafe { GetDpiForWindow(hwnd) };
    let scale = if dpi > 0 {
        dpi as f32 / 96.0
    } else {
        fallback_scale.max(0.5)
    };
    let _monitor = unsafe { MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST) };
    let mut mi = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    let _ = unsafe { GetMonitorInfoW(_monitor, &mut mi) };

    let gx = pt.x as f32 / scale;
    let gy = pt.y as f32 / scale;
    let hit = hit_test_scene(scene, assets, gx, gy).is_some();
    let passthrough = !hit;
    apply_overlay_styles(hwnd_raw, passthrough, scene.layer);
    passthrough
}
