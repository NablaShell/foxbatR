use std::path::PathBuf;

use anima_runner::AnimaApp;

const USAGE: &str = "\
Anima Runner — runtime for AnimaEngine .mdaa animation packs

USAGE:
    anima-runner [OPTIONS] [PACK]

    PACK can be a .mdaa/.zip archive or an unpacked pack directory.

OPTIONS:
    -h, --help               Show this help
    -i, --inspect <PACK>     Print pack contents and a self-match sanity check
    -s, --simulate <PACK> [S]
                             Run the trigger state machine headlessly for S seconds
                             (default 8) and print track state and sounds
    -a, --assets <PATH>      Extra archive/folder with animation assets and
                             sounds, used when the pack cannot find them itself
    -r, --run                Start the runtime automatically after loading
        --start-hidden       Load the pack without showing the control window
                             (the overlay still renders)

ENVIRONMENT:
    RUST_LOG                 Log filter, e.g. `info` (default) or `debug`
";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Gui,
    Inspect,
    Simulate,
}

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return Ok(());
    }

    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut mode = Mode::Gui;
    let mut positional: Vec<String> = Vec::new();
    let mut assets: Option<PathBuf> = None;
    let mut autorun = false;
    let mut start_hidden = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-i" | "--inspect" => mode = Mode::Inspect,
            "-s" | "--simulate" => mode = Mode::Simulate,
            "-a" | "--assets" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    eprintln!("missing value for --assets");
                    std::process::exit(2);
                };
                assets = Some(PathBuf::from(value));
            }
            "-r" | "--run" => autorun = true,
            "--start-hidden" => start_hidden = true,
            flag if flag.starts_with('-') => {
                eprintln!("unknown option: {flag}\n\n{USAGE}");
                std::process::exit(2);
            }
            value => positional.push(value.to_string()),
        }
        i += 1;
    }

    let pack = positional.first().map(PathBuf::from);
    let assets = assets.as_deref();

    // `--inspect` is a headless format/health check, handy in CI.
    if mode == Mode::Inspect {
        let Some(path) = pack else {
            eprintln!("usage: anima-runner --inspect <pack.mdaa|pack.zip|folder>");
            std::process::exit(2);
        };
        match anima_runner::inspect_with_assets(&path, assets) {
            Ok(report) => print!("{report}"),
            Err(err) => {
                eprintln!("inspect failed: {err:#}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }

    // `--simulate` runs the trigger state machine without a display.
    if mode == Mode::Simulate {
        let Some(path) = pack else {
            eprintln!("usage: anima-runner --simulate <pack.mdaa|pack.zip|folder> [seconds]");
            std::process::exit(2);
        };
        let seconds = positional
            .get(1)
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(8.0);
        match anima_runner::simulate_with_assets(&path, assets, seconds) {
            Ok(report) => print!("{report}"),
            Err(err) => {
                eprintln!("simulate failed: {err:#}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }

    #[allow(unused_mut)]
    let mut wgpu_setup = eframe::egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    #[cfg(target_os = "windows")]
    {
        // DirectComposition visual swapchains are required on DX12 for per-pixel alpha.
        wgpu_setup
            .instance_descriptor
            .backend_options
            .dx12
            .presentation_system = wgpu::Dx12SwapchainKind::DxgiFromVisual;
    }

    let initial_assets = assets.map(PathBuf::from);
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            wgpu_setup: eframe::egui_wgpu::WgpuSetup::CreateNew(wgpu_setup),
            ..Default::default()
        },
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Anima Runner")
            .with_inner_size([1180.0, 760.0])
            .with_min_inner_size([860.0, 540.0])
            // The root window needs a transparent-capable surface config, otherwise
            // eframe refuses to make deferred overlay viewports see-through.
            // Every pixel of the root is painted by our panels, so it still
            // looks opaque.
            .with_transparent(true)
            .with_visible(!start_hidden),
        ..Default::default()
    };

    eframe::run_native(
        "Anima Runner",
        options,
        Box::new(move |cc| {
            Ok(Box::new(AnimaApp::new(
                cc,
                pack.clone(),
                initial_assets.clone(),
                autorun,
            )))
        }),
    )
}
