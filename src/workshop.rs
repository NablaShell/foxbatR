//! Steam Workshop downloader backed by `steamcmd`.
//!
//! Validates Workshop item IDs / URLs strictly as `u64` (preventing command
//! injection), locates or installs `steamcmd` into `~/.local/share/foxbat/steamcmd/`,
//! runs downloads in a background thread while streaming status logs to the UI,
//! and safely collects animated `.apng` / `.png` files within the downloaded
//! item directory using `canonicalize().starts_with(item_dir)`.

use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};

use eframe::egui;

use crate::i18n::Lang;

/// Official Valve Akamai CDN tarball for Linux `steamcmd`.
pub const STEAMCMD_LINUX_URL: &str =
    "https://steamcdn-a.akamaihd.net/client/installer/steamcmd_linux.tar.gz";

/// Default Steam App ID (Anima Engine) pre-filled in the Workshop UI.
pub const DEFAULT_WORKSHOP_APP_ID: &str = "3474900";

/// Events emitted by background `steamcmd` install or download tasks.
#[derive(Debug, Clone)]
pub enum WorkshopEvent {
    Log(String),
    InstallFinished {
        ok: bool,
        message: String,
    },
    DownloadFinished {
        ok: bool,
        message: String,
        files: Vec<PathBuf>,
    },
}

/// UI and background-worker state for the Steam Workshop downloader.
pub struct WorkshopState {
    pub item_input: String,
    pub app_id_input: String,
    pub busy: bool,
    pub status: String,
    pub status_is_error: bool,
    pub logs: Vec<String>,
    pub steamcmd_path: Option<PathBuf>,
    rx: Option<Receiver<WorkshopEvent>>,
}

impl Default for WorkshopState {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkshopState {
    pub fn new() -> Self {
        Self {
            item_input: String::new(),
            app_id_input: DEFAULT_WORKSHOP_APP_ID.to_string(),
            busy: false,
            status: String::new(),
            status_is_error: false,
            logs: Vec::new(),
            steamcmd_path: find_steamcmd(),
            rx: None,
        }
    }

    pub fn refresh_steamcmd(&mut self) {
        self.steamcmd_path = find_steamcmd();
    }

    /// Insert pasted text into `item_input` and immediately extract numeric ID
    /// (and optional `appid=`) if valid.
    pub fn apply_pasted_input(&mut self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        match parse_workshop_input(trimmed) {
            Ok((item_id, maybe_app_id)) => {
                self.item_input = item_id.to_string();
                if let Some(app_id) = maybe_app_id {
                    self.app_id_input = app_id.to_string();
                }
                self.status.clear();
                self.status_is_error = false;
            }
            Err(err) => {
                self.item_input = trimmed.to_string();
                self.status = err;
                self.status_is_error = true;
            }
        }
    }

    fn push_log(&mut self, line: String) {
        self.logs.push(line);
        if self.logs.len() > 250 {
            let overflow = self.logs.len() - 250;
            self.logs.drain(0..overflow);
        }
    }

    pub fn start_install(&mut self, ctx: &egui::Context, lang: Lang) {
        if self.busy {
            return;
        }
        let Some(install_dir) = local_steamcmd_dir() else {
            self.status = lang
                .pick(
                    "Failed to determine HOME for ~/.local/share/foxbat/steamcmd",
                    "Не удалось определить HOME для ~/.local/share/foxbat/steamcmd",
                )
                .into();
            self.status_is_error = true;
            return;
        };

        self.busy = true;
        self.status_is_error = false;
        self.status = lang
            .pick("Installing SteamCMD...", "Установка SteamCMD...")
            .into();
        self.logs.clear();
        self.push_log(format!(
            "{}: {}",
            lang.pick("Target directory", "Целевая директория"),
            install_dir.display()
        ));

        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let ctx_clone = ctx.clone();

        std::thread::spawn(move || {
            let res = install_steamcmd_blocking(&install_dir, &tx, &ctx_clone);
            match res {
                Ok(bin) => {
                    let _ = tx.send(WorkshopEvent::InstallFinished {
                        ok: true,
                        message: format!(
                            "{}: {}",
                            lang.pick("SteamCMD installed", "SteamCMD установлен"),
                            bin.display()
                        ),
                    });
                }
                Err(err) => {
                    let _ = tx.send(WorkshopEvent::InstallFinished {
                        ok: false,
                        message: format!(
                            "{}: {err}",
                            lang.pick("SteamCMD install error", "Ошибка установки SteamCMD")
                        ),
                    });
                }
            }
            ctx_clone.request_repaint();
        });
    }

    pub fn start_download(&mut self, ctx: &egui::Context, lang: Lang) {
        if self.busy {
            return;
        }
        let Some(steamcmd) = self.steamcmd_path.clone().or_else(find_steamcmd) else {
            self.status = lang
                .pick(
                    "SteamCMD not found. Install it locally or in PATH.",
                    "SteamCMD не найден. Установите его локально или в PATH.",
                )
                .into();
            self.status_is_error = true;
            return;
        };
        let (item_id, maybe_url_app_id) = match parse_workshop_input(&self.item_input) {
            Ok(parsed) => parsed,
            Err(err) => {
                self.status = err;
                self.status_is_error = true;
                return;
            }
        };
        if let Some(url_app_id) = maybe_url_app_id {
            self.app_id_input = url_app_id.to_string();
        }
        let app_id = match parse_app_id(&self.app_id_input) {
            Ok(id) => id,
            Err(err) => {
                self.status = err;
                self.status_is_error = true;
                return;
            }
        };
        let Some(data_dir) = foxbat_data_dir() else {
            self.status = lang
                .pick(
                    "Failed to determine data directory (~/.local/share/foxbat)",
                    "Не удалось определить директорию данных (~/.local/share/foxbat)",
                )
                .into();
            self.status_is_error = true;
            return;
        };
        let workshop_dir = data_dir.join("workshop");

        self.busy = true;
        self.status_is_error = false;
        self.status = match lang {
            Lang::En => format!("Downloading Workshop ID {item_id} (App {app_id})..."),
            Lang::Ru => format!("Загрузка Workshop ID {item_id} (App {app_id})..."),
        };
        self.logs.clear();
        self.push_log(format!(
            "{}: {} +force_install_dir {} +login anonymous +workshop_download_item {} {} +quit",
            lang.pick("Run", "Запуск"),
            steamcmd.display(),
            workshop_dir.display(),
            app_id,
            item_id
        ));

        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let ctx_clone = ctx.clone();

        std::thread::spawn(move || {
            let res = download_workshop_blocking(
                &steamcmd,
                &workshop_dir,
                app_id,
                item_id,
                &tx,
                &ctx_clone,
            );
            match res {
                Ok(files) => {
                    let msg = if files.is_empty() {
                        match lang {
                            Lang::En => format!(
                                "Item {item_id} downloaded, but no animated .apng/.png files were found inside."
                            ),
                            Lang::Ru => format!(
                                "Предмет {item_id} скачан, но анимированные .apng/.png внутри не найдены."
                            ),
                        }
                    } else {
                        match lang {
                            Lang::En => format!(
                                "Done: found {} animated file(s) for item {item_id}.",
                                files.len()
                            ),
                            Lang::Ru => format!(
                                "Готово: найдено {} анимированных файлов для предмета {item_id}.",
                                files.len()
                            ),
                        }
                    };
                    let _ = tx.send(WorkshopEvent::DownloadFinished {
                        ok: true,
                        message: msg,
                        files,
                    });
                }
                Err(err) => {
                    let _ = tx.send(WorkshopEvent::DownloadFinished {
                        ok: false,
                        message: format!(
                            "{}: {err}",
                            lang.pick("Workshop download error", "Ошибка загрузки Workshop")
                        ),
                        files: Vec::new(),
                    });
                }
            }
            ctx_clone.request_repaint();
        });
    }

    /// Poll background worker events and return any downloaded APNG paths ready to spawn.
    pub fn poll(&mut self) -> Vec<PathBuf> {
        let mut events = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(ev) = rx.try_recv() {
                events.push(ev);
            }
        }

        let mut spawn_files = Vec::new();
        let mut finished = false;
        let mut new_steamcmd = false;

        for ev in events {
            match ev {
                WorkshopEvent::Log(line) => {
                    self.push_log(line);
                }
                WorkshopEvent::InstallFinished { ok, message } => {
                    self.push_log(message.clone());
                    self.status = message;
                    self.status_is_error = !ok;
                    self.busy = false;
                    finished = true;
                    if ok {
                        new_steamcmd = true;
                    }
                }
                WorkshopEvent::DownloadFinished { ok, message, files } => {
                    self.push_log(message.clone());
                    self.status = message;
                    self.status_is_error = !ok;
                    self.busy = false;
                    finished = true;
                    if ok {
                        spawn_files.extend(files);
                    }
                }
            }
        }

        if finished {
            self.rx = None;
        }
        if new_steamcmd {
            self.refresh_steamcmd();
        }
        spawn_files
    }
}

/// Base data directory: `$XDG_DATA_HOME/foxbat` or `~/.local/share/foxbat`.
pub fn foxbat_data_dir() -> Option<PathBuf> {
    if let Ok(base) = std::env::var("XDG_DATA_HOME") {
        if !base.is_empty() {
            return Some(PathBuf::from(base).join("foxbat"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return Some(PathBuf::from(home).join(".local").join("share").join("foxbat"));
        }
    }
    None
}

pub fn local_steamcmd_dir() -> Option<PathBuf> {
    foxbat_data_dir().map(|d| d.join("steamcmd"))
}

pub fn local_steamcmd_bin() -> Option<PathBuf> {
    #[cfg(windows)]
    let name = "steamcmd.exe";
    #[cfg(not(windows))]
    let name = "steamcmd.sh";
    local_steamcmd_dir().map(|d| d.join(name))
}

/// Search `PATH` and `~/.local/share/foxbat/steamcmd/steamcmd.sh` for `steamcmd`.
pub fn find_steamcmd() -> Option<PathBuf> {
    if let Some(path_var) = std::env::var_os("PATH") {
        #[cfg(windows)]
        let candidates = ["steamcmd.exe", "steamcmd"];
        #[cfg(not(windows))]
        let candidates = ["steamcmd", "steamcmd.sh"];

        for dir in std::env::split_paths(&path_var) {
            for name in candidates {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    if let Some(local) = local_steamcmd_bin() {
        if local.is_file() {
            return Some(local);
        }
    }

    None
}

/// Strictly parse a Steam App ID (`u64` > 0) rejecting any non-digit characters or flags.
pub fn parse_app_id(input: &str) -> Result<u64, String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err("Укажите Steam App ID (только цифры).".into());
    }
    if !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err("App ID должен содержать строго только цифры.".into());
    }
    let id: u64 = trimmed
        .parse()
        .map_err(|_| "Некорректный App ID (переполнение u64).".to_string())?;
    if id == 0 {
        return Err("App ID должен быть больше нуля.".into());
    }
    Ok(id)
}

/// Strictly extract `(item_id, optional_app_id)` from either a numeric string
/// or a `steamcommunity.com` URL (`?id=<digits>` and optional `&appid=<digits>`),
/// rejecting any extraneous characters, whitespace, shell metacharacters, or CLI flags.
pub fn parse_workshop_input(input: &str) -> Result<(u64, Option<u64>), String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err("Введите ссылку Steam Workshop или числовой ID предмета.".into());
    }
    if trimmed.starts_with('-') || trimmed.starts_with('+') {
        return Err("Некорректный ввод: флаги командной строки запрещены.".into());
    }
    if trimmed.chars().any(|c| {
        c.is_whitespace()
            || c.is_control()
            || matches!(
                c,
                ';' | '|' | '$' | '`' | '\'' | '"' | '\\' | '<' | '>' | '(' | ')' | '{' | '}'
            )
    }) {
        return Err("Некорректный ввод: обнаружены недопустимые символы.".into());
    }

    // Pure numeric ID
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        let id: u64 = trimmed
            .parse()
            .map_err(|_| "Некорректный ID (переполнение u64).".to_string())?;
        if id == 0 {
            return Err("ID предмета должен быть больше нуля.".into());
        }
        return Ok((id, None));
    }

    // Steam Community URL: https://steamcommunity.com/sharedfiles/filedetails/?id=123456
    let after_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .ok_or_else(|| {
            "Ожидается числовой ID или ссылка https://steamcommunity.com/...".to_string()
        })?;

    let (authority, rest) = after_scheme
        .split_once('/')
        .ok_or_else(|| "Некорректная ссылка Steam Workshop.".to_string())?;
    let host = authority.split(':').next().unwrap_or("");
    if !host.eq_ignore_ascii_case("steamcommunity.com")
        && !host.eq_ignore_ascii_case("www.steamcommunity.com")
    {
        return Err("Допускаются только ссылки на steamcommunity.com.".into());
    }

    let (_, query) = rest
        .split_once('?')
        .ok_or_else(|| "В ссылке отсутствует параметр ?id=<число>.".to_string())?;

    let mut found_id: Option<u64> = None;
    let mut found_app_id: Option<u64> = None;

    for pair in query.split('&') {
        if let Some(val) = pair.strip_prefix("id=") {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err("Параметр id= в ссылке должен содержать только цифры.".into());
            }
            let id: u64 = val
                .parse()
                .map_err(|_| "Некорректный ID в ссылке (переполнение u64).".to_string())?;
            if id == 0 {
                return Err("ID предмета должен быть больше нуля.".into());
            }
            found_id = Some(id);
        } else if let Some(val) = pair.strip_prefix("appid=") {
            if !val.is_empty() && val.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(app_id) = val.parse::<u64>() {
                    if app_id > 0 {
                        found_app_id = Some(app_id);
                    }
                }
            }
        }
    }

    match found_id {
        Some(id) => Ok((id, found_app_id)),
        None => Err("Не удалось найти параметр id=<число> в ссылке Steam Workshop.".into()),
    }
}

/// Strictly extract a Steam Workshop item ID (`u64` > 0).
pub fn parse_workshop_item_id(input: &str) -> Result<u64, String> {
    parse_workshop_input(input).map(|(id, _)| id)
}

/// Read text from the system clipboard via `arboard`, with a `wl-paste` fallback on Linux.
pub fn read_clipboard_text() -> Option<String> {
    if let Ok(mut cb) = arboard::Clipboard::new() {
        if let Ok(text) = cb.get_text() {
            if !text.is_empty() {
                return Some(text);
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(out) = Command::new("wl-paste").arg("--no-newline").output() {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout).to_string();
                if !text.is_empty() {
                    return Some(text);
                }
            }
        }
        if let Ok(out) = Command::new("xclip")
            .args(["-o", "-selection", "clipboard"])
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout).to_string();
                if !text.is_empty() {
                    return Some(text);
                }
            }
        }
    }
    None
}

/// Strip ANSI escape sequences (e.g. `\x1b[0m`, `\x1b[1;32m`, OSC, `\r`) from terminal output.
pub fn strip_ansi_escapes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for ch in chars.by_ref() {
                        if ('@'..='~').contains(&ch) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    while let Some(ch) = chars.next() {
                        if ch == '\x07' {
                            break;
                        }
                        if ch == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
        } else if c != '\r' {
            out.push(c);
        }
    }
    out
}

fn send_log(tx: &Sender<WorkshopEvent>, ctx: &egui::Context, msg: impl Into<String>) {
    let _ = tx.send(WorkshopEvent::Log(msg.into()));
    ctx.request_repaint();
}

fn validate_tar_archive_paths(tarball: &Path) -> Result<(), String> {
    let out = Command::new("tar")
        .arg("-tzf")
        .arg(tarball)
        .output()
        .map_err(|e| format!("не удалось запустить tar -tzf: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "архив steamcmd повреждён (tar -tzf код {:?})",
            out.status.code()
        ));
    }
    let listing = String::from_utf8_lossy(&out.stdout);
    for line in listing.lines() {
        let entry = line.trim();
        if entry.is_empty() {
            continue;
        }
        if entry.starts_with('/') {
            return Err(format!("небезопасный абсолютный путь в архиве: {entry}"));
        }
        for comp in Path::new(entry).components() {
            if matches!(comp, Component::ParentDir | Component::RootDir | Component::Prefix(_)) {
                return Err(format!("обнаружен path traversal в архиве: {entry}"));
            }
        }
    }
    Ok(())
}

fn install_steamcmd_blocking(
    install_dir: &Path,
    tx: &Sender<WorkshopEvent>,
    ctx: &egui::Context,
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(install_dir)
        .map_err(|e| format!("не удалось создать {}: {e}", install_dir.display()))?;

    let tarball = install_dir.join("steamcmd_linux.tar.gz");
    send_log(tx, ctx, format!("Скачивание {STEAMCMD_LINUX_URL}..."));

    let curl_out = Command::new("curl")
        .arg("-fSL")
        .arg("--proto")
        .arg("=https")
        .arg("-o")
        .arg(&tarball)
        .arg(STEAMCMD_LINUX_URL)
        .output()
        .map_err(|e| format!("не удалось запустить curl: {e}"))?;

    if !curl_out.status.success() {
        let _ = std::fs::remove_file(&tarball);
        let stderr = String::from_utf8_lossy(&curl_out.stderr);
        return Err(format!(
            "curl завершился с ошибкой ({:?}): {}",
            curl_out.status.code(),
            stderr.trim()
        ));
    }

    send_log(tx, ctx, "Проверка содержимого архива...");
    if let Err(err) = validate_tar_archive_paths(&tarball) {
        let _ = std::fs::remove_file(&tarball);
        return Err(err);
    }

    send_log(
        tx,
        ctx,
        format!("Распаковка в {}...", install_dir.display()),
    );
    let tar_out = Command::new("tar")
        .arg("--no-same-owner")
        .arg("-xzf")
        .arg(&tarball)
        .arg("-C")
        .arg(install_dir)
        .output()
        .map_err(|e| format!("не удалось запустить tar: {e}"))?;
    let _ = std::fs::remove_file(&tarball);

    if !tar_out.status.success() {
        let stderr = String::from_utf8_lossy(&tar_out.stderr);
        return Err(format!(
            "ошибка распаковки tar ({:?}): {}",
            tar_out.status.code(),
            stderr.trim()
        ));
    }

    let bin = install_dir.join("steamcmd.sh");
    if !bin.is_file() {
        return Err(format!(
            "файл {} не найден после распаковки",
            bin.display()
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        if let Ok(meta) = std::fs::metadata(&bin) {
            let mut perms = meta.permissions();
            perms.set_mode(perms.mode() | 0o755);
            let _ = std::fs::set_permissions(&bin, perms);
        }
    }

    Ok(bin)
}

fn download_workshop_blocking(
    steamcmd: &Path,
    workshop_dir: &Path,
    app_id: u64,
    item_id: u64,
    tx: &Sender<WorkshopEvent>,
    ctx: &egui::Context,
) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(workshop_dir)
        .map_err(|e| format!("не удалось создать {}: {e}", workshop_dir.display()))?;
    let install_dir = std::fs::canonicalize(workshop_dir)
        .unwrap_or_else(|_| workshop_dir.to_path_buf());

    let mut child = Command::new(steamcmd)
        .arg("+force_install_dir")
        .arg(&install_dir)
        .arg("+login")
        .arg("anonymous")
        .arg("+workshop_download_item")
        .arg(app_id.to_string())
        .arg(item_id.to_string())
        .arg("+quit")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("не удалось запустить steamcmd: {e}"))?;

    let stderr_handle = child.stderr.take().map(|stderr| {
        let tx_err = tx.clone();
        let ctx_err = ctx.clone();
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                let clean = strip_ansi_escapes(&line);
                let trimmed = clean.trim();
                if !trimmed.is_empty() {
                    send_log(&tx_err, &ctx_err, format!("[stderr] {trimmed}"));
                }
            }
        })
    });

    if let Some(stdout) = child.stdout.take() {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            let clean = strip_ansi_escapes(&line);
            let trimmed = clean.trim();
            if !trimmed.is_empty() {
                send_log(tx, ctx, trimmed.to_string());
            }
        }
    }

    if let Some(handle) = stderr_handle {
        let _ = handle.join();
    }

    let status = child
        .wait()
        .map_err(|e| format!("ошибка ожидания steamcmd: {e}"))?;
    if !status.success() {
        return Err(format!(
            "steamcmd завершился с кодом {:?}",
            status.code()
        ));
    }

    let item_dir = workshop_dir
        .join("steamapps")
        .join("workshop")
        .join("content")
        .join(app_id.to_string())
        .join(item_id.to_string());

    if !item_dir.is_dir() {
        return Err(format!(
            "директория загруженного предмета не найдена: {}",
            item_dir.display()
        ));
    }

    send_log(
        tx,
        ctx,
        format!(
            "Поиск анимаций (.gif/.apng/.png/.webp/.mof) в {}...",
            item_dir.display()
        ),
    );
    collect_valid_apngs(&item_dir)
}

/// Recursively collect all valid animated assets (`.gif`, `.apng`, animated `.png`,
/// `.webp`, `.mof`, `.mdaa`) inside `item_dir`, verifying
/// `canonicalize().starts_with(canon_item_dir)` to block symlink path traversal.
pub fn collect_valid_apngs(item_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let canon_root = std::fs::canonicalize(item_dir)
        .map_err(|e| format!("canonicalize({}) failed: {e}", item_dir.display()))?;
    let mut found = Vec::new();
    let mut stack = vec![canon_root.clone()];

    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(canon) = std::fs::canonicalize(&path) else {
                continue;
            };
            if !canon.starts_with(&canon_root) {
                continue;
            }
            if canon.is_dir() {
                stack.push(canon);
            } else if canon.is_file() && is_supported_workshop_asset(&canon) {
                found.push(canon);
            }
        }
    }

    found.sort();
    found.dedup();
    Ok(found)
}

fn is_supported_workshop_asset(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "apng" | "png" => anima_ai::is_animated_apng_file(path),
        "gif" | "webp" | "mof" | "mdaa" => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_workshop_item_id_accepts_digits_and_steam_urls() {
        assert_eq!(parse_workshop_item_id("3123456789"), Ok(3123456789));
        assert_eq!(parse_workshop_item_id("  12345  "), Ok(12345));
        assert_eq!(
            parse_workshop_item_id(
                "https://steamcommunity.com/sharedfiles/filedetails/?id=987654321"
            ),
            Ok(987654321)
        );
        assert_eq!(
            parse_workshop_item_id(
                "http://www.steamcommunity.com/workshop/filedetails/?searchtext=pet&id=424242&b=1"
            ),
            Ok(424242)
        );
        assert_eq!(
            parse_workshop_input(
                "https://steamcommunity.com/sharedfiles/filedetails/?id=987654321&appid=1485560"
            ),
            Ok((987654321, Some(1485560)))
        );
    }

    #[test]
    fn strip_ansi_escapes_removes_sgr_and_osc_sequences() {
        let raw = "\x1b[1mRedirecting stderr to '/tmp/stderr.txt'\x1b[0m\r\n\x1b[32mSuccess!\x1b[0m";
        assert_eq!(
            strip_ansi_escapes(raw),
            "Redirecting stderr to '/tmp/stderr.txt'\nSuccess!"
        );
    }

    #[test]
    fn parse_workshop_item_id_rejects_injection_and_flags() {
        assert!(parse_workshop_item_id("").is_err());
        assert!(parse_workshop_item_id("0").is_err());
        assert!(parse_workshop_item_id("+quit").is_err());
        assert!(parse_workshop_item_id("-dev").is_err());
        assert!(parse_workshop_item_id("12345 +quit").is_err());
        assert!(parse_workshop_item_id("12345;rm -rf /").is_err());
        assert!(parse_workshop_item_id("12345$(whoami)").is_err());
        assert!(parse_workshop_item_id("https://evil.example/?id=12345").is_err());
        assert!(
            parse_workshop_item_id("https://steamcommunity.com/sharedfiles/filedetails/?id=123abc")
                .is_err()
        );
    }

    #[test]
    fn collect_valid_apngs_filters_static_png_and_checks_containment() {
        let dir = std::env::temp_dir().join(format!("anima-workshop-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let nested = dir.join("sub");
        std::fs::create_dir_all(&nested).unwrap();

        let mut anim = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut anim, 2, 2);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_animated(2, 0).unwrap();
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[255, 0, 0, 255].repeat(4)).unwrap();
            writer.write_image_data(&[0, 255, 0, 255].repeat(4)).unwrap();
            writer.finish().unwrap();
        }

        let mut static_png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut static_png, 2, 2);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[255, 0, 0, 255].repeat(4)).unwrap();
            writer.finish().unwrap();
        }

        let apng_file = nested.join("pet.apng");
        let anim_png_file = dir.join("anim.png");
        let static_file = dir.join("static.png");
        let gif_file = nested.join("pet.gif");
        let webp_file = nested.join("pet.webp");
        let mof_file = nested.join("pet.mof");
        std::fs::write(&apng_file, &anim).unwrap();
        std::fs::write(&anim_png_file, &anim).unwrap();
        std::fs::write(&static_file, &static_png).unwrap();
        std::fs::write(&gif_file, b"GIF89a").unwrap();
        std::fs::write(&webp_file, b"RIFF\x00\x00\x00\x00WEBP").unwrap();
        std::fs::write(&mof_file, &anim).unwrap();

        let found = collect_valid_apngs(&dir).expect("collect_valid_apngs should succeed");
        assert_eq!(found.len(), 5);
        assert!(found.contains(&std::fs::canonicalize(&apng_file).unwrap()));
        assert!(found.contains(&std::fs::canonicalize(&anim_png_file).unwrap()));
        assert!(found.contains(&std::fs::canonicalize(&gif_file).unwrap()));
        assert!(found.contains(&std::fs::canonicalize(&webp_file).unwrap()));
        assert!(found.contains(&std::fs::canonicalize(&mof_file).unwrap()));
        assert!(!found.contains(&std::fs::canonicalize(&static_file).unwrap()));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
