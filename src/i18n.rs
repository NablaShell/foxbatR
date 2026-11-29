//! Lightweight EN / RU localization dictionary for `foxbat` (no external crates).

use serde::{Deserialize, Serialize};

/// Supported UI languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    En,
    Ru,
}

impl Default for Lang {
    fn default() -> Self {
        Self::En
    }
}

impl Lang {
    /// Detect initial language from the `LANG` environment variable.
    ///
    /// Returns `Lang::Ru` when `LANG` starts with `ru_` (or equals `ru`),
    /// otherwise `Lang::En`.
    pub fn detect_from_env() -> Self {
        let raw = std::env::var("LANG").unwrap_or_default();
        Self::from_env_str(&raw)
    }

    /// Parse a `LANG` environment value into `Lang`.
    pub fn from_env_str(raw: &str) -> Self {
        let trimmed = raw.trim().to_ascii_lowercase();
        if trimmed.starts_with("ru_") || trimmed == "ru" || trimmed.starts_with("ru.") {
            Self::Ru
        } else {
            Self::En
        }
    }

    /// Toggle between `En` and `Ru`.
    pub const fn toggle(self) -> Self {
        match self {
            Self::En => Self::Ru,
            Self::Ru => Self::En,
        }
    }

    /// Short uppercase language code for the UI header button.
    pub const fn code(self) -> &'static str {
        match self {
            Self::En => "EN",
            Self::Ru => "RU",
        }
    }

    /// Pick between English and Russian string literals.
    #[inline]
    pub const fn pick(self, en: &'static str, ru: &'static str) -> &'static str {
        match self {
            Self::En => en,
            Self::Ru => ru,
        }
    }
}

/// Translation keys for all static UI labels, tooltips, and messages in `foxbat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextKey {
    // Header & status
    LangToggleTooltip,
    OpenPack,
    Folder,
    FolderHover,
    Reload,
    Assets,
    AssetsHover,
    ArchiveOrFile,
    Clear,
    Run,
    Stop,
    Test3s,
    Overlay,
    Audio,
    StatusStopped,
    StatusTriggered,
    StatusDetecting,
    StatusArmed,

    // Tabs
    TabPreview,
    TabScene,
    TabWorkshop,
    TabPack,
    TabAiStudio,
    TabLog,
    TabSystem,

    // Bottom panel & Sidebar
    Activity,
    NewestFirst,
    NoEventsYet,
    NoPackLoaded,
    DropPackHint,
    Regions,
    Tracks,
    TrackOn,
    TrackOff,
    TrackMissing,
    NoAnimTracks,
    PreviewEmptyHint,

    // Scene objects tab
    AddObjectBtn,
    ImportSpriteSheetBtn,
    AddFolderBtn,
    AddCurrentPackBtn,
    EnableAll,
    HideAll,
    SpriteSheetImportTitle,
    ColsLabel,
    RowsLabel,
    TotalFramesLabel,
    SetViaFps,
    DelayMsLabel,
    AddToScene,
    Cancel,
    OverlayDisabledBanner,
    EnableOverlayBtn,
    NoSceneObjectsTitle,
    NoSceneObjectsHint,
    ToggleObjectHover,
    BadgeError,
    BadgeHidden,
    BadgePaused,
    BadgeActive,
    RemoveBtn,
    PlayBtn,
    PauseBtn,
    ScaleSlider,
    SpeedPrefix,
    ResetSpeedHover,
    CenterOnScreenBtn,
    ClickThrough,
    ZOrderLabel,

    // Steam Workshop tab
    WorkshopSubtitle,
    SteamCmdFound,
    SteamCmdNotFound,
    InstallSteamCmdBtn,
    InstallSteamCmdHover,
    CheckAgainBtn,
    WorkshopItemLabel,
    WorkshopItemHint,
    PasteBtn,
    PasteHover,
    ClipboardEmptyErr,
    WorkshopAppIdLabel,
    DownloadAndAddBtn,
    SteamCmdLogLabel,

    // AI Studio tab
    AiSection1Title,
    AiFileLabel,
    ChooseBtn,
    PreviewFrameSlider,
    PreviewFrameHover,
    AiEngineLabel,
    AiCudaFeatureDisabled,
    AiCudaNotDetected,
    AiBirefnetHint,
    AiBirefnetAutoHover,
    AiBirefnetDesc,
    AiWeightsLabel,
    AiBurnAutoHover,
    AiBurnDesc,
    AiGridLabel,
    AiGridFast512,
    AiGridDetailed1024,
    AiBatchLabel,
    AiBatchHover,
    AiVramFree,
    AiUnloadVram,
    AiUnloadVramHover,
    AiSection2Title,
    AiPresetsLabel,
    AiThresholdSlider,
    AiThresholdHover,
    AiFeatherSlider,
    AiFeatherHover,
    AiEdgeShrinkSlider,
    AiEdgeShrinkHover,
    AiDecontaminateCheck,
    AiDecontaminateHover,
    AiTemporalEmaSlider,
    AiTemporalEmaHover,
    AiOutputFormatLabel,
    AiAutoCropCheck,
    AiWebpQualitySlider,
    AiUpdateMaskBtn,
    AiUpdateMaskHover,
    AiApplyAllBtn,
    AiApplyAllHover,
    AiAutoCropOnlyBtn,
    AiAutoCropOnlyHover,
    AiSelectSourceErr,
    AiSection3Title,
    AiPackMdaaLabel,
    AiPackMdaaHint,
    AiOpenBtn,
    AiNewBtn,
    AiUseOpenPackBtn,
    AiInternalPathLabel,
    AiNameLabel,
    AiTrackLabel,
    AiAddNewTrack,
    AiNotEncodedYet,
    AiSaveMdaaReloadBtn,
    AiChromaTitle,
    AiPackTrackLabel,
    AiLoadTrackFrameBtn,
    AiEnableChromaCheck,
    AiKeyColorLabel,
    AiEyedropperBtn,
    AiEyedropperHover,
    AiSimilaritySlider,
    AiSmoothnessSlider,
    AiDespillSlider,
    AiApplyLiveTrackBtn,
    AiSaveChromaMdaaBtn,
    AiZoomOutHover,
    AiZoomInHover,
    AiFitHover,
    AiBgLabel,
    AiBeforeAfterBtn,
    AiBeforeAfterHover,
    AiOriginalCheck,
    AiBeforeOverlay,
    AiPreviewEmptyCanvas,
    AiPreviewControlsHint,

    // Settings / System tab
    SettingsMatchingHeading,
    SettingsOverrideThreshold,
    SettingsMatcherLabel,
    SettingsMatcherPackDefault,
    SettingsMatcherAhash,
    SettingsMatcherEnhanced,
    SettingsMatcherSift,
    SettingsMatcherNote,
    SettingsTimingHeading,
    SettingsOverrideSpeed,
    SettingsOverrideAnimSpeed,
    SettingsCaptureHz,
    SettingsOverlayHeading,
    SettingsShowOverlayWindows,
    SettingsInteractiveOverlay,
    SettingsPowerSave,
    SettingsDrawRegionBoxes,
    SettingsLayerLabel,
    SettingsLayerOverlayDesc,
    SettingsLayerTopDesc,
    SettingsOpacitySlider,
    SettingsAnimScaleSlider,
    SettingsRefreshDisplays,
    SettingsNoDisplays,
    SettingsAudioHeading,
    SettingsEnableSfx,
    SettingsMasterVolume,
    SettingsSaveBtn,
    SettingsResetBtn,
    SettingsCloseOverlaysBtn,
    SettingsRuntimeHeading,
    NoPackLoadedDot,
}

/// Look up a localized string for `lang` and `key`.
pub const fn tr(lang: Lang, key: TextKey) -> &'static str {
    use TextKey::*;
    match (lang, key) {
        // Header & status
        (Lang::En, LangToggleTooltip) => "Switch interface language (EN / RU)",
        (Lang::Ru, LangToggleTooltip) => "Переключить язык интерфейса (EN / RU)",
        (Lang::En, OpenPack) => "Open pack…",
        (Lang::Ru, OpenPack) => "Открыть пак…",
        (Lang::En, Folder) => "Folder…",
        (Lang::Ru, Folder) => "Папка…",
        (Lang::En, FolderHover) => "Load an unpacked pack directory",
        (Lang::Ru, FolderHover) => "Загрузить распакованную папку пака",
        (Lang::En, Reload) => "Reload",
        (Lang::Ru, Reload) => "Перезагрузить",
        (Lang::En, Assets) => "Assets…",
        (Lang::Ru, Assets) => "Ассеты…",
        (Lang::En, AssetsHover) => {
            "Extra archive/folder with assets and sounds the pack cannot find itself"
        }
        (Lang::Ru, AssetsHover) => {
            "Дополнительный архив/папка с ассетами и звуками, если пак не находит их сам"
        }
        (Lang::En, ArchiveOrFile) => "Archive or file…",
        (Lang::Ru, ArchiveOrFile) => "Архив или файл…",
        (Lang::En, Clear) => "Clear",
        (Lang::Ru, Clear) => "Очистить",
        (Lang::En, Run) => "Run",
        (Lang::Ru, Run) => "Запуск",
        (Lang::En, Stop) => "Stop",
        (Lang::Ru, Stop) => "Стоп",
        (Lang::En, Test3s) => "Test 3s",
        (Lang::Ru, Test3s) => "Тест 3с",
        (Lang::En, Overlay) => "Overlay",
        (Lang::Ru, Overlay) => "Оверлей",
        (Lang::En, Audio) => "Audio",
        (Lang::Ru, Audio) => "Звук",
        (Lang::En, StatusStopped) => "STOPPED",
        (Lang::Ru, StatusStopped) => "ОСТАНОВЛЕН",
        (Lang::En, StatusTriggered) => "TRIGGERED",
        (Lang::Ru, StatusTriggered) => "СРАБОТАЛ",
        (Lang::En, StatusDetecting) => "DETECTING",
        (Lang::Ru, StatusDetecting) => "ПОИСК",
        (Lang::En, StatusArmed) => "ARMED",
        (Lang::Ru, StatusArmed) => "ОЖИДАНИЕ",

        // Tabs
        (Lang::En, TabPreview) => "Preview",
        (Lang::Ru, TabPreview) => "Предпросмотр",
        (Lang::En, TabScene) => "Scene",
        (Lang::Ru, TabScene) => "Сцена",
        (Lang::En, TabWorkshop) => "Steam Workshop",
        (Lang::Ru, TabWorkshop) => "Steam Workshop",
        (Lang::En, TabPack) => "Pack",
        (Lang::Ru, TabPack) => "Пак",
        (Lang::En, TabAiStudio) => "AI Studio",
        (Lang::Ru, TabAiStudio) => "Студия ИИ",
        (Lang::En, TabLog) => "Log",
        (Lang::Ru, TabLog) => "Лог",
        (Lang::En, TabSystem) => "System",
        (Lang::Ru, TabSystem) => "Система",

        // Bottom panel & Sidebar
        (Lang::En, Activity) => "Activity",
        (Lang::Ru, Activity) => "События",
        (Lang::En, NewestFirst) => "· newest first",
        (Lang::Ru, NewestFirst) => "· сначала новые",
        (Lang::En, NoEventsYet) => "No events yet.",
        (Lang::Ru, NoEventsYet) => "Событий пока нет.",
        (Lang::En, NoPackLoaded) => "No pack loaded",
        (Lang::Ru, NoPackLoaded) => "Пак не загружен",
        (Lang::En, DropPackHint) => {
            "Open a .mdaa/.zip pack or a pack folder, or drop one onto the window."
        }
        (Lang::Ru, DropPackHint) => {
            "Откройте .mdaa/.zip пак или папку, либо перетащите файл в окно."
        }
        (Lang::En, Regions) => "Regions",
        (Lang::Ru, Regions) => "Регионы",
        (Lang::En, Tracks) => "Tracks",
        (Lang::Ru, Tracks) => "Треки",
        (Lang::En, TrackOn) => "on",
        (Lang::Ru, TrackOn) => "вкл",
        (Lang::En, TrackOff) => "off",
        (Lang::Ru, TrackOff) => "выкл",
        (Lang::En, TrackMissing) => "missing",
        (Lang::Ru, TrackMissing) => "нет",
        (Lang::En, NoAnimTracks) => "No animation tracks.",
        (Lang::Ru, NoAnimTracks) => "Нет анимационных треков.",
        (Lang::En, PreviewEmptyHint) => "Open a pack (.mdaa, .zip or folder) to preview it",
        (Lang::Ru, PreviewEmptyHint) => {
            "Откройте пак (.mdaa, .zip или папку) для предпросмотра"
        }

        // Scene objects tab
        (Lang::En, AddObjectBtn) => "+ Add object (.mdaa / .zip / .gif / .apng / .webp / .mof)…",
        (Lang::Ru, AddObjectBtn) => {
            "+ Добавить объект (.mdaa / .zip / .gif / .apng / .webp / .mof)…"
        }
        (Lang::En, ImportSpriteSheetBtn) => "+ Import sprite sheet…",
        (Lang::Ru, ImportSpriteSheetBtn) => "+ Импорт спрайт-листа…",
        (Lang::En, AddFolderBtn) => "+ Add folder…",
        (Lang::Ru, AddFolderBtn) => "+ Добавить папку…",
        (Lang::En, AddCurrentPackBtn) => "+ Add current pack",
        (Lang::Ru, AddCurrentPackBtn) => "+ Добавить текущий пак",
        (Lang::En, EnableAll) => "Enable all",
        (Lang::Ru, EnableAll) => "Включить все",
        (Lang::En, HideAll) => "Hide all",
        (Lang::Ru, HideAll) => "Скрыть все",
        (Lang::En, SpriteSheetImportTitle) => "Import sprite sheet",
        (Lang::Ru, SpriteSheetImportTitle) => "Импорт спрайт-листа",
        (Lang::En, ColsLabel) => "Cols:",
        (Lang::Ru, ColsLabel) => "Колонки (Cols):",
        (Lang::En, RowsLabel) => "Rows:",
        (Lang::Ru, RowsLabel) => "Строки (Rows):",
        (Lang::En, TotalFramesLabel) => "Total frames:",
        (Lang::Ru, TotalFramesLabel) => "Всего кадров:",
        (Lang::En, SetViaFps) => "Set via FPS",
        (Lang::Ru, SetViaFps) => "Задать через FPS",
        (Lang::En, DelayMsLabel) => "Delay (ms):",
        (Lang::Ru, DelayMsLabel) => "Задержка (мс):",
        (Lang::En, AddToScene) => "Add to scene",
        (Lang::Ru, AddToScene) => "Добавить на сцену",
        (Lang::En, Cancel) => "Cancel",
        (Lang::Ru, Cancel) => "Отмена",
        (Lang::En, OverlayDisabledBanner) => {
            "Global overlay display is off — enabled objects are hidden."
        }
        (Lang::Ru, OverlayDisabledBanner) => {
            "Глобальный показ оверлея выключен — включённые объекты скрыты."
        }
        (Lang::En, EnableOverlayBtn) => "Enable overlay",
        (Lang::Ru, EnableOverlayBtn) => "Включить оверлей",
        (Lang::En, NoSceneObjectsTitle) => "No objects on scene yet.",
        (Lang::Ru, NoSceneObjectsTitle) => "На сцене пока нет объектов.",
        (Lang::En, NoSceneObjectsHint) => {
            "Click \"+ Add object\" above, drag & drop .apng/.mdaa, or open via \"Open pack…\"."
        }
        (Lang::Ru, NoSceneObjectsHint) => {
            "Нажмите «+ Добавить объект» выше, перетащите .apng/.mdaa или откройте через «Открыть пак…»."
        }
        (Lang::En, ToggleObjectHover) => "Toggle object on screen",
        (Lang::Ru, ToggleObjectHover) => "Вкл/Выкл объект на экране",
        (Lang::En, BadgeError) => "ERROR",
        (Lang::Ru, BadgeError) => "ОШИБКА",
        (Lang::En, BadgeHidden) => "HIDDEN",
        (Lang::Ru, BadgeHidden) => "СКРЫТ",
        (Lang::En, BadgePaused) => "PAUSED",
        (Lang::Ru, BadgePaused) => "ПАУЗА",
        (Lang::En, BadgeActive) => "ACTIVE",
        (Lang::Ru, BadgeActive) => "АКТИВЕН",
        (Lang::En, RemoveBtn) => "Remove",
        (Lang::Ru, RemoveBtn) => "Удалить",
        (Lang::En, PlayBtn) => "▶ Play",
        (Lang::Ru, PlayBtn) => "▶ Плей",
        (Lang::En, PauseBtn) => "⏸ Pause",
        (Lang::Ru, PauseBtn) => "⏸ Пауза",
        (Lang::En, ScaleSlider) => "Scale",
        (Lang::Ru, ScaleSlider) => "Масштаб",
        (Lang::En, SpeedPrefix) => "Speed: ",
        (Lang::Ru, SpeedPrefix) => "Скорость: ",
        (Lang::En, ResetSpeedHover) => "Reset speed to 1.0x",
        (Lang::Ru, ResetSpeedHover) => "Сбросить скорость на 1.0x",
        (Lang::En, CenterOnScreenBtn) => "Center on screen",
        (Lang::Ru, CenterOnScreenBtn) => "В центр экрана",
        (Lang::En, ClickThrough) => "Click-through",
        (Lang::Ru, ClickThrough) => "Пропуск кликов (Click-through)",
        (Lang::En, ZOrderLabel) => "Z-order:",
        (Lang::Ru, ZOrderLabel) => "Z-order:",

        // Steam Workshop tab
        (Lang::En, WorkshopSubtitle) => {
            "Download Steam Workshop items via steamcmd and automatically spawn animated .apng / .png onto the screen."
        }
        (Lang::Ru, WorkshopSubtitle) => {
            "Загрузка предметов Steam Workshop через steamcmd и автоматическое добавление анимированных .apng / .png на экран."
        }
        (Lang::En, SteamCmdFound) => "FOUND",
        (Lang::Ru, SteamCmdFound) => "НАЙДЕН",
        (Lang::En, SteamCmdNotFound) => "NOT FOUND",
        (Lang::Ru, SteamCmdNotFound) => "НЕ НАЙДЕН",
        (Lang::En, InstallSteamCmdBtn) => "Install SteamCMD locally",
        (Lang::Ru, InstallSteamCmdBtn) => "Установить SteamCMD локально",
        (Lang::En, InstallSteamCmdHover) => {
            "Download official SteamCMD from akamaihd.net to ~/.local/share/foxbat/steamcmd/"
        }
        (Lang::Ru, InstallSteamCmdHover) => {
            "Скачать официальный SteamCMD с akamaihd.net в ~/.local/share/foxbat/steamcmd/"
        }
        (Lang::En, CheckAgainBtn) => "Check again",
        (Lang::Ru, CheckAgainBtn) => "Проверить снова",
        (Lang::En, WorkshopItemLabel) => "Item URL or ID:",
        (Lang::Ru, WorkshopItemLabel) => "Ссылка или ID предмета:",
        (Lang::En, WorkshopItemHint) => {
            "https://steamcommunity.com/sharedfiles/filedetails/?id=... or 123456789"
        }
        (Lang::Ru, WorkshopItemHint) => {
            "https://steamcommunity.com/sharedfiles/filedetails/?id=... или 123456789"
        }
        (Lang::En, PasteBtn) => "Paste",
        (Lang::Ru, PasteBtn) => "Вставить",
        (Lang::En, PasteHover) => "Paste from clipboard and extract ID",
        (Lang::Ru, PasteHover) => "Вставить из буфера обмена и извлечь ID",
        (Lang::En, ClipboardEmptyErr) => "Clipboard is empty or unavailable.",
        (Lang::Ru, ClipboardEmptyErr) => "Буфер обмена пуст или недоступен.",
        (Lang::En, WorkshopAppIdLabel) => "Steam App ID:",
        (Lang::Ru, WorkshopAppIdLabel) => "Steam App ID:",
        (Lang::En, DownloadAndAddBtn) => "Download & Add",
        (Lang::Ru, DownloadAndAddBtn) => "Скачать и добавить",
        (Lang::En, SteamCmdLogLabel) => "SteamCMD Log:",
        (Lang::Ru, SteamCmdLogLabel) => "Лог SteamCMD:",

        // AI Studio tab
        (Lang::En, AiSection1Title) => "1. Media File & AI Engine (Pure Rust GPU)",
        (Lang::Ru, AiSection1Title) => "1. Медиафайл и ИИ-движок (Pure Rust GPU)",
        (Lang::En, AiFileLabel) => "File:",
        (Lang::Ru, AiFileLabel) => "Файл:",
        (Lang::En, ChooseBtn) => "Browse…",
        (Lang::Ru, ChooseBtn) => "Выбрать…",
        (Lang::En, PreviewFrameSlider) => "Preview frame",
        (Lang::Ru, PreviewFrameSlider) => "Кадр предпросмотра",
        (Lang::En, PreviewFrameHover) => {
            "Pick a single frame for instant live post-processing preview without running the whole video"
        }
        (Lang::Ru, PreviewFrameHover) => {
            "Выбор одного кадра для быстрого live-превью постобработки без прогона всего видео"
        }
        (Lang::En, AiEngineLabel) => "Engine:",
        (Lang::Ru, AiEngineLabel) => "Движок:",
        (Lang::En, AiCudaFeatureDisabled) => {
            "birefnet-cuda feature was disabled at build time; use ISNet-Anime (WGPU)"
        }
        (Lang::Ru, AiCudaFeatureDisabled) => {
            "Фича birefnet-cuda отключена при сборке; используйте ISNet-Anime (WGPU)"
        }
        (Lang::En, AiCudaNotDetected) => {
            "NVIDIA CUDA GPU not detected — switch to ISNet-Anime (WGPU — Universal)"
        }
        (Lang::Ru, AiCudaNotDetected) => {
            "NVIDIA CUDA GPU не обнаружена — переключитесь на ISNet-Anime (WGPU — Universal)"
        }
        (Lang::En, AiBirefnetHint) => "weights_fp16.bin / folder with graph_plan.json",
        (Lang::Ru, AiBirefnetHint) => "weights_fp16.bin / папка с graph_plan.json",
        (Lang::En, AiBirefnetAutoHover) => "Auto-detect graph_plan.json + weights_fp16.bin",
        (Lang::Ru, AiBirefnetAutoHover) => "Найти graph_plan.json + weights_fp16.bin автоматически",
        (Lang::En, AiBirefnetDesc) => {
            "BiRefNet-ToonOut FP16 1024×1024 (Static Arena ~1.95 GB VRAM, Lazy Load, 60s auto-unload)"
        }
        (Lang::Ru, AiBirefnetDesc) => {
            "BiRefNet-ToonOut FP16 1024×1024 (Static Arena ~1.95 GB VRAM, Lazy Load, автовыгрузка 60с)"
        }
        (Lang::En, AiWeightsLabel) => "Weights (.bpk):",
        (Lang::Ru, AiWeightsLabel) => "Веса (.bpk):",
        (Lang::En, AiBurnAutoHover) => "Auto-detect isnet-anime_1024.bpk",
        (Lang::Ru, AiBurnAutoHover) => "Найти isnet-anime_1024.bpk автоматически",
        (Lang::En, AiBurnDesc) => {
            "ISNet-Anime model built into Rust via Burn FP16 (universal WGPU fallback)"
        }
        (Lang::Ru, AiBurnDesc) => {
            "Модель ISNet-Anime встроена в Rust-код через Burn FP16 (универсальный WGPU фоллбэк)"
        }
        (Lang::En, AiGridLabel) => "Resolution:",
        (Lang::Ru, AiGridLabel) => "Сетка:",
        (Lang::En, AiGridFast512) => "512×512 (Fast — video/GIF)",
        (Lang::Ru, AiGridFast512) => "512×512 (Быстро — видео/GIF)",
        (Lang::En, AiGridDetailed1024) => "1024×1024 (Detailed — static)",
        (Lang::Ru, AiGridDetailed1024) => "1024×1024 (Детально — статика)",
        (Lang::En, AiBatchLabel) => "Batch (video/GIF):",
        (Lang::Ru, AiBatchLabel) => "Батч (видео/GIF):",
        (Lang::En, AiBatchHover) => {
            "Frames per GPU forward() pass (4–8 saturates GTX 1660 SUPER)"
        }
        (Lang::Ru, AiBatchHover) => {
            "Сколько кадров прогонять за один forward() на GPU (4–8 загружают GTX 1660 SUPER)"
        }
        (Lang::En, AiVramFree) => "VRAM: Free 0 MB",
        (Lang::Ru, AiVramFree) => "VRAM: Свободно 0 MB",
        (Lang::En, AiUnloadVram) => "Unload VRAM",
        (Lang::Ru, AiUnloadVram) => "Выгрузить VRAM",
        (Lang::En, AiUnloadVramHover) => "Force-release GPU video memory right now",
        (Lang::Ru, AiUnloadVramHover) => "Принудительно освободить видеопамять прямо сейчас",
        (Lang::En, AiSection2Title) => "2. Edge Post-Processing (Live without neural net)",
        (Lang::Ru, AiSection2Title) => "2. Постобработка краёв (Live без нейросети)",
        (Lang::En, AiPresetsLabel) => "Presets:",
        (Lang::Ru, AiPresetsLabel) => "Пресеты:",
        (Lang::En, AiThresholdSlider) => "Matting Threshold",
        (Lang::Ru, AiThresholdSlider) => "Порог вырезания (Threshold)",
        (Lang::En, AiThresholdHover) => {
            "Center threshold separating character from background. Lower keeps more detail, higher cuts harder."
        }
        (Lang::Ru, AiThresholdHover) => {
            "Центр порога отделения персонажа от фона. Ниже — оставляет больше деталей, выше — режет жёстче."
        }
        (Lang::En, AiFeatherSlider) => "Edge Softness (Feather)",
        (Lang::Ru, AiFeatherSlider) => "Мягкость края (Feather)",
        (Lang::En, AiFeatherHover) => {
            "Smooth transition width: low = threshold − feather/2, high = threshold + feather/2."
        }
        (Lang::Ru, AiFeatherHover) => {
            "Ширина плавного перехода: low = threshold − feather/2, high = threshold + feather/2."
        }
        (Lang::En, AiEdgeShrinkSlider) => "Edge Shrink (Remove halo), px",
        (Lang::Ru, AiEdgeShrinkSlider) => "Сжатие края (Убрать ореол), px",
        (Lang::En, AiEdgeShrinkHover) => {
            "Sub-pixel contour shrink via Gaussian blur before smoothstep: removes background halo without eating hair."
        }
        (Lang::Ru, AiEdgeShrinkHover) => {
            "Дробное сжатие контура через Gaussian blur и сдвиг порога до smoothstep: убирает контур фона без «съедания» волос."
        }
        (Lang::En, AiDecontaminateCheck) => "Color Decontamination",
        (Lang::Ru, AiDecontaminateCheck) => "Очистка цвета краёв (Color Decontamination)",
        (Lang::En, AiDecontaminateHover) => {
            "On semi-transparent edges (0.05 < alpha < 0.95), replaces old background color with nearby solid foreground color."
        }
        (Lang::Ru, AiDecontaminateHover) => {
            "На полупрозрачном крае (0.05 < alpha < 0.95) заменяет цвет старого фона цветом соседнего плотного участка персонажа."
        }
        (Lang::En, AiTemporalEmaSlider) => "Temporal Smoothing (EMA)",
        (Lang::Ru, AiTemporalEmaSlider) => "Временное сглаживание (Temporal EMA)",
        (Lang::En, AiTemporalEmaHover) => {
            "Exponential mask smoothing across adjacent animation frames (0 = off, 0.35 = removes edge flicker)."
        }
        (Lang::Ru, AiTemporalEmaHover) => {
            "Экспоненциальное сглаживание маски между соседними кадрами анимации (0 = выкл., 0.35 = убирает мерцание краёв)."
        }
        (Lang::En, AiOutputFormatLabel) => "Output format:",
        (Lang::Ru, AiOutputFormatLabel) => "Формат вывода:",
        (Lang::En, AiAutoCropCheck) => "Uniform Auto-Crop transparent margins across all frames",
        (Lang::Ru, AiAutoCropCheck) => "Единый Auto-Crop прозрачных полей по всем кадрам",
        (Lang::En, AiWebpQualitySlider) => "WebP Quality",
        (Lang::Ru, AiWebpQualitySlider) => "Качество WebP",
        (Lang::En, AiUpdateMaskBtn) => "Update Mask (1 frame)",
        (Lang::Ru, AiUpdateMaskBtn) => "Обновить маску (1 кадр)",
        (Lang::En, AiUpdateMaskHover) => {
            "Run only the current preview frame through the selected AI engine"
        }
        (Lang::Ru, AiUpdateMaskHover) => {
            "Прогнать только текущий кадр предпросмотра через выбранный ИИ-движок"
        }
        (Lang::En, AiApplyAllBtn) => "Apply to Full Animation",
        (Lang::Ru, AiApplyAllBtn) => "Применить ко всей анимации",
        (Lang::En, AiApplyAllHover) => {
            "Run full streaming render of all frames with current settings"
        }
        (Lang::Ru, AiApplyAllHover) => {
            "Запустить полный потоковый рендер всех кадров с выбранными настройками"
        }
        (Lang::En, AiAutoCropOnlyBtn) => "Auto-Crop Only",
        (Lang::Ru, AiAutoCropOnlyBtn) => "Auto-Crop Only",
        (Lang::En, AiAutoCropOnlyHover) => {
            "Crop already-transparent video/GIF/APNG/WebP without running AI"
        }
        (Lang::Ru, AiAutoCropOnlyHover) => {
            "Обрезать уже прозрачное видео/GIF/APNG/WebP без нейросети"
        }
        (Lang::En, AiSelectSourceErr) => "Select a source media file first",
        (Lang::Ru, AiSelectSourceErr) => "Сначала выберите исходный медиафайл",
        (Lang::En, AiSection3Title) => "3. Save Result to .mdaa",
        (Lang::Ru, AiSection3Title) => "3. Сохранение результата в .mdaa",
        (Lang::En, AiPackMdaaLabel) => "Pack (.mdaa):",
        (Lang::Ru, AiPackMdaaLabel) => "Пак (.mdaa):",
        (Lang::En, AiPackMdaaHint) => "Path to existing or new .mdaa / folder",
        (Lang::Ru, AiPackMdaaHint) => "Путь к существующему или новому .mdaa / папке",
        (Lang::En, AiOpenBtn) => "Open…",
        (Lang::Ru, AiOpenBtn) => "Открыть…",
        (Lang::En, AiNewBtn) => "New…",
        (Lang::Ru, AiNewBtn) => "Новый…",
        (Lang::En, AiUseOpenPackBtn) => "Use open pack",
        (Lang::Ru, AiUseOpenPackBtn) => "Использовать открытый пак",
        (Lang::En, AiInternalPathLabel) => "Internal path:",
        (Lang::Ru, AiInternalPathLabel) => "Путь внутри:",
        (Lang::En, AiNameLabel) => "Name:",
        (Lang::Ru, AiNameLabel) => "Имя:",
        (Lang::En, AiTrackLabel) => "Track:",
        (Lang::Ru, AiTrackLabel) => "Трек:",
        (Lang::En, AiAddNewTrack) => "Add new track",
        (Lang::Ru, AiAddNewTrack) => "Добавить новый трек",
        (Lang::En, AiNotEncodedYet) => "Full animation has not been encoded yet",
        (Lang::Ru, AiNotEncodedYet) => "Полная анимация ещё не собрана",
        (Lang::En, AiSaveMdaaReloadBtn) => "Save to .mdaa & Reload",
        (Lang::Ru, AiSaveMdaaReloadBtn) => "Сохранить в .mdaa и перезагрузить",
        (Lang::En, AiChromaTitle) => "Real-Time GPU Chroma Key & Live Preview",
        (Lang::Ru, AiChromaTitle) => "Real-Time GPU Chroma Key & Live Preview",
        (Lang::En, AiPackTrackLabel) => "Pack track:",
        (Lang::Ru, AiPackTrackLabel) => "Трек пака:",
        (Lang::En, AiLoadTrackFrameBtn) => "Load track frame",
        (Lang::Ru, AiLoadTrackFrameBtn) => "Загрузить кадр трека",
        (Lang::En, AiEnableChromaCheck) => "Enable Chroma Key",
        (Lang::Ru, AiEnableChromaCheck) => "Включить Chroma Key",
        (Lang::En, AiKeyColorLabel) => "Key color:",
        (Lang::Ru, AiKeyColorLabel) => "Цвет ключа:",
        (Lang::En, AiEyedropperBtn) => "Eyedropper",
        (Lang::Ru, AiEyedropperBtn) => "Пипетка",
        (Lang::En, AiEyedropperHover) => "Click on the image below to pick the chroma key color",
        (Lang::Ru, AiEyedropperHover) => "Клик по изображению ниже выбирает цвет хромакея",
        (Lang::En, AiSimilaritySlider) => "Similarity",
        (Lang::Ru, AiSimilaritySlider) => "Сходство (Similarity)",
        (Lang::En, AiSmoothnessSlider) => "Smoothness",
        (Lang::Ru, AiSmoothnessSlider) => "Плавность (Smoothness)",
        (Lang::En, AiDespillSlider) => "Despill",
        (Lang::Ru, AiDespillSlider) => "Подавление рефлекса (Despill)",
        (Lang::En, AiApplyLiveTrackBtn) => "Apply Live to Track",
        (Lang::Ru, AiApplyLiveTrackBtn) => "Применить к треку",
        (Lang::En, AiSaveChromaMdaaBtn) => "Save Chroma Key to .mdaa",
        (Lang::Ru, AiSaveChromaMdaaBtn) => "Сохранить Chroma Key в .mdaa",
        (Lang::En, AiZoomOutHover) => "Zoom out",
        (Lang::Ru, AiZoomOutHover) => "Уменьшить масштаб",
        (Lang::En, AiZoomInHover) => "Zoom in",
        (Lang::Ru, AiZoomInHover) => "Увеличить масштаб",
        (Lang::En, AiFitHover) => "Reset zoom and pan",
        (Lang::Ru, AiFitHover) => "Сбросить масштаб и позицию",
        (Lang::En, AiBgLabel) => "Bg:",
        (Lang::Ru, AiBgLabel) => "Фон:",
        (Lang::En, AiBeforeAfterBtn) => "Before / After",
        (Lang::Ru, AiBeforeAfterBtn) => "До / После",
        (Lang::En, AiBeforeAfterHover) => "Hold button to view the original unprocessed frame",
        (Lang::Ru, AiBeforeAfterHover) => {
            "Удерживайте кнопку, чтобы увидеть оригинальный необработанный кадр"
        }
        (Lang::En, AiOriginalCheck) => "Original",
        (Lang::Ru, AiOriginalCheck) => "Оригинал",
        (Lang::En, AiBeforeOverlay) => "BEFORE (ORIGINAL)",
        (Lang::Ru, AiBeforeOverlay) => "ДО (ОРИГИНАЛ)",
        (Lang::En, AiPreviewEmptyCanvas) => {
            "Select a media file or load a track frame to preview"
        }
        (Lang::Ru, AiPreviewEmptyCanvas) => {
            "Выберите медиафайл или загрузите кадр трека для превью"
        }
        (Lang::En, AiPreviewControlsHint) => {
            "Wheel: zoom · Drag / MMB / RMB: pan · Double-click / Fit: reset"
        }
        (Lang::Ru, AiPreviewControlsHint) => {
            "Колесо: зум · Перетаскивание / СКМ / ПКМ: сдвиг · Двойной клик / Fit: сброс"
        }

        // Settings / System tab
        (Lang::En, SettingsMatchingHeading) => "Matching",
        (Lang::Ru, SettingsMatchingHeading) => "Распознавание",
        (Lang::En, SettingsOverrideThreshold) => "Override threshold",
        (Lang::Ru, SettingsOverrideThreshold) => "Переопределить порог",
        (Lang::En, SettingsMatcherLabel) => "Matcher",
        (Lang::Ru, SettingsMatcherLabel) => "Матчер",
        (Lang::En, SettingsMatcherPackDefault) => "Pack default",
        (Lang::Ru, SettingsMatcherPackDefault) => "По умолчанию из пака",
        (Lang::En, SettingsMatcherAhash) => "aHash (runtime-compatible)",
        (Lang::Ru, SettingsMatcherAhash) => "aHash (совместимый)",
        (Lang::En, SettingsMatcherEnhanced) => "aHash + NCC (robust)",
        (Lang::Ru, SettingsMatcherEnhanced) => "aHash + NCC (точный)",
        (Lang::En, SettingsMatcherSift) => "aHash + NCC (SIFT-like)",
        (Lang::Ru, SettingsMatcherSift) => "aHash + NCC (SIFT-подобный)",
        (Lang::En, SettingsMatcherNote) => {
            "The reference runtime maps ORB_HASH to aHash-only. Enhanced adds zero-mean cross-correlation for HUDs and text."
        }
        (Lang::Ru, SettingsMatcherNote) => {
            "Эталонный раннер использует только aHash для ORB_HASH. Enhanced добавляет нормализованную кросс-корреляцию для HUD и текста."
        }
        (Lang::En, SettingsTimingHeading) => "Timing",
        (Lang::Ru, SettingsTimingHeading) => "Тайминги",
        (Lang::En, SettingsOverrideSpeed) => "Override speed",
        (Lang::Ru, SettingsOverrideSpeed) => "Переопределить скорость",
        (Lang::En, SettingsOverrideAnimSpeed) => "Override animation speed",
        (Lang::Ru, SettingsOverrideAnimSpeed) => "Переопределить скорость анимации",
        (Lang::En, SettingsCaptureHz) => "capture rate (Hz)",
        (Lang::Ru, SettingsCaptureHz) => "частота захвата (Hz)",
        (Lang::En, SettingsOverlayHeading) => "Overlay",
        (Lang::Ru, SettingsOverlayHeading) => "Оверлей",
        (Lang::En, SettingsShowOverlayWindows) => "Show overlay windows",
        (Lang::Ru, SettingsShowOverlayWindows) => "Показывать окна оверлея",
        (Lang::En, SettingsInteractiveOverlay) => {
            "Interactive sprite input (hover / click / drag)"
        }
        (Lang::Ru, SettingsInteractiveOverlay) => {
            "Интерактивные спрайты (наведение / клик / перетаскивание)"
        }
        (Lang::En, SettingsPowerSave) => "Power-save scheduling when static / occluded",
        (Lang::Ru, SettingsPowerSave) => {
            "Энергосбережение при статичной картинке / перекрытии"
        }
        (Lang::En, SettingsDrawRegionBoxes) => "Draw capture regions on overlay",
        (Lang::Ru, SettingsDrawRegionBoxes) => "Рисовать рамки регионов на оверлее",
        (Lang::En, SettingsLayerLabel) => "Layer",
        (Lang::Ru, SettingsLayerLabel) => "Слой",
        (Lang::En, SettingsLayerOverlayDesc) => "Overlay (above fullscreen)",
        (Lang::Ru, SettingsLayerOverlayDesc) => "Overlay (поверх полноэкранных)",
        (Lang::En, SettingsLayerTopDesc) => "Top (below fullscreen)",
        (Lang::Ru, SettingsLayerTopDesc) => "Top (под полноэкранными)",
        (Lang::En, SettingsOpacitySlider) => "opacity",
        (Lang::Ru, SettingsOpacitySlider) => "прозрачность",
        (Lang::En, SettingsAnimScaleSlider) => "animation scale",
        (Lang::Ru, SettingsAnimScaleSlider) => "масштаб анимации",
        (Lang::En, SettingsRefreshDisplays) => "Refresh displays",
        (Lang::Ru, SettingsRefreshDisplays) => "Обновить дисплеи",
        (Lang::En, SettingsNoDisplays) => "no displays detected",
        (Lang::Ru, SettingsNoDisplays) => "дисплеи не обнаружены",
        (Lang::En, SettingsAudioHeading) => "Audio",
        (Lang::Ru, SettingsAudioHeading) => "Звук",
        (Lang::En, SettingsEnableSfx) => "Enable sound effects",
        (Lang::Ru, SettingsEnableSfx) => "Включить звуковые эффекты",
        (Lang::En, SettingsMasterVolume) => "master volume",
        (Lang::Ru, SettingsMasterVolume) => "общая громкость",
        (Lang::En, SettingsSaveBtn) => "Save settings",
        (Lang::Ru, SettingsSaveBtn) => "Сохранить настройки",
        (Lang::En, SettingsResetBtn) => "Reset to defaults",
        (Lang::Ru, SettingsResetBtn) => "Сбросить настройки",
        (Lang::En, SettingsCloseOverlaysBtn) => "Close overlays",
        (Lang::Ru, SettingsCloseOverlaysBtn) => "Закрыть оверлеи",
        (Lang::En, SettingsRuntimeHeading) => "Runtime",
        (Lang::Ru, SettingsRuntimeHeading) => "Среда выполнения",
        (Lang::En, NoPackLoadedDot) => "No pack loaded.",
        (Lang::Ru, NoPackLoadedDot) => "Пак не загружен.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_russian_from_lang_env() {
        assert_eq!(Lang::from_env_str("ru_RU.UTF-8"), Lang::Ru);
        assert_eq!(Lang::from_env_str("ru_UA.utf8"), Lang::Ru);
        assert_eq!(Lang::from_env_str("ru"), Lang::Ru);
        assert_eq!(Lang::from_env_str("en_US.UTF-8"), Lang::En);
        assert_eq!(Lang::from_env_str("C.UTF-8"), Lang::En);
        assert_eq!(Lang::from_env_str(""), Lang::En);
    }

    #[test]
    fn toggle_switches_between_en_and_ru() {
        assert_eq!(Lang::En.toggle(), Lang::Ru);
        assert_eq!(Lang::Ru.toggle(), Lang::En);
        assert_eq!(Lang::En.code(), "EN");
        assert_eq!(Lang::Ru.code(), "RU");
    }

    #[test]
    fn dictionary_returns_non_empty_strings() {
        assert_eq!(tr(Lang::En, TextKey::TabScene), "Scene");
        assert_eq!(tr(Lang::Ru, TextKey::TabScene), "Сцена");
        assert_eq!(tr(Lang::En, TextKey::TabAiStudio), "AI Studio");
        assert_eq!(tr(Lang::Ru, TextKey::TabAiStudio), "Студия ИИ");
        assert_eq!(tr(Lang::En, TextKey::TabSystem), "System");
        assert_eq!(tr(Lang::Ru, TextKey::TabSystem), "Система");
        assert_eq!(tr(Lang::En, TextKey::AiUnloadVram), "Unload VRAM");
        assert_eq!(tr(Lang::Ru, TextKey::AiUnloadVram), "Выгрузить VRAM");
    }
}
