//! Dark and Light visual themes for Nyxia.
//!
//! Provides [`ThemeId`] presets (4 Dark, 4 Light) and [`ThemePalette`] tokens so
//! every panel, card, badge, input, and monogram adapts cleanly across themes.

use egui::{
    Color32, CornerRadius, FontId, Frame, Margin, NumExt as _, Painter, Pos2, Rect, RichText,
    Stroke, TextStyle, Vec2, Visuals,
};
use serde::{Deserialize, Serialize};

/// Selectable Dark and Light color presets persisted in `nyxia-config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ThemeId {
    #[default]
    EmeraldDark,
    BlueDark,
    AmberDark,
    MonoDark,
    EmeraldLight,
    BlueLight,
    WarmLight,
    HighContrastLight,
}

impl ThemeId {
    /// All built-in Dark and Light theme presets in display order.
    pub const ALL: [Self; 8] = [
        Self::EmeraldDark,
        Self::BlueDark,
        Self::AmberDark,
        Self::MonoDark,
        Self::EmeraldLight,
        Self::BlueLight,
        Self::WarmLight,
        Self::HighContrastLight,
    ];

    /// Human-readable display label for Settings and quick theme toggles.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::EmeraldDark => "Nyxia Emerald · Dark",
            Self::BlueDark => "Slate Blue · Dark",
            Self::AmberDark => "Amber · Dark",
            Self::MonoDark => "Graphite · Dark",
            Self::EmeraldLight => "Nyxia Emerald · Light",
            Self::BlueLight => "Slate Blue · Light",
            Self::WarmLight => "Warm Paper · Light",
            Self::HighContrastLight => "High Contrast · Light",
        }
    }

    /// Return `true` for Dark themes and `false` for Light themes.
    #[must_use]
    pub const fn is_dark(self) -> bool {
        matches!(
            self,
            Self::EmeraldDark | Self::BlueDark | Self::AmberDark | Self::MonoDark
        )
    }

    /// Paired Light/Dark counterpart used by the sidebar quick toggle.
    #[must_use]
    pub const fn toggled_dark_light(self) -> Self {
        match self {
            Self::EmeraldDark => Self::EmeraldLight,
            Self::BlueDark => Self::BlueLight,
            Self::AmberDark => Self::WarmLight,
            Self::MonoDark => Self::HighContrastLight,
            Self::EmeraldLight => Self::EmeraldDark,
            Self::BlueLight => Self::BlueDark,
            Self::WarmLight => Self::AmberDark,
            Self::HighContrastLight => Self::MonoDark,
        }
    }

    /// Resolve full [`ThemePalette`] colors for this preset.
    #[must_use]
    pub const fn palette(self) -> ThemePalette {
        match self {
            Self::EmeraldDark => ThemePalette {
                source_theme: Self::EmeraldDark,
                bg_canvas: Color32::from_rgb(17, 19, 22),
                bg_sidebar: Color32::from_rgb(22, 25, 29),
                bg_card: Color32::from_rgb(27, 31, 37),
                bg_card_elevated: Color32::from_rgb(34, 39, 47),
                bg_input: Color32::from_rgb(18, 21, 25),
                bg_inset: Color32::from_rgb(18, 21, 25),
                bg_hover: Color32::from_rgb(41, 48, 58),
                border: Color32::from_rgb(16, 185, 129),
                border_subtle: Color32::from_rgb(42, 48, 57),
                border_hairline: Color32::from_rgb(36, 41, 50),
                accent: Color32::from_rgb(16, 185, 129),
                accent_hover: Color32::from_rgb(24, 201, 143),
                accent_bright: Color32::from_rgb(52, 211, 153),
                accent_soft: Color32::from_rgb(167, 243, 208),
                accent_soft_bg: Color32::from_rgb(16, 43, 34),
                accent_text: Color32::from_rgb(4, 29, 20),
                text_primary: Color32::from_rgb(243, 245, 248),
                text_secondary: Color32::from_rgb(160, 170, 184),
                text_muted: Color32::from_rgb(122, 132, 148),
                badge_ok_bg: Color32::from_rgb(16, 43, 34),
                badge_ok_fg: Color32::from_rgb(110, 231, 183),
                badge_warn_bg: Color32::from_rgb(44, 32, 14),
                badge_warn_fg: Color32::from_rgb(245, 158, 11),
                badge_warn_border: Color32::from_rgb(146, 92, 14),
                badge_info_bg: Color32::from_rgb(16, 35, 52),
                badge_info_fg: Color32::from_rgb(125, 211, 252),
                badge_info_border: Color32::from_rgb(14, 116, 144),
                badge_err_bg: Color32::from_rgb(50, 20, 23),
                danger: Color32::from_rgb(239, 68, 68),
                is_dark: true,
            },
            Self::BlueDark => ThemePalette {
                source_theme: Self::BlueDark,
                bg_canvas: Color32::from_rgb(15, 18, 24),
                bg_sidebar: Color32::from_rgb(20, 24, 32),
                bg_card: Color32::from_rgb(25, 30, 41),
                bg_card_elevated: Color32::from_rgb(32, 39, 53),
                bg_input: Color32::from_rgb(16, 20, 28),
                bg_inset: Color32::from_rgb(16, 20, 28),
                bg_hover: Color32::from_rgb(40, 49, 66),
                border: Color32::from_rgb(59, 130, 246),
                border_subtle: Color32::from_rgb(42, 51, 68),
                border_hairline: Color32::from_rgb(34, 42, 57),
                accent: Color32::from_rgb(59, 130, 246),
                accent_hover: Color32::from_rgb(82, 148, 250),
                accent_bright: Color32::from_rgb(96, 165, 250),
                accent_soft: Color32::from_rgb(191, 219, 254),
                accent_soft_bg: Color32::from_rgb(21, 39, 71),
                accent_text: Color32::from_rgb(10, 20, 36),
                text_primary: Color32::from_rgb(243, 245, 248),
                text_secondary: Color32::from_rgb(160, 171, 188),
                text_muted: Color32::from_rgb(122, 134, 154),
                badge_ok_bg: Color32::from_rgb(21, 39, 71),
                badge_ok_fg: Color32::from_rgb(147, 197, 253),
                badge_warn_bg: Color32::from_rgb(44, 32, 14),
                badge_warn_fg: Color32::from_rgb(245, 158, 11),
                badge_warn_border: Color32::from_rgb(146, 92, 14),
                badge_info_bg: Color32::from_rgb(21, 39, 71),
                badge_info_fg: Color32::from_rgb(147, 197, 253),
                badge_info_border: Color32::from_rgb(59, 130, 246),
                badge_err_bg: Color32::from_rgb(50, 20, 23),
                danger: Color32::from_rgb(239, 68, 68),
                is_dark: true,
            },
            Self::AmberDark => ThemePalette {
                source_theme: Self::AmberDark,
                bg_canvas: Color32::from_rgb(18, 17, 16),
                bg_sidebar: Color32::from_rgb(24, 22, 20),
                bg_card: Color32::from_rgb(30, 27, 24),
                bg_card_elevated: Color32::from_rgb(38, 35, 30),
                bg_input: Color32::from_rgb(19, 18, 16),
                bg_inset: Color32::from_rgb(19, 18, 16),
                bg_hover: Color32::from_rgb(48, 43, 36),
                border: Color32::from_rgb(217, 119, 6),
                border_subtle: Color32::from_rgb(50, 45, 39),
                border_hairline: Color32::from_rgb(42, 38, 33),
                accent: Color32::from_rgb(245, 158, 11),
                accent_hover: Color32::from_rgb(251, 176, 36),
                accent_bright: Color32::from_rgb(251, 191, 36),
                accent_soft: Color32::from_rgb(253, 230, 158),
                accent_soft_bg: Color32::from_rgb(48, 34, 14),
                accent_text: Color32::from_rgb(28, 16, 3),
                text_primary: Color32::from_rgb(247, 245, 242),
                text_secondary: Color32::from_rgb(176, 168, 158),
                text_muted: Color32::from_rgb(134, 126, 116),
                badge_ok_bg: Color32::from_rgb(48, 34, 14),
                badge_ok_fg: Color32::from_rgb(253, 224, 138),
                badge_warn_bg: Color32::from_rgb(48, 34, 14),
                badge_warn_fg: Color32::from_rgb(251, 191, 36),
                badge_warn_border: Color32::from_rgb(180, 108, 12),
                badge_info_bg: Color32::from_rgb(20, 36, 52),
                badge_info_fg: Color32::from_rgb(125, 211, 252),
                badge_info_border: Color32::from_rgb(14, 116, 144),
                badge_err_bg: Color32::from_rgb(54, 20, 20),
                danger: Color32::from_rgb(248, 113, 113),
                is_dark: true,
            },
            Self::MonoDark => ThemePalette {
                source_theme: Self::MonoDark,
                bg_canvas: Color32::from_rgb(17, 18, 20),
                bg_sidebar: Color32::from_rgb(22, 24, 27),
                bg_card: Color32::from_rgb(28, 30, 34),
                bg_card_elevated: Color32::from_rgb(36, 39, 44),
                bg_input: Color32::from_rgb(18, 19, 22),
                bg_inset: Color32::from_rgb(18, 19, 22),
                bg_hover: Color32::from_rgb(45, 49, 56),
                border: Color32::from_rgb(124, 134, 150),
                border_subtle: Color32::from_rgb(46, 50, 58),
                border_hairline: Color32::from_rgb(38, 41, 48),
                accent: Color32::from_rgb(148, 163, 184),
                accent_hover: Color32::from_rgb(176, 189, 208),
                accent_bright: Color32::from_rgb(226, 232, 240),
                accent_soft: Color32::from_rgb(241, 245, 249),
                accent_soft_bg: Color32::from_rgb(42, 46, 54),
                accent_text: Color32::from_rgb(15, 23, 42),
                text_primary: Color32::from_rgb(244, 245, 247),
                text_secondary: Color32::from_rgb(166, 173, 184),
                text_muted: Color32::from_rgb(126, 133, 146),
                badge_ok_bg: Color32::from_rgb(42, 46, 54),
                badge_ok_fg: Color32::from_rgb(241, 245, 249),
                badge_warn_bg: Color32::from_rgb(48, 34, 14),
                badge_warn_fg: Color32::from_rgb(251, 191, 36),
                badge_warn_border: Color32::from_rgb(161, 98, 7),
                badge_info_bg: Color32::from_rgb(22, 36, 54),
                badge_info_fg: Color32::from_rgb(147, 197, 253),
                badge_info_border: Color32::from_rgb(59, 130, 246),
                badge_err_bg: Color32::from_rgb(54, 20, 24),
                danger: Color32::from_rgb(248, 113, 113),
                is_dark: true,
            },
            Self::EmeraldLight => ThemePalette {
                source_theme: Self::EmeraldLight,
                bg_canvas: Color32::from_rgb(247, 248, 250),
                bg_sidebar: Color32::from_rgb(239, 239, 242),
                bg_card: Color32::from_rgb(255, 255, 255),
                bg_card_elevated: Color32::from_rgb(243, 244, 247),
                bg_input: Color32::from_rgb(255, 255, 255),
                bg_inset: Color32::from_rgb(233, 236, 241),
                bg_hover: Color32::from_rgb(232, 235, 240),
                border: Color32::from_rgb(5, 150, 105),
                border_subtle: Color32::from_rgb(220, 224, 231),
                border_hairline: Color32::from_rgb(229, 232, 238),
                accent: Color32::from_rgb(5, 150, 105),
                accent_hover: Color32::from_rgb(4, 120, 87),
                accent_bright: Color32::from_rgb(4, 120, 87),
                accent_soft: Color32::from_rgb(6, 95, 70),
                accent_soft_bg: Color32::from_rgb(230, 246, 240),
                accent_text: Color32::from_rgb(255, 255, 255),
                text_primary: Color32::from_rgb(17, 24, 39),
                text_secondary: Color32::from_rgb(75, 85, 99),
                text_muted: Color32::from_rgb(107, 114, 128),
                badge_ok_bg: Color32::from_rgb(230, 246, 240),
                badge_ok_fg: Color32::from_rgb(6, 95, 70),
                badge_warn_bg: Color32::from_rgb(254, 243, 199),
                badge_warn_fg: Color32::from_rgb(146, 64, 14),
                badge_warn_border: Color32::from_rgb(217, 119, 6),
                badge_info_bg: Color32::from_rgb(224, 242, 254),
                badge_info_fg: Color32::from_rgb(7, 89, 133),
                badge_info_border: Color32::from_rgb(2, 132, 199),
                badge_err_bg: Color32::from_rgb(254, 226, 226),
                danger: Color32::from_rgb(185, 28, 28),
                is_dark: false,
            },
            Self::BlueLight => ThemePalette {
                source_theme: Self::BlueLight,
                bg_canvas: Color32::from_rgb(247, 248, 250),
                bg_sidebar: Color32::from_rgb(239, 240, 244),
                bg_card: Color32::from_rgb(255, 255, 255),
                bg_card_elevated: Color32::from_rgb(243, 244, 248),
                bg_input: Color32::from_rgb(255, 255, 255),
                bg_inset: Color32::from_rgb(233, 236, 242),
                bg_hover: Color32::from_rgb(231, 235, 242),
                border: Color32::from_rgb(37, 99, 235),
                border_subtle: Color32::from_rgb(220, 224, 232),
                border_hairline: Color32::from_rgb(229, 232, 239),
                accent: Color32::from_rgb(37, 99, 235),
                accent_hover: Color32::from_rgb(29, 78, 216),
                accent_bright: Color32::from_rgb(29, 78, 216),
                accent_soft: Color32::from_rgb(30, 64, 175),
                accent_soft_bg: Color32::from_rgb(232, 241, 254),
                accent_text: Color32::from_rgb(255, 255, 255),
                text_primary: Color32::from_rgb(17, 24, 39),
                text_secondary: Color32::from_rgb(75, 85, 99),
                text_muted: Color32::from_rgb(107, 114, 128),
                badge_ok_bg: Color32::from_rgb(232, 241, 254),
                badge_ok_fg: Color32::from_rgb(30, 64, 175),
                badge_warn_bg: Color32::from_rgb(254, 243, 199),
                badge_warn_fg: Color32::from_rgb(146, 64, 14),
                badge_warn_border: Color32::from_rgb(217, 119, 6),
                badge_info_bg: Color32::from_rgb(232, 241, 254),
                badge_info_fg: Color32::from_rgb(30, 64, 175),
                badge_info_border: Color32::from_rgb(59, 130, 246),
                badge_err_bg: Color32::from_rgb(254, 226, 226),
                danger: Color32::from_rgb(185, 28, 28),
                is_dark: false,
            },
            Self::WarmLight => ThemePalette {
                source_theme: Self::WarmLight,
                bg_canvas: Color32::from_rgb(250, 249, 246),
                bg_sidebar: Color32::from_rgb(243, 241, 236),
                bg_card: Color32::from_rgb(255, 254, 252),
                bg_card_elevated: Color32::from_rgb(245, 243, 239),
                bg_input: Color32::from_rgb(255, 255, 255),
                bg_inset: Color32::from_rgb(237, 234, 228),
                bg_hover: Color32::from_rgb(236, 232, 224),
                border: Color32::from_rgb(180, 96, 12),
                border_subtle: Color32::from_rgb(226, 221, 213),
                border_hairline: Color32::from_rgb(234, 230, 223),
                accent: Color32::from_rgb(180, 96, 12),
                accent_hover: Color32::from_rgb(154, 78, 8),
                accent_bright: Color32::from_rgb(154, 78, 8),
                accent_soft: Color32::from_rgb(124, 58, 12),
                accent_soft_bg: Color32::from_rgb(253, 242, 225),
                accent_text: Color32::from_rgb(255, 255, 255),
                text_primary: Color32::from_rgb(28, 25, 23),
                text_secondary: Color32::from_rgb(82, 74, 66),
                text_muted: Color32::from_rgb(120, 113, 105),
                badge_ok_bg: Color32::from_rgb(253, 242, 225),
                badge_ok_fg: Color32::from_rgb(124, 58, 12),
                badge_warn_bg: Color32::from_rgb(253, 242, 225),
                badge_warn_fg: Color32::from_rgb(146, 64, 14),
                badge_warn_border: Color32::from_rgb(217, 119, 6),
                badge_info_bg: Color32::from_rgb(224, 242, 254),
                badge_info_fg: Color32::from_rgb(7, 89, 133),
                badge_info_border: Color32::from_rgb(2, 132, 199),
                badge_err_bg: Color32::from_rgb(254, 226, 226),
                danger: Color32::from_rgb(185, 28, 28),
                is_dark: false,
            },
            Self::HighContrastLight => ThemePalette {
                source_theme: Self::HighContrastLight,
                bg_canvas: Color32::from_rgb(248, 249, 251),
                bg_sidebar: Color32::from_rgb(238, 240, 244),
                bg_card: Color32::from_rgb(255, 255, 255),
                bg_card_elevated: Color32::from_rgb(242, 244, 248),
                bg_input: Color32::from_rgb(255, 255, 255),
                bg_inset: Color32::from_rgb(231, 234, 240),
                bg_hover: Color32::from_rgb(226, 230, 238),
                border: Color32::from_rgb(15, 23, 42),
                border_subtle: Color32::from_rgb(156, 166, 180),
                border_hairline: Color32::from_rgb(186, 194, 206),
                accent: Color32::from_rgb(15, 118, 110),
                accent_hover: Color32::from_rgb(17, 94, 89),
                accent_bright: Color32::from_rgb(17, 94, 89),
                accent_soft: Color32::from_rgb(15, 23, 42),
                accent_soft_bg: Color32::from_rgb(224, 244, 241),
                accent_text: Color32::from_rgb(255, 255, 255),
                text_primary: Color32::from_rgb(2, 6, 23),
                text_secondary: Color32::from_rgb(30, 41, 59),
                text_muted: Color32::from_rgb(71, 85, 105),
                badge_ok_bg: Color32::from_rgb(224, 244, 241),
                badge_ok_fg: Color32::from_rgb(17, 94, 89),
                badge_warn_bg: Color32::from_rgb(254, 243, 199),
                badge_warn_fg: Color32::from_rgb(120, 53, 15),
                badge_warn_border: Color32::from_rgb(180, 83, 9),
                badge_info_bg: Color32::from_rgb(219, 234, 254),
                badge_info_fg: Color32::from_rgb(30, 58, 138),
                badge_info_border: Color32::from_rgb(29, 78, 216),
                badge_err_bg: Color32::from_rgb(254, 226, 226),
                danger: Color32::from_rgb(153, 27, 27),
                is_dark: false,
            },
        }
    }
}

/// Complete resolved color palette for rendering all Nyxia widgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemePalette {
    /// Originating preset identifier for this resolved palette.
    pub source_theme: ThemeId,
    pub bg_canvas: Color32,
    pub bg_sidebar: Color32,
    pub bg_card: Color32,
    pub bg_card_elevated: Color32,
    pub bg_input: Color32,
    /// Recessed track background for segmented controls, toggles, and inset badges.
    pub bg_inset: Color32,
    pub bg_hover: Color32,
    pub border: Color32,
    pub border_subtle: Color32,
    /// Quiet structural panel divider stroke.
    pub border_hairline: Color32,
    pub accent: Color32,
    /// Hover fill color for solid primary call-to-action controls.
    pub accent_hover: Color32,
    pub accent_bright: Color32,
    pub accent_soft: Color32,
    pub accent_soft_bg: Color32,
    /// High-contrast foreground color painted directly on solid `accent` fills.
    pub accent_text: Color32,
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub text_muted: Color32,
    pub badge_ok_bg: Color32,
    pub badge_ok_fg: Color32,
    pub badge_warn_bg: Color32,
    pub badge_warn_fg: Color32,
    pub badge_warn_border: Color32,
    pub badge_info_bg: Color32,
    pub badge_info_fg: Color32,
    pub badge_info_border: Color32,
    pub badge_err_bg: Color32,
    pub danger: Color32,
    pub is_dark: bool,
}

impl ThemePalette {
    /// Resolve a high-contrast dark palette suitable for dark in-game surfaces
    /// (`Shift+Tab` overlay, `F3` HUD, startup screen, compilation pill)
    /// regardless of whether the launcher is using a Light or Dark theme.
    #[allow(dead_code)]
    #[must_use]
    pub const fn for_dark_overlay(self) -> Self {
        if self.is_dark {
            self
        } else {
            self.source_theme.toggled_dark_light().palette()
        }
    }
}

/// Centralized typography scale tokens (in logical points) shared across the
/// launcher tabs, modals, `Shift+Tab` overlay, startup screen, and `F3` HUD.
///
/// Proportional styles are used for headings, labels, navigation, and buttons;
/// monospace styles are used for numeric metrics, telemetry values, key
/// bindings, hashes, and log lines.
pub const FONT_SIZE_PAGE_TITLE: f32 = 22.0;
/// Hero metric figures, brand wordmark, and startup screen headline.
pub const FONT_SIZE_DISPLAY: f32 = 20.0;
/// Card titles, section headers, library entry titles, and overlay titles.
pub const FONT_SIZE_SECTION_TITLE: f32 = 15.0;
/// Standard body copy, form labels, sub-section headers, and nav titles.
pub const FONT_SIZE_BODY: f32 = 13.0;
/// Button labels across launcher controls and overlay actions.
pub const FONT_SIZE_BUTTON: f32 = 13.0;
/// Secondary descriptions, muted subtitles, helper notes, and metadata text.
pub const FONT_SIZE_CAPTION: f32 = 11.5;
/// Compact pill badges, micro uppercase labels, and dense HUD row keys.
pub const FONT_SIZE_BADGE: f32 = 10.0;
/// Standard monospace numeric and technical values (metrics, timings, bindings).
pub const FONT_SIZE_MONO_VALUE: f32 = 11.5;
/// Compact monospace telemetry values (HUD rows, pill details, hashes, logs).
pub const FONT_SIZE_MONO_CAPTION: f32 = 10.0;

/// Custom [`egui::TextStyle`] name for hero display text (`20.0` proportional).
pub const TEXT_STYLE_DISPLAY: &str = "display";
/// Custom [`egui::TextStyle`] name for section/card titles (`15.0` proportional).
pub const TEXT_STYLE_SECTION_TITLE: &str = "section_title";
/// Custom [`egui::TextStyle`] name for captions and muted labels (`11.5` proportional).
pub const TEXT_STYLE_CAPTION: &str = "caption";
/// Custom [`egui::TextStyle`] name for compact monospace values (`10.0` monospace).
pub const TEXT_STYLE_MONO_CAPTION: &str = "mono_caption";

/// Construct a bold proportional page title (`22.0`).
#[must_use]
pub fn text_page_title(text: impl Into<String>) -> RichText {
    RichText::new(text)
        .font(FontId::proportional(FONT_SIZE_PAGE_TITLE))
        .strong()
}

/// Construct a bold proportional hero display label (`20.0`).
#[must_use]
pub fn text_display(text: impl Into<String>) -> RichText {
    RichText::new(text)
        .font(FontId::proportional(FONT_SIZE_DISPLAY))
        .strong()
}

/// Construct a bold proportional section or card title (`15.0`).
#[must_use]
pub fn text_section_title(text: impl Into<String>) -> RichText {
    RichText::new(text)
        .font(FontId::proportional(FONT_SIZE_SECTION_TITLE))
        .strong()
}

/// Construct standard proportional body text (`13.0`).
#[must_use]
pub fn text_body(text: impl Into<String>) -> RichText {
    RichText::new(text).font(FontId::proportional(FONT_SIZE_BODY))
}

/// Construct proportional button label text (`13.0`).
#[must_use]
pub fn text_button(text: impl Into<String>) -> RichText {
    RichText::new(text).font(FontId::proportional(FONT_SIZE_BUTTON))
}

/// Construct secondary/muted proportional caption text (`11.5`).
#[must_use]
pub fn text_caption(text: impl Into<String>) -> RichText {
    RichText::new(text).font(FontId::proportional(FONT_SIZE_CAPTION))
}

/// Construct compact proportional badge or micro-label text (`10.0`).
#[must_use]
pub fn text_badge(text: impl Into<String>) -> RichText {
    RichText::new(text).font(FontId::proportional(FONT_SIZE_BADGE))
}

/// Construct bold hero monospace stat figure text (`20.0` monospace).
#[must_use]
pub fn text_mono_stat(text: impl Into<String>) -> RichText {
    RichText::new(text)
        .font(FontId::monospace(FONT_SIZE_DISPLAY))
        .strong()
}

/// Construct bold emphasized monospace metric text (`13.0` monospace).
#[must_use]
pub fn text_mono_emphasis(text: impl Into<String>) -> RichText {
    RichText::new(text)
        .font(FontId::monospace(FONT_SIZE_BODY))
        .strong()
}

/// Construct standard monospace numeric/technical value text (`11.5` monospace).
#[must_use]
pub fn text_mono_value(text: impl Into<String>) -> RichText {
    RichText::new(text).font(FontId::monospace(FONT_SIZE_MONO_VALUE))
}

/// Construct compact monospace telemetry/log text (`10.0` monospace).
#[must_use]
pub fn text_mono_caption(text: impl Into<String>) -> RichText {
    RichText::new(text).font(FontId::monospace(FONT_SIZE_MONO_CAPTION))
}

/// Apply `palette`, typography scale, and spacing rules to `ctx`.
pub fn apply_nyxia_theme(ctx: &egui::Context, palette: &ThemePalette, deterministic: bool) {
    let mut style = (*ctx.global_style()).clone();
    if deterministic {
        style.animation_time = 0.0;
    }
    style.text_styles = [
        (
            TextStyle::Heading,
            FontId::proportional(FONT_SIZE_PAGE_TITLE),
        ),
        (
            TextStyle::Name(TEXT_STYLE_DISPLAY.into()),
            FontId::proportional(FONT_SIZE_DISPLAY),
        ),
        (
            TextStyle::Name(TEXT_STYLE_SECTION_TITLE.into()),
            FontId::proportional(FONT_SIZE_SECTION_TITLE),
        ),
        (TextStyle::Body, FontId::proportional(FONT_SIZE_BODY)),
        (TextStyle::Button, FontId::proportional(FONT_SIZE_BUTTON)),
        (
            TextStyle::Name(TEXT_STYLE_CAPTION.into()),
            FontId::proportional(FONT_SIZE_CAPTION),
        ),
        (TextStyle::Small, FontId::proportional(FONT_SIZE_BADGE)),
        (
            TextStyle::Monospace,
            FontId::monospace(FONT_SIZE_MONO_VALUE),
        ),
        (
            TextStyle::Name(TEXT_STYLE_MONO_CAPTION.into()),
            FontId::monospace(FONT_SIZE_MONO_CAPTION),
        ),
    ]
    .into();
    style.spacing.item_spacing = Vec2::new(10.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 6.0);
    style.spacing.window_margin = Margin::same(14);
    style.spacing.interact_size.y = 26.0;

    let mut v = if palette.is_dark {
        Visuals::dark()
    } else {
        Visuals::light()
    };
    v.dark_mode = palette.is_dark;
    v.override_text_color = Some(palette.text_primary);
    v.weak_text_color = Some(palette.text_muted);
    v.panel_fill = palette.bg_canvas;
    v.window_fill = palette.bg_card;
    v.window_stroke = Stroke::new(1.0, palette.border_subtle);
    v.window_corner_radius = CornerRadius::same(10);
    v.faint_bg_color = palette.bg_card;
    v.extreme_bg_color = palette.bg_input;
    v.text_edit_bg_color = Some(palette.bg_input);
    v.hyperlink_color = palette.accent_bright;
    v.warn_fg_color = palette.badge_warn_fg;
    v.error_fg_color = palette.danger;
    v.selection.bg_fill = palette.accent_soft_bg;
    v.selection.stroke = Stroke::new(1.0, palette.accent);
    v.slider_trailing_fill = true;

    v.widgets.noninteractive.bg_fill = palette.bg_card;
    v.widgets.noninteractive.weak_bg_fill = palette.bg_card;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, palette.border_hairline);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, palette.text_secondary);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(7);

    v.widgets.inactive.bg_fill = palette.bg_card_elevated;
    v.widgets.inactive.weak_bg_fill = palette.bg_card_elevated;
    v.widgets.inactive.bg_stroke = Stroke::new(
        1.0,
        palette
            .border_subtle
            .lerp_to_gamma(palette.text_muted, 0.22),
    );
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, palette.text_primary);
    v.widgets.inactive.corner_radius = CornerRadius::same(7);

    v.widgets.hovered.bg_fill = palette.bg_hover;
    v.widgets.hovered.weak_bg_fill = palette.bg_hover;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, palette.border);
    v.widgets.hovered.fg_stroke = Stroke::new(1.2, palette.text_primary);
    v.widgets.hovered.corner_radius = CornerRadius::same(7);

    v.widgets.active.bg_fill = palette.accent_soft_bg;
    v.widgets.active.weak_bg_fill = palette.accent_soft_bg;
    v.widgets.active.bg_stroke = Stroke::new(1.5, palette.accent_bright);
    v.widgets.active.fg_stroke = Stroke::new(1.5, palette.accent_soft);
    v.widgets.active.corner_radius = CornerRadius::same(7);

    style.visuals = v;
    ctx.set_global_style(style);
}

/// Standard surface card frame.
#[must_use]
pub fn card_frame(palette: &ThemePalette) -> Frame {
    Frame::NONE
        .fill(palette.bg_card)
        .stroke(Stroke::new(1.0, palette.border_subtle))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(14))
}

/// Highlighted accent-bordered card frame.
#[must_use]
pub fn accent_card_frame(palette: &ThemePalette) -> Frame {
    Frame::NONE
        .fill(palette.bg_card)
        .stroke(Stroke::new(1.0, palette.border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(14))
}

/// Recessed container frame for segmented controls and grouped toggles.
#[must_use]
pub fn segmented_frame(palette: &ThemePalette) -> Frame {
    Frame::NONE
        .fill(palette.bg_inset)
        .stroke(Stroke::new(1.0, palette.border_hairline))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::same(2))
}

/// Render a compact rounded status pill badge.
pub fn pill_badge(ui: &mut egui::Ui, label: &str, fill: Color32, text: Color32, border: Color32) {
    let soft_border = border.lerp_to_gamma(fill, 0.25);
    Frame::NONE
        .fill(fill)
        .stroke(Stroke::new(1.0, soft_border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(text_badge(label).strong().color(text));
        });
}

/// Sleek `36x20px` macOS-style animated toggle switch pill.
///
/// Renders deterministically when `ui.style().animation_time == 0.0`.
#[allow(dead_code)]
pub fn toggle_switch(
    ui: &mut egui::Ui,
    value: &mut bool,
    palette: &ThemePalette,
) -> egui::Response {
    let desired = Vec2::new(36.0, 20.0);
    let (rect, mut resp) = ui.allocate_exact_size(desired, egui::Sense::click());
    if resp.clicked() && ui.is_enabled() {
        *value = !*value;
        resp.mark_changed();
    }

    if ui.is_rect_visible(rect) {
        let enabled = ui.is_enabled();
        let hovered = enabled && resp.hovered();
        let deterministic = ui.style().animation_time == 0.0;
        let t = if deterministic {
            f32::from(*value)
        } else {
            ui.ctx().animate_bool_with_time(resp.id, *value, 0.14)
        };

        let off_track = if hovered {
            palette.bg_hover
        } else {
            palette.bg_inset
        };
        let on_track = if hovered {
            palette.accent_hover
        } else {
            palette.accent
        };
        let mut track_fill = off_track.lerp_to_gamma(on_track, t);
        let mut track_border = palette.border_subtle.lerp_to_gamma(on_track, t);
        if !enabled {
            track_fill = palette.bg_card.lerp_to_gamma(track_fill, 0.55);
            track_border = palette.border_hairline;
        }

        let track_radius = CornerRadius::same(10);
        ui.painter().rect(
            rect,
            track_radius,
            track_fill,
            Stroke::new(1.0, track_border),
            egui::StrokeKind::Inside,
        );

        let thumb_radius = 7.0;
        let x_off = rect.left() + 10.0;
        let x_on = rect.right() - 10.0;
        let thumb_center = Pos2::new(x_off + (x_on - x_off) * t, rect.center().y);
        let thumb_fill = if !enabled {
            palette.text_muted
        } else if palette.is_dark {
            palette.text_secondary.lerp_to_gamma(Color32::WHITE, t)
        } else {
            Color32::WHITE
        };
        let thumb_stroke = if !palette.is_dark && t < 0.5 {
            Stroke::new(0.8, palette.border_subtle)
        } else {
            Stroke::NONE
        };
        ui.painter()
            .circle(thumb_center, thumb_radius, thumb_fill, thumb_stroke);
    }

    if ui.is_enabled() && resp.hovered() {
        resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    resp
}

/// Paint the hexagonal `NX` monogram matching `docs/assets/nyxia-banner.svg`.
pub fn paint_nx_badge(ui: &mut egui::Ui, size: f32, palette: &ThemePalette) -> Rect {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
    paint_hexagon_monogram(ui.painter(), rect, palette);
    rect
}

fn paint_hexagon_monogram(painter: &Painter, rect: Rect, palette: &ThemePalette) {
    let c = rect.center();
    let r = rect.width().min(rect.height()) * 0.46;
    let dx = r * 0.866_025_4;
    let dy = r * 0.5;
    let hex = vec![
        Pos2::new(c.x, c.y - r),
        Pos2::new(c.x + dx, c.y - dy),
        Pos2::new(c.x + dx, c.y + dy),
        Pos2::new(c.x, c.y + r),
        Pos2::new(c.x - dx, c.y + dy),
        Pos2::new(c.x - dx, c.y - dy),
    ];
    let hex_fill = palette.bg_card;
    painter.add(egui::Shape::convex_polygon(
        hex,
        hex_fill,
        Stroke::new(1.8, palette.accent),
    ));

    // Geometric "NX" strokes centered inside the hexagon.
    let s = r * 0.48;
    let n_left = c.x - s * 0.92;
    let n_right = c.x - s * 0.18;
    let top = c.y - s * 0.58;
    let bot = c.y + s * 0.58;
    let n_stroke = Stroke::new(2.3, palette.text_primary);
    painter.line_segment([Pos2::new(n_left, bot), Pos2::new(n_left, top)], n_stroke);
    painter.line_segment([Pos2::new(n_left, top), Pos2::new(n_right, bot)], n_stroke);
    painter.line_segment([Pos2::new(n_right, bot), Pos2::new(n_right, top)], n_stroke);

    let x_left = c.x + s * 0.14;
    let x_right = c.x + s * 0.92;
    let x_stroke = Stroke::new(2.4, palette.accent_bright);
    painter.line_segment([Pos2::new(x_left, top), Pos2::new(x_right, bot)], x_stroke);
    painter.line_segment([Pos2::new(x_right, top), Pos2::new(x_left, bot)], x_stroke);
}

/// Visual styling variant for [`AnimatedButton`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ButtonVariant {
    Standard,
    /// Solid accent call-to-action button (`Launch`, `Resume`, `Start pack`).
    Primary,
    Accent,
    /// Transparent quiet action button that elevates on hover.
    Ghost,
    Danger,
    Pill {
        selected: bool,
    },
    /// Segment inside a recessed [`segmented_frame`] control.
    #[allow(dead_code)]
    Segment {
        selected: bool,
    },
    Custom {
        fill: Color32,
        hover_fill: Color32,
        active_fill: Color32,
        text: Color32,
        hover_text: Color32,
        border: Color32,
        hover_border: Color32,
        base_stroke: f32,
    },
}

/// Clickable button with smooth `0.14s` hover color/border interpolation and
/// `PointingHand` cursor, staying 100% deterministic when `animation_time == 0.0`.
pub struct AnimatedButton<'a> {
    text: egui::RichText,
    palette: &'a ThemePalette,
    variant: ButtonVariant,
    min_size: Vec2,
    padding: Option<Vec2>,
    corner_radius: CornerRadius,
    small: bool,
}

impl<'a> AnimatedButton<'a> {
    /// Create a new animated button with the given `variant`.
    #[must_use]
    pub fn new(
        text: impl Into<egui::RichText>,
        variant: ButtonVariant,
        palette: &'a ThemePalette,
    ) -> Self {
        Self {
            text: text.into(),
            palette,
            variant,
            min_size: Vec2::ZERO,
            padding: None,
            corner_radius: CornerRadius::same(7),
            small: false,
        }
    }

    /// Set minimum widget size.
    #[must_use]
    pub fn min_size(mut self, min_size: Vec2) -> Self {
        self.min_size = min_size;
        self
    }

    /// Use compact small-button spacing.
    #[must_use]
    pub fn small(mut self) -> Self {
        self.small = true;
        self.padding = Some(Vec2::new(8.0, 3.0));
        self
    }
}

impl egui::Widget for AnimatedButton<'_> {
    fn ui(self, ui: &mut egui::Ui) -> egui::Response {
        let padding = self.padding.unwrap_or(ui.spacing().button_padding);
        let min_h = if self.small {
            0.0
        } else {
            ui.spacing().interact_size.y
        };
        let min_size = self.min_size.at_least(Vec2::new(0.0, min_h));

        let measure = egui::WidgetText::from(self.text.clone()).into_galley(
            ui,
            Some(egui::TextWrapMode::Extend),
            f32::INFINITY,
            egui::TextStyle::Button,
        );
        let desired_size = (measure.size() + padding * 2.0).at_least(min_size);
        let (rect, mut resp) = ui.allocate_exact_size(desired_size, egui::Sense::click());

        if ui.is_rect_visible(rect) {
            let enabled = ui.is_enabled();
            let hovered = enabled && resp.hovered();
            let pressed = enabled && resp.is_pointer_button_down_on();
            let focused = enabled && resp.has_focus();
            let deterministic = ui.style().animation_time == 0.0;
            let t = if deterministic {
                0.0
            } else {
                ui.ctx().animate_bool_with_time(resp.id, hovered, 0.14)
            };

            let (fill, mut border_col, mut stroke_w, text_col) =
                resolve_button_colors(self.variant, self.palette, enabled, pressed, t);
            if focused && !hovered && !pressed {
                border_col = self.palette.accent_bright;
                stroke_w = stroke_w.max(1.5);
            }

            let galley = egui::WidgetText::from(self.text.color(text_col)).into_galley(
                ui,
                Some(egui::TextWrapMode::Extend),
                f32::INFINITY,
                egui::TextStyle::Button,
            );
            let stroke = if stroke_w > 0.0 && border_col != Color32::TRANSPARENT {
                Stroke::new(stroke_w, border_col)
            } else {
                Stroke::NONE
            };
            ui.painter().rect(
                rect,
                self.corner_radius,
                fill,
                stroke,
                egui::StrokeKind::Inside,
            );
            let text_pos = rect.center() - galley.size() * 0.5;
            ui.painter().galley(text_pos, galley, text_col);
        }

        if ui.is_enabled() && resp.hovered() {
            resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        }
        resp
    }
}

fn resolve_button_colors(
    variant: ButtonVariant,
    palette: &ThemePalette,
    enabled: bool,
    pressed: bool,
    t: f32,
) -> (Color32, Color32, f32, Color32) {
    let (
        rest_fill,
        hover_fill,
        active_fill,
        rest_text,
        hover_text,
        rest_border,
        hover_border,
        base_stroke,
        hover_stroke_bump,
    ) = match variant {
        ButtonVariant::Standard => (
            palette.bg_card_elevated,
            palette.bg_hover,
            palette.accent_soft_bg,
            palette.text_primary,
            palette.text_primary,
            palette.border_subtle,
            palette.border,
            1.0,
            0.25,
        ),
        ButtonVariant::Primary => (
            palette.accent,
            palette.accent_hover,
            palette.accent.lerp_to_gamma(palette.bg_canvas, 0.16),
            palette.accent_text,
            palette.accent_text,
            Color32::TRANSPARENT,
            Color32::TRANSPARENT,
            0.0,
            0.0,
        ),
        ButtonVariant::Accent => (
            palette.accent_soft_bg,
            palette.accent_soft_bg.lerp_to_gamma(palette.accent, 0.22),
            palette
                .accent_soft_bg
                .lerp_to_gamma(palette.bg_canvas, 0.25),
            palette.accent_soft,
            palette.accent_soft,
            palette.border,
            palette.accent_bright,
            1.0,
            0.35,
        ),
        ButtonVariant::Ghost => (
            Color32::TRANSPARENT,
            palette.bg_hover,
            palette.bg_card_elevated,
            palette.text_secondary,
            palette.text_primary,
            Color32::TRANSPARENT,
            palette.border_subtle,
            0.0,
            1.0,
        ),
        ButtonVariant::Danger => (
            palette.badge_err_bg,
            palette.badge_err_bg.lerp_to_gamma(palette.danger, 0.22),
            palette.badge_err_bg.lerp_to_gamma(palette.bg_canvas, 0.25),
            palette.danger,
            palette.danger,
            palette.danger,
            palette.danger,
            1.0,
            0.35,
        ),
        ButtonVariant::Pill { selected: true } => (
            palette.accent_soft_bg,
            palette.accent_soft_bg.lerp_to_gamma(palette.accent, 0.20),
            palette
                .accent_soft_bg
                .lerp_to_gamma(palette.bg_canvas, 0.25),
            palette.accent_soft,
            palette.accent_soft,
            palette.border,
            palette.accent_bright,
            1.0,
            0.25,
        ),
        ButtonVariant::Pill { selected: false } => (
            palette.bg_card_elevated,
            palette.bg_hover,
            palette.accent_soft_bg,
            palette.text_secondary,
            palette.text_primary,
            palette.border_subtle,
            palette.border,
            1.0,
            0.25,
        ),
        ButtonVariant::Segment { selected: true } => {
            let raised = if palette.is_dark {
                palette.bg_card_elevated
            } else {
                palette.bg_card
            };
            (
                raised,
                raised,
                raised,
                palette.text_primary,
                palette.text_primary,
                palette.border_subtle,
                palette.border_subtle,
                1.0,
                0.0,
            )
        }
        ButtonVariant::Segment { selected: false } => (
            Color32::TRANSPARENT,
            palette.bg_hover,
            if palette.is_dark {
                palette.bg_card_elevated
            } else {
                palette.bg_card
            },
            palette.text_muted,
            palette.text_primary,
            Color32::TRANSPARENT,
            Color32::TRANSPARENT,
            0.0,
            0.0,
        ),
        ButtonVariant::Custom {
            fill,
            hover_fill,
            active_fill,
            text,
            hover_text,
            border,
            hover_border,
            base_stroke,
        } => (
            fill,
            hover_fill,
            active_fill,
            text,
            hover_text,
            border,
            hover_border,
            base_stroke,
            0.5,
        ),
    };

    if !enabled {
        let disabled_fill = if rest_fill == Color32::TRANSPARENT {
            Color32::TRANSPARENT
        } else {
            palette.bg_card.lerp_to_gamma(rest_fill, 0.70)
        };
        let disabled_border = if rest_border == Color32::TRANSPARENT {
            Color32::TRANSPARENT
        } else {
            palette.border_hairline
        };
        return (
            disabled_fill,
            disabled_border,
            base_stroke,
            palette.text_muted,
        );
    }

    let mut fill = rest_fill.lerp_to_gamma(hover_fill, t);
    let mut border = rest_border.lerp_to_gamma(hover_border, t);
    let mut stroke_w = base_stroke + hover_stroke_bump * t;
    let text = rest_text.lerp_to_gamma(hover_text, t);
    if pressed {
        fill = active_fill;
        border = hover_border;
        stroke_w = base_stroke + hover_stroke_bump;
    }
    (fill, border, stroke_w, text)
}

/// Standard animated button.
#[must_use]
pub fn animated_button<'a>(
    text: impl Into<egui::RichText>,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    AnimatedButton::new(text, ButtonVariant::Standard, palette)
}

/// Compact small animated button.
#[must_use]
pub fn animated_small_button<'a>(
    text: impl Into<egui::RichText>,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    AnimatedButton::new(text, ButtonVariant::Standard, palette).small()
}

/// Solid primary call-to-action animated button.
#[must_use]
pub fn animated_primary_button<'a>(
    text: impl Into<egui::RichText>,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    AnimatedButton::new(text, ButtonVariant::Primary, palette)
}

/// Tinted accent animated button.
#[must_use]
pub fn animated_accent_button<'a>(
    text: impl Into<egui::RichText>,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    AnimatedButton::new(text, ButtonVariant::Accent, palette)
}

/// Quiet ghost animated button (transparent at rest, elevates on hover).
#[must_use]
pub fn animated_ghost_button<'a>(
    text: impl Into<egui::RichText>,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    AnimatedButton::new(text, ButtonVariant::Ghost, palette)
}

/// Destructive/cancel animated button.
#[must_use]
pub fn animated_danger_button<'a>(
    text: impl Into<egui::RichText>,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    AnimatedButton::new(text, ButtonVariant::Danger, palette)
}

/// Toggle pill animated button.
#[must_use]
pub fn animated_pill_button<'a>(
    text: impl Into<egui::RichText>,
    selected: bool,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    AnimatedButton::new(text, ButtonVariant::Pill { selected }, palette)
}

/// Segmented-control option button intended for use inside [`segmented_frame`].
#[allow(dead_code)]
#[must_use]
pub fn animated_segment_button<'a>(
    text: impl Into<egui::RichText>,
    selected: bool,
    palette: &'a ThemePalette,
) -> AnimatedButton<'a> {
    AnimatedButton::new(text, ButtonVariant::Segment { selected }, palette)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_themes_have_distinct_labels_and_consistent_polarity() {
        assert_eq!(ThemeId::ALL.len(), 8);
        let mut labels = std::collections::HashSet::new();
        for theme in ThemeId::ALL {
            assert!(labels.insert(theme.label()));
            let p = theme.palette();
            assert_eq!(p.is_dark, theme.is_dark());
            // Ensure primary text contrasts strongly against card background.
            let text_lum = relative_luma(p.text_primary);
            let card_lum = relative_luma(p.bg_card);
            assert!(
                (text_lum - card_lum).abs() > 0.45,
                "low contrast in {:?}: text={text_lum:.2} card={card_lum:.2}",
                theme
            );
            assert_ne!(theme.toggled_dark_light().is_dark(), theme.is_dark());
        }
    }

    #[test]
    fn non_emerald_themes_have_no_emerald_accent_or_badge_colors() {
        let emerald_accent = Color32::from_rgb(16, 185, 129);
        let emerald_bright = Color32::from_rgb(52, 211, 153);
        let emerald_ok_fg_dark = Color32::from_rgb(110, 231, 183);
        let emerald_ok_bg_light = Color32::from_rgb(209, 250, 229);
        let emerald_ok_fg_light = Color32::from_rgb(6, 95, 70);

        for theme in [
            ThemeId::AmberDark,
            ThemeId::BlueDark,
            ThemeId::MonoDark,
            ThemeId::BlueLight,
            ThemeId::WarmLight,
            ThemeId::HighContrastLight,
        ] {
            let p = theme.palette();
            assert_ne!(p.accent, emerald_accent, "{theme:?} leaked emerald accent");
            assert_ne!(
                p.accent_bright, emerald_bright,
                "{theme:?} leaked emerald accent_bright"
            );
            assert_ne!(
                p.badge_ok_fg, emerald_ok_fg_dark,
                "{theme:?} leaked dark emerald badge_ok_fg"
            );
            assert_ne!(
                p.badge_ok_bg, emerald_ok_bg_light,
                "{theme:?} leaked light emerald badge_ok_bg"
            );
            assert_ne!(
                p.badge_ok_fg, emerald_ok_fg_light,
                "{theme:?} leaked light emerald badge_ok_fg"
            );
            assert_eq!(p.badge_ok_bg, p.accent_soft_bg, "{theme:?} badge_ok_bg");
        }
        for theme in ThemeId::ALL {
            let p = theme.palette();
            assert_eq!(p.badge_ok_bg, p.accent_soft_bg, "{theme:?} badge_ok_bg");
        }
    }

    #[test]
    fn typography_scale_has_strict_descending_order() {
        const {
            assert!(FONT_SIZE_PAGE_TITLE > FONT_SIZE_DISPLAY);
            assert!(FONT_SIZE_DISPLAY > FONT_SIZE_SECTION_TITLE);
            assert!(FONT_SIZE_SECTION_TITLE > FONT_SIZE_BODY);
            assert!(FONT_SIZE_BODY == FONT_SIZE_BUTTON);
            assert!(FONT_SIZE_BODY > FONT_SIZE_CAPTION);
            assert!(FONT_SIZE_CAPTION > FONT_SIZE_BADGE);
            assert!(FONT_SIZE_MONO_VALUE > FONT_SIZE_MONO_CAPTION);
            assert!(FONT_SIZE_BADGE > 0.0);
            assert!(FONT_SIZE_MONO_CAPTION > 0.0);
        }
    }

    #[test]
    fn apply_nyxia_theme_populates_all_text_styles() {
        let ctx = egui::Context::default();
        for theme in ThemeId::ALL {
            let palette = theme.palette();
            apply_nyxia_theme(&ctx, &palette, true);
            let style = ctx.global_style();

            let heading = style
                .text_styles
                .get(&TextStyle::Heading)
                .expect("Heading style");
            assert_eq!(heading.family, egui::FontFamily::Proportional);
            assert_eq!(heading.size, FONT_SIZE_PAGE_TITLE);

            let display = style
                .text_styles
                .get(&TextStyle::Name(TEXT_STYLE_DISPLAY.into()))
                .expect("display style");
            assert_eq!(display.family, egui::FontFamily::Proportional);
            assert_eq!(display.size, FONT_SIZE_DISPLAY);

            let section = style
                .text_styles
                .get(&TextStyle::Name(TEXT_STYLE_SECTION_TITLE.into()))
                .expect("section_title style");
            assert_eq!(section.family, egui::FontFamily::Proportional);
            assert_eq!(section.size, FONT_SIZE_SECTION_TITLE);

            let body = style.text_styles.get(&TextStyle::Body).expect("Body style");
            assert_eq!(body.family, egui::FontFamily::Proportional);
            assert_eq!(body.size, FONT_SIZE_BODY);

            let button = style
                .text_styles
                .get(&TextStyle::Button)
                .expect("Button style");
            assert_eq!(button.family, egui::FontFamily::Proportional);
            assert_eq!(button.size, FONT_SIZE_BUTTON);

            let caption = style
                .text_styles
                .get(&TextStyle::Name(TEXT_STYLE_CAPTION.into()))
                .expect("caption style");
            assert_eq!(caption.family, egui::FontFamily::Proportional);
            assert_eq!(caption.size, FONT_SIZE_CAPTION);

            let small = style
                .text_styles
                .get(&TextStyle::Small)
                .expect("Small style");
            assert_eq!(small.family, egui::FontFamily::Proportional);
            assert_eq!(small.size, FONT_SIZE_BADGE);

            let mono = style
                .text_styles
                .get(&TextStyle::Monospace)
                .expect("Monospace style");
            assert_eq!(mono.family, egui::FontFamily::Monospace);
            assert_eq!(mono.size, FONT_SIZE_MONO_VALUE);

            let mono_caption = style
                .text_styles
                .get(&TextStyle::Name(TEXT_STYLE_MONO_CAPTION.into()))
                .expect("mono_caption style");
            assert_eq!(mono_caption.family, egui::FontFamily::Monospace);
            assert_eq!(mono_caption.size, FONT_SIZE_MONO_CAPTION);
        }
    }

    #[test]
    fn typography_helpers_use_expected_font_families_and_sizes() {
        let ctx = egui::Context::default();
        apply_nyxia_theme(&ctx, &ThemeId::EmeraldDark.palette(), true);
        let style = ctx.global_style();

        let resolve = |rt: RichText| -> FontId {
            let job = egui::WidgetText::from(rt).into_layout_job(
                &style,
                egui::FontSelection::Default,
                egui::Align::LEFT,
            );
            job.sections[0].format.font_id.clone()
        };

        let prop_cases = [
            (text_page_title("Title"), FONT_SIZE_PAGE_TITLE),
            (text_display("NYXIA"), FONT_SIZE_DISPLAY),
            (text_section_title("Card"), FONT_SIZE_SECTION_TITLE),
            (text_body("Body"), FONT_SIZE_BODY),
            (text_button("Click"), FONT_SIZE_BUTTON),
            (text_caption("Muted"), FONT_SIZE_CAPTION),
            (text_badge("TAG"), FONT_SIZE_BADGE),
        ];
        for (rt, expected_size) in prop_cases {
            let fid = resolve(rt);
            assert_eq!(fid.family, egui::FontFamily::Proportional);
            assert_eq!(fid.size, expected_size);
        }

        let mono_cases = [
            (text_mono_stat("67.40 GiB"), FONT_SIZE_DISPLAY),
            (text_mono_emphasis("60.0 FPS"), FONT_SIZE_BODY),
            (text_mono_value("16.67 ms"), FONT_SIZE_MONO_VALUE),
            (text_mono_caption("0x0000"), FONT_SIZE_MONO_CAPTION),
        ];
        for (rt, expected_size) in mono_cases {
            let fid = resolve(rt);
            assert_eq!(fid.family, egui::FontFamily::Monospace);
            assert_eq!(fid.size, expected_size);
        }
    }

    #[test]
    fn for_dark_overlay_always_returns_dark_high_contrast_palette_for_all_themes() {
        for theme in ThemeId::ALL {
            let palette = theme.palette();
            assert_eq!(palette.source_theme, theme);
            let overlay = palette.for_dark_overlay();
            assert!(overlay.is_dark, "{theme:?} overlay palette must be dark");
            if theme.is_dark() {
                assert_eq!(overlay, palette);
            } else {
                assert_eq!(overlay, theme.toggled_dark_light().palette());
            }
            let text_lum = relative_luma(overlay.text_primary);
            let card_lum = relative_luma(overlay.bg_card);
            assert!(
                text_lum - card_lum > 0.65,
                "overlay palette for {theme:?} lacks dark-surface legibility: text={text_lum:.2} card={card_lum:.2}"
            );
        }
    }

    #[test]
    fn primary_button_accent_text_has_strong_contrast_against_accent() {
        for theme in ThemeId::ALL {
            let p = theme.palette();
            let ratio = wcag_contrast_ratio(p.accent_text, p.accent);
            assert!(
                ratio >= 3.5,
                "primary button contrast too low in {theme:?}: {ratio:.2}:1 (accent={:?}, accent_text={:?})",
                p.accent,
                p.accent_text
            );
            let (fill, _border, _stroke_w, fg) =
                resolve_button_colors(ButtonVariant::Primary, &p, true, false, 0.0);
            assert_eq!(fill, p.accent);
            assert_eq!(fg, p.accent_text);
        }
    }

    #[test]
    fn toggle_switch_and_segmented_primitives_render_deterministically() {
        for theme in [ThemeId::EmeraldDark, ThemeId::EmeraldLight] {
            let palette = theme.palette();
            let render_once = || {
                let ctx = egui::Context::default();
                apply_nyxia_theme(&ctx, &palette, true);
                let raw = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(320.0, 120.0))),
                    time: Some(0.0),
                    ..Default::default()
                };
                let mut enabled = true;
                let mut disabled = false;
                let mut shapes_count = 0usize;
                let mut out = ctx.run_pass(raw, |ctx| {
                    ctx.root_ui(|ui| {
                        egui::CentralPanel::default().show(ui, |ui| {
                            let r1 = toggle_switch(ui, &mut enabled, &palette);
                            let r2 = toggle_switch(ui, &mut disabled, &palette);
                            assert_eq!(r1.rect.size(), Vec2::new(36.0, 20.0));
                            assert_eq!(r2.rect.size(), Vec2::new(36.0, 20.0));
                            segmented_frame(&palette).show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let _ = ui.add(animated_segment_button("Dark", true, &palette));
                                    let _ =
                                        ui.add(animated_segment_button("Light", false, &palette));
                                });
                            });
                            let _ = ui.add(animated_primary_button("Launch", &palette));
                            let _ = ui.add(animated_ghost_button("Cancel", &palette));
                        });
                    });
                });
                out.textures_delta.clear();
                shapes_count += out.shapes.len();
                assert!(shapes_count > 0);
                format!("{:?}", out.shapes)
            };
            assert_eq!(
                render_once(),
                render_once(),
                "primitives must be deterministic for {theme:?}"
            );
        }
    }

    fn wcag_contrast_ratio(a: Color32, b: Color32) -> f32 {
        let la = wcag_relative_luminance(a);
        let lb = wcag_relative_luminance(b);
        let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
        (hi + 0.05) / (lo + 0.05)
    }

    fn wcag_relative_luminance(c: Color32) -> f32 {
        fn lin(ch: u8) -> f32 {
            let s = f32::from(ch) / 255.0;
            if s <= 0.03928 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        }
        0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
    }

    fn relative_luma(c: Color32) -> f32 {
        (0.2126 * f32::from(c.r()) + 0.7152 * f32::from(c.g()) + 0.0722 * f32::from(c.b())) / 255.0
    }
}
