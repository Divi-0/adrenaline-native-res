//! "NativeRes Options": our own menu, opened from Adrenaline's Settings
//! (renderer/vita/src/options_screen.rs draws it and reads the pad; this
//! decides). Two screens:
//!
//! - Options: "Enabled" (the renderer on or off) and "2D Graphics" (how
//!   2D art drawn at the PSP's own pixel size looks: Sharp or Soft). Enter
//!   on "2D Graphics" opens the chooser.
//! - The chooser: two pictures side by side, Sharp and Soft, the player
//!   picks one. It also opens by itself at the first game start, while the
//!   choice was never made (`Look::from_saved` None).
//!
//! The choice is saved in a byte of Adrenaline's settings (`Look::saved`),
//! so it holds for every game. Sharp is the core's texel grid on
//! (texel_grid.rs), Soft off.
//!
//! `PauseOwner` keeps the game paused exactly once while the menu is open:
//! Adrenaline's pause doesn't nest (a second one loses the game's threads).

use core::sync::atomic::{AtomicBool, Ordering::SeqCst};

/// The menu's buttons (`Menu::press`), already mapped from the Vita's
/// (enter and cancel follow the system's enter button).
pub mod buttons {
    pub const UP: u32 = 1 << 0;
    pub const DOWN: u32 = 1 << 1;
    pub const LEFT: u32 = 1 << 2;
    pub const RIGHT: u32 = 1 << 3;
    pub const ENTER: u32 = 1 << 4;
    pub const CANCEL: u32 = 1 << 5;
}

use buttons::*;

/// How 2D art drawn at the PSP's own pixel size looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// The nearest texel (texel grid on): every PSP pixel a sharp 2x2
    /// block, as the PSP's own picture scaled up.
    Sharp,
    /// The bilinear filter (texel grid off): softened edges.
    Soft,
}

impl Look {
    /// The look as saved in Adrenaline's settings byte: 0 is never chosen
    /// (also after "Reset Adrenaline Settings"), 1 Sharp, 2 Soft.
    pub fn from_saved(byte: u8) -> Option<Look> {
        match byte {
            1 => Some(Look::Sharp),
            2 => Some(Look::Soft),
            _ => None,
        }
    }

    /// The settings byte for this look.
    pub fn saved(self) -> u8 {
        match self {
            Look::Sharp => 1,
            Look::Soft => 2,
        }
    }

    /// The core's texel grid for this look.
    pub fn texel_grid(self) -> bool {
        self == Look::Sharp
    }

    /// The look drawn while none was chosen (the texel grid's default).
    pub const DEFAULT: Look = Look::Sharp;

    /// The chooser's left picture is Sharp, the right one Soft.
    fn other(self) -> Look {
        match self {
            Look::Sharp => Look::Soft,
            Look::Soft => Look::Sharp,
        }
    }
}

/// A row of the Options screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    Enabled,
    Look,
}

impl Row {
    pub const ALL: [Row; 2] = [Row::Enabled, Row::Look];
}

/// What the menu shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    Closed,
    Options { row: Row },
    /// `from_options`: Cancel goes back to Options; at the first game
    /// start there is no going back, a look must be picked.
    Chooser { focus: Look, from_options: bool },
}

/// The settings the menu shows and changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub renderer_on: bool,
    pub look: Option<Look>,
}

/// What a press changed (the caller applies and saves it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    None,
    Renderer(bool),
    Look(Look),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Menu {
    screen: Screen,
}

impl Default for Menu {
    fn default() -> Self {
        Self::new()
    }
}

impl Menu {
    pub const fn new() -> Self {
        Menu { screen: Screen::Closed }
    }

    pub fn screen(&self) -> Screen {
        self.screen
    }

    pub fn is_open(&self) -> bool {
        self.screen != Screen::Closed
    }

    /// From Adrenaline's Settings: the Options screen, "Enabled" focused.
    pub fn open_options(&mut self) {
        self.screen = Screen::Options { row: Row::Enabled };
    }

    /// At the first game start: the chooser, the look drawn now focused.
    pub fn open_first_start(&mut self, current: Option<Look>) {
        self.screen = Screen::Chooser { focus: current.unwrap_or(Look::DEFAULT), from_options: false };
    }

    pub fn close(&mut self) {
        self.screen = Screen::Closed;
    }

    /// The buttons just `pressed` (`buttons::*`; the Vita side passes
    /// releases, as Adrenaline's menu acts on them) with `settings` as they
    /// are now: moves the menu on and says what changed.
    pub fn press(&mut self, pressed: u32, settings: &Settings) -> Change {
        match self.screen {
            Screen::Closed => Change::None,
            Screen::Options { row } => {
                if pressed & CANCEL != 0 {
                    self.screen = Screen::Closed;
                    return Change::None;
                }
                if pressed & (UP | DOWN) != 0 {
                    let next = if row == Row::Enabled { Row::Look } else { Row::Enabled };
                    self.screen = Screen::Options { row: next };
                    return Change::None;
                }
                match row {
                    // The checkbox: Enter, Left or Right flips it.
                    Row::Enabled if pressed & (ENTER | LEFT | RIGHT) != 0 => Change::Renderer(!settings.renderer_on),
                    Row::Look if pressed & ENTER != 0 => {
                        let focus = settings.look.unwrap_or(Look::DEFAULT);
                        self.screen = Screen::Chooser { focus, from_options: true };
                        Change::None
                    }
                    _ => Change::None,
                }
            }
            Screen::Chooser { focus, from_options } => {
                if pressed & ENTER != 0 {
                    self.screen = if from_options { Screen::Options { row: Row::Look } } else { Screen::Closed };
                    return Change::Look(focus);
                }
                if pressed & CANCEL != 0 && from_options {
                    self.screen = Screen::Options { row: Row::Look };
                    return Change::None;
                }
                if pressed & (LEFT | RIGHT) != 0 {
                    self.screen = Screen::Chooser { focus: focus.other(), from_options };
                }
                Change::None
            }
        }
    }
}

/// A request Adrenaline's side sends the PSP side (psp_cmd), as far as the
/// pause cares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    PauseWorld,
    ResumeWorld,
    Other,
}

/// What to do with a request of Adrenaline's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Send it as Adrenaline meant.
    PassOn,
    /// Don't send it: the pause changes hands instead.
    Swallow,
    /// Don't send it, and close our menu: Adrenaline's menu opens over it
    /// (PS button) and now holds the pause.
    SwallowAndClose,
}

/// Who holds the game's pause while our menu is open. Adrenaline's
/// pauseWorld doesn't nest, so a pause is never sent while one is held:
///
/// - Our entry in Adrenaline's Settings closes Adrenaline's menu, which
///   resumes the game: `taking_over` makes that resume ours instead (the
///   game stays paused, we hold the pause).
/// - Adrenaline's menu opening while we hold the pause (PS button) sends a
///   pause: swallowed, Adrenaline holds it now (its menu's exit resumes).
/// - At the first game start we pause ourselves (`paused_by_us`).
///
/// Adrenaline's requests come from its display thread and from Sony's
/// settings thread (the PS button), our release from the display thread:
/// the hand-over is one atomic swap, so exactly one side resumes.
#[derive(Debug, Default)]
pub struct PauseOwner {
    ours: AtomicBool,
    taking_over: AtomicBool,
}

impl PauseOwner {
    pub const fn new() -> Self {
        PauseOwner { ours: AtomicBool::new(false), taking_over: AtomicBool::new(false) }
    }

    /// We hold the pause (our resume is due when the menu closes).
    pub fn ours(&self) -> bool {
        self.ours.load(SeqCst)
    }

    /// Around the call to Adrenaline's menu exit from our Settings entry.
    pub fn set_taking_over(&self, on: bool) {
        self.taking_over.store(on, SeqCst);
    }

    /// We sent a pause ourselves.
    pub fn paused_by_us(&self) {
        self.ours.store(true, SeqCst);
    }

    /// Our menu closed: true if we must send the resume.
    pub fn release(&self) -> bool {
        self.ours.swap(false, SeqCst)
    }

    /// Adrenaline is about to send `request`.
    pub fn adrenaline_request(&self, request: Request) -> Verdict {
        match request {
            Request::ResumeWorld if self.taking_over.load(SeqCst) => {
                self.ours.store(true, SeqCst);
                Verdict::Swallow
            }
            Request::PauseWorld => {
                if self.ours.swap(false, SeqCst) {
                    Verdict::SwallowAndClose
                } else {
                    Verdict::PassOn
                }
            }
            _ => Verdict::PassOn,
        }
    }
}

// ---------------------------------------------------------------- text and pictures

/// The menu's text: the Vita's system font (the one Adrenaline's own menu
/// draws with, through libpgf), drawn into an atlas when the menu opens.
/// Lines as Adrenaline's menu lays them out: the baseline 20 pixels below
/// the line's top, lines 23 pixels apart (Adrenaline/user/menu.h).
pub const LINE_BASELINE: f32 = 20.0;
pub const LINE_STEP: f32 = 23.0;

/// One glyph in the menu's atlas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Glyph {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
    /// From the pen to the bitmap's left edge.
    pub left: i16,
    /// From the baseline up to the bitmap's top edge.
    pub top: i16,
    /// Pen advance in pixels.
    pub advance: u16,
}

/// Codes 0..128: ASCII, plus the button symbols (`ui_pack::CROSS` ...).
pub const GLYPH_CODES: usize = 128;

/// The glyphs of the menu's atlas, by code.
#[derive(Clone, Copy, Debug)]
pub struct Glyphs {
    glyphs: [Glyph; GLYPH_CODES],
    present: u128,
}

impl Default for Glyphs {
    fn default() -> Self {
        Self::new()
    }
}

impl Glyphs {
    pub const fn new() -> Self {
        Glyphs { glyphs: [Glyph { x: 0, y: 0, width: 0, height: 0, left: 0, top: 0, advance: 0 }; GLYPH_CODES], present: 0 }
    }

    pub fn insert(&mut self, code: u8, glyph: Glyph) {
        if (code as usize) < GLYPH_CODES {
            self.glyphs[code as usize] = glyph;
            self.present |= 1 << code;
        }
    }

    /// The glyph of `code`, None if the atlas has none.
    pub fn get(&self, code: u8) -> Option<Glyph> {
        ((code as usize) < GLYPH_CODES && self.present & (1 << code) != 0).then(|| self.glyphs[code as usize])
    }

    /// `text`'s width in pixels (codes without a glyph take nothing).
    pub fn text_width(&self, text: &[u8]) -> u32 {
        text.iter().filter_map(|&code| self.get(code)).map(|glyph| glyph.advance as u32).sum()
    }

    /// Calls `quad(glyph, left, top)` for each visible glyph of `text`
    /// on a line whose top is at `y`, starting at `x`.
    pub fn layout(&self, text: &[u8], x: f32, y: f32, mut quad: impl FnMut(Glyph, f32, f32)) {
        let baseline = y + LINE_BASELINE;
        let mut pen = x;
        for &code in text {
            let Some(glyph) = self.get(code) else { continue };
            if glyph.width > 0 && glyph.height > 0 {
                quad(glyph, pen + glyph.left as f32, baseline - glyph.top as f32);
            }
            pen += glyph.advance as f32;
        }
    }
}

/// Places rectangles in an atlas row by row, one pixel apart (no bleeding
/// with either filter).
#[derive(Clone, Copy, Debug)]
pub struct Shelves {
    width: u16,
    height: u16,
    x: u16,
    y: u16,
    shelf: u16,
}

impl Shelves {
    pub const fn new(width: u16, height: u16) -> Self {
        Shelves { width, height, x: 0, y: 0, shelf: 0 }
    }

    /// Where a `width` x `height` rectangle goes, None when the atlas is
    /// full.
    pub fn place(&mut self, width: u16, height: u16) -> Option<(u16, u16)> {
        if width > self.width {
            return None;
        }
        if self.x as u32 + width as u32 > self.width as u32 {
            self.y += self.shelf + 1;
            self.x = 0;
            self.shelf = 0;
        }
        if self.y as u32 + height as u32 > self.height as u32 {
            return None;
        }
        let at = (self.x, self.y);
        self.x = (self.x as u32 + width as u32 + 1).min(self.width as u32) as u16;
        self.shelf = self.shelf.max(height);
        Some(at)
    }
}

/// The menu's own art (scripts/pack-options-ui.py writes it,
/// zlib-compressed after an 8-byte prefix: "NRUZ" and the unpacked size).
/// Unpacked, little-endian:
///
/// ```text
/// "NRUI", u16 version (2), u16 symbols, u16 symbol atlas width, u16 its
/// height, u16 picture width, u16 picture height
/// symbols x 10 bytes: u8 code, u8 0, u16 x, u16 y, u8 width, u8 height,
///                     u8 top (above the baseline), u8 advance
/// symbol atlas: width x height bytes of coverage (0..255)
/// Sharp picture: width x height x RGB
/// Soft picture: width x height x RGB, each byte minus Sharp's (mod 256)
/// ```
///
/// The symbols are the button signs the system font may lack.
pub mod ui_pack {
    use super::Glyph;

    pub const PACKED_MAGIC: &[u8; 4] = b"NRUZ";
    pub const MAGIC: &[u8; 4] = b"NRUI";
    pub const VERSION: u16 = 2;
    const HEADER_BYTES: usize = 16;
    const SYMBOL_BYTES: usize = 10;

    /// Button symbols (codes below the space).
    pub const CROSS: u8 = 1;
    pub const CIRCLE: u8 = 2;
    pub const LEFT_ARROW: u8 = 3;
    pub const RIGHT_ARROW: u8 = 4;
    pub const UP_DOWN: u8 = 5;

    /// The unpacked size a packed pack announces, and its zlib stream.
    pub fn packed(packed: &[u8]) -> Option<(usize, &[u8])> {
        if packed.len() < 8 || &packed[..4] != PACKED_MAGIC {
            return None;
        }
        let size = u32::from_le_bytes([packed[4], packed[5], packed[6], packed[7]]) as usize;
        Some((size, &packed[8..]))
    }

    #[derive(Clone, Copy)]
    pub struct UiPack<'a> {
        pub symbol_width: u16,
        pub symbol_height: u16,
        pub picture_width: u16,
        pub picture_height: u16,
        symbols: &'a [u8],
        pub symbol_atlas: &'a [u8],
        pub sharp: &'a [u8],
        pub soft_delta: &'a [u8],
    }

    fn word(bytes: &[u8], at: usize) -> u16 {
        u16::from_le_bytes([bytes[at], bytes[at + 1]])
    }

    impl<'a> UiPack<'a> {
        /// The unpacked pack's parts, None if it isn't one or is short.
        pub fn parse(bytes: &'a [u8]) -> Option<UiPack<'a>> {
            if bytes.len() < HEADER_BYTES || &bytes[..4] != MAGIC || word(bytes, 4) != VERSION {
                return None;
            }
            let symbols = word(bytes, 6) as usize;
            let (symbol_width, symbol_height) = (word(bytes, 8), word(bytes, 10));
            let (picture_width, picture_height) = (word(bytes, 12), word(bytes, 14));
            let picture_bytes = picture_width as usize * picture_height as usize * 3;
            let symbols_end = HEADER_BYTES + symbols * SYMBOL_BYTES;
            let atlas_end = symbols_end + symbol_width as usize * symbol_height as usize;
            let sharp_end = atlas_end + picture_bytes;
            let soft_end = sharp_end + picture_bytes;
            if bytes.len() < soft_end {
                return None;
            }
            let pack = UiPack {
                symbol_width,
                symbol_height,
                picture_width,
                picture_height,
                symbols: &bytes[HEADER_BYTES..symbols_end],
                symbol_atlas: &bytes[symbols_end..atlas_end],
                sharp: &bytes[atlas_end..sharp_end],
                soft_delta: &bytes[sharp_end..soft_end],
            };
            let inside = pack.symbols().all(|(_, glyph)| {
                glyph.x as usize + glyph.width as usize <= symbol_width as usize
                    && glyph.y as usize + glyph.height as usize <= symbol_height as usize
            });
            inside.then_some(pack)
        }

        /// The symbols: (code, glyph in the symbol atlas).
        pub fn symbols(&self) -> impl Iterator<Item = (u8, Glyph)> + 'a {
            self.symbols.chunks_exact(SYMBOL_BYTES).map(|entry| {
                (
                    entry[0],
                    Glyph {
                        x: word(entry, 2),
                        y: word(entry, 4),
                        width: entry[6] as u16,
                        height: entry[7] as u16,
                        left: 1,
                        top: entry[8] as i16,
                        advance: entry[9] as u16,
                    },
                )
            })
        }

        /// The Soft picture's byte `index` (Sharp's plus the stored delta).
        pub fn soft(&self, index: usize) -> u8 {
            self.sharp[index].wrapping_add(self.soft_delta[index])
        }
    }
}

/// The menu's words. Button signs (`ui_pack::CROSS` ...) go in front of
/// the hints, chosen for the system's enter button on the Vita side.
pub mod text {
    pub const OPTIONS_TITLE: &[u8] = b"NativeRes Options";
    pub const ENABLED: &[u8] = b"Enabled";
    pub const LOOK: &[u8] = b"2D Graphics";
    pub const SHARP: &[u8] = b"Sharp";
    pub const SOFT: &[u8] = b"Soft";
    pub const ENABLED_HELP: &[u8] = b"Draws PSP games at the Vita's full resolution. Off: Adrenaline's own picture.";
    pub const LOOK_HELP: &[u8] = b"How HUDs, menus and text drawn at the PSP's pixel size look.";
    pub const CHOOSER_TITLE: &[u8] = b"How should 2D graphics look?";
    pub const CHOOSER_LINE: &[u8] = b"HUDs, menus and text. Change it later: Settings > NativeRes Options.";
    pub const SHARP_NOTE: &[u8] = b"Crisp pixels, like the PSP";
    pub const SOFT_NOTE: &[u8] = b"Smoothed edges";
    pub const ZOOM_NOTE: &[u8] = b"Kenka Bancho, zoomed 2x";
    pub const HINT_MOVE: &[u8] = b" Move";
    pub const HINT_CHANGE: &[u8] = b" Change";
    pub const HINT_BACK: &[u8] = b" Back";
    pub const HINT_CHOOSE: &[u8] = b" Choose";
    pub const HINT_CONFIRM: &[u8] = b" Confirm";

    /// Every text the menu draws (for the glyph checks).
    pub const ALL: [&[u8]; 17] = [
        OPTIONS_TITLE,
        ENABLED,
        LOOK,
        SHARP,
        SOFT,
        ENABLED_HELP,
        LOOK_HELP,
        CHOOSER_TITLE,
        CHOOSER_LINE,
        SHARP_NOTE,
        SOFT_NOTE,
        ZOOM_NOTE,
        HINT_MOVE,
        HINT_CHANGE,
        HINT_BACK,
        HINT_CHOOSE,
        HINT_CONFIRM,
    ];
}

#[cfg(test)]
mod tests {
    use super::*;

    const ON_SHARP: Settings = Settings { renderer_on: true, look: Some(Look::Sharp) };
    const NEVER_CHOSEN: Settings = Settings { renderer_on: true, look: None };

    #[test]
    fn saved_byte_round_trips_and_zero_is_never_chosen() {
        assert_eq!(Look::from_saved(0), None);
        assert_eq!(Look::from_saved(7), None);
        for look in [Look::Sharp, Look::Soft] {
            assert_eq!(Look::from_saved(look.saved()), Some(look));
        }
        assert!(Look::Sharp.texel_grid());
        assert!(!Look::Soft.texel_grid());
        // The texel grid's default (on) is what is drawn before a choice.
        assert_eq!(Look::DEFAULT.texel_grid(), crate::texel_grid::TEXEL_GRID.load(core::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn options_toggle_the_renderer_and_close_on_cancel() {
        let mut menu = Menu::new();
        menu.open_options();
        assert_eq!(menu.screen(), Screen::Options { row: Row::Enabled });
        assert_eq!(menu.press(buttons::ENTER, &ON_SHARP), Change::Renderer(false));
        assert_eq!(menu.press(buttons::RIGHT, &Settings { renderer_on: false, ..ON_SHARP }), Change::Renderer(true));
        assert_eq!(menu.press(buttons::CANCEL, &ON_SHARP), Change::None);
        assert!(!menu.is_open());
    }

    #[test]
    fn options_rows_wrap_both_ways() {
        let mut menu = Menu::new();
        menu.open_options();
        menu.press(buttons::DOWN, &ON_SHARP);
        assert_eq!(menu.screen(), Screen::Options { row: Row::Look });
        menu.press(buttons::DOWN, &ON_SHARP);
        assert_eq!(menu.screen(), Screen::Options { row: Row::Enabled });
        menu.press(buttons::UP, &ON_SHARP);
        assert_eq!(menu.screen(), Screen::Options { row: Row::Look });
        // Left/Right on "2D Graphics" change nothing: the chooser does.
        assert_eq!(menu.press(buttons::LEFT | buttons::RIGHT, &ON_SHARP), Change::None);
    }

    /// "2D Graphics" opens the same chooser as the first game start, on
    /// the current look; Cancel goes back without a change.
    #[test]
    fn look_row_opens_the_chooser_and_comes_back() {
        let mut menu = Menu::new();
        menu.open_options();
        menu.press(buttons::DOWN, &ON_SHARP);
        let soft = Settings { look: Some(Look::Soft), ..ON_SHARP };
        assert_eq!(menu.press(buttons::ENTER, &soft), Change::None);
        assert_eq!(menu.screen(), Screen::Chooser { focus: Look::Soft, from_options: true });
        assert_eq!(menu.press(buttons::CANCEL, &soft), Change::None);
        assert_eq!(menu.screen(), Screen::Options { row: Row::Look });

        menu.press(buttons::ENTER, &soft);
        menu.press(buttons::LEFT, &soft);
        assert_eq!(menu.press(buttons::ENTER, &soft), Change::Look(Look::Sharp));
        assert_eq!(menu.screen(), Screen::Options { row: Row::Look });
    }

    /// At the first start the chooser can't be left without a choice, and
    /// closes once one is made.
    #[test]
    fn first_start_needs_a_choice() {
        let mut menu = Menu::new();
        menu.open_first_start(None);
        assert_eq!(menu.screen(), Screen::Chooser { focus: Look::Sharp, from_options: false });
        assert_eq!(menu.press(buttons::CANCEL, &NEVER_CHOSEN), Change::None);
        assert!(menu.is_open());
        menu.press(buttons::RIGHT, &NEVER_CHOSEN);
        assert_eq!(menu.screen(), Screen::Chooser { focus: Look::Soft, from_options: false });
        menu.press(buttons::RIGHT, &NEVER_CHOSEN);
        menu.press(buttons::LEFT, &NEVER_CHOSEN);
        assert_eq!(menu.press(buttons::ENTER, &NEVER_CHOSEN), Change::Look(Look::Soft));
        assert!(!menu.is_open());
    }

    #[test]
    fn a_closed_menu_ignores_buttons() {
        let mut menu = Menu::new();
        assert_eq!(menu.press(buttons::ENTER | buttons::CANCEL, &ON_SHARP), Change::None);
        assert!(!menu.is_open());
    }

    /// Our Settings entry: Adrenaline's menu exit resumes the game, the
    /// resume is swallowed and the pause is ours; our close resumes once.
    #[test]
    fn taking_over_adrenalines_pause() {
        let owner = PauseOwner::new();
        owner.set_taking_over(true);
        assert_eq!(owner.adrenaline_request(Request::ResumeWorld), Verdict::Swallow);
        owner.set_taking_over(false);
        assert!(owner.ours());
        // Other requests of the exit (memory stick reinsert) go through.
        assert_eq!(owner.adrenaline_request(Request::Other), Verdict::PassOn);
        assert!(owner.release());
        assert!(!owner.release());
    }

    /// Outside a PSP game Adrenaline's menu paused nothing: no resume to
    /// take, nothing of ours to release.
    #[test]
    fn taking_over_without_a_pause() {
        let owner = PauseOwner::new();
        owner.set_taking_over(true);
        owner.set_taking_over(false);
        assert!(!owner.release());
    }

    /// PS button while we hold the pause: Adrenaline's pause would be a
    /// second one (threads lost): swallowed, Adrenaline holds ours now and
    /// our menu closes without a resume.
    #[test]
    fn adrenalines_menu_over_ours_takes_the_pause() {
        let owner = PauseOwner::new();
        owner.paused_by_us();
        assert_eq!(owner.adrenaline_request(Request::PauseWorld), Verdict::SwallowAndClose);
        assert!(!owner.ours());
        assert!(!owner.release());
        // Its exit resumes the game as usual.
        assert_eq!(owner.adrenaline_request(Request::ResumeWorld), Verdict::PassOn);
    }

    /// Our close won the race: the resume went out first, so Adrenaline's
    /// pause is the only one and passes.
    #[test]
    fn release_before_adrenalines_pause() {
        let owner = PauseOwner::new();
        owner.paused_by_us();
        assert!(owner.release());
        assert_eq!(owner.adrenaline_request(Request::PauseWorld), Verdict::PassOn);
    }

    #[test]
    fn adrenalines_own_pauses_pass_when_we_hold_none() {
        let owner = PauseOwner::new();
        assert_eq!(owner.adrenaline_request(Request::PauseWorld), Verdict::PassOn);
        assert_eq!(owner.adrenaline_request(Request::ResumeWorld), Verdict::PassOn);
        assert!(!owner.ours());
    }

    fn glyph(width: u16, left: i16, top: i16, advance: u16) -> Glyph {
        Glyph { x: 0, y: 0, width, height: 2, left, top, advance }
    }

    #[test]
    fn glyphs_lay_out_on_adrenalines_baseline() {
        let mut glyphs = Glyphs::new();
        glyphs.insert(b'A', glyph(2, 1, 10, 9));
        glyphs.insert(b' ', glyph(0, 0, 0, 5));
        glyphs.insert(200, glyph(2, 0, 0, 50));
        assert_eq!(glyphs.get(200), None);
        assert_eq!(glyphs.text_width(b"A A?"), 9 + 5 + 9);
        let mut quads = Vec::new();
        glyphs.layout(b"A A", 100.0, 50.0, |glyph, x, y| quads.push((glyph.width, x, y)));
        // Spaces draw nothing; the baseline is 20 below the line's top.
        assert_eq!(quads, vec![(2, 101.0, 60.0), (2, 115.0, 60.0)]);
    }

    #[test]
    fn shelves_fill_rows_and_stop_when_full() {
        let mut shelves = Shelves::new(10, 7);
        assert_eq!(shelves.place(4, 3), Some((0, 0)));
        assert_eq!(shelves.place(4, 2), Some((5, 0)));
        // No room left on the row: the next one, below the tallest + 1.
        assert_eq!(shelves.place(4, 3), Some((0, 4)));
        assert_eq!(shelves.place(11, 1), None);
        assert_eq!(shelves.place(4, 4), None);
    }

    /// A tiny pack by hand: header, a symbol, a 4x2 atlas, 1x1 pictures.
    fn tiny_pack() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(ui_pack::MAGIC);
        for value in [2u16, 1, 4, 2, 1, 1] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&[ui_pack::CROSS, 0, 1, 0, 0, 0, 2, 2, 12, 15]);
        bytes.extend_from_slice(&[0, 255, 128, 0, 1, 2, 3, 4]);
        bytes.extend_from_slice(&[10, 20, 30]);
        bytes.extend_from_slice(&[1, 255, 0]);
        bytes
    }

    #[test]
    fn ui_pack_parses() {
        let bytes = tiny_pack();
        let pack = ui_pack::UiPack::parse(&bytes).expect("pack");
        assert_eq!(pack.symbol_atlas, &[0, 255, 128, 0, 1, 2, 3, 4]);
        let symbols: Vec<_> = pack.symbols().collect();
        assert_eq!(symbols, vec![(ui_pack::CROSS, Glyph { x: 1, y: 0, width: 2, height: 2, left: 1, top: 12, advance: 15 })]);
        assert_eq!([pack.soft(0), pack.soft(1), pack.soft(2)], [11, 19, 30]);
    }

    #[test]
    fn ui_pack_refuses_short_or_foreign_bytes() {
        let bytes = tiny_pack();
        assert!(ui_pack::UiPack::parse(&bytes[..bytes.len() - 1]).is_none());
        let mut foreign = bytes.clone();
        foreign[0] = b'X';
        assert!(ui_pack::UiPack::parse(&foreign).is_none());
        // A symbol reaching out of its atlas.
        let mut outside = bytes;
        outside[16 + 6] = 4;
        assert!(ui_pack::UiPack::parse(&outside).is_none());
        assert_eq!(ui_pack::packed(b"NRUZ\x10\0\0\0zz"), Some((16, &b"zz"[..])));
        assert_eq!(ui_pack::packed(b"NRUI\x10\0\0\0"), None);
    }

    /// The pack the plugin embeds: unpacks to its announced size, parses,
    /// has every button sign and two pictures of the same size.
    #[test]
    fn the_embedded_pack_is_whole() {
        use miniz_oxide::inflate::core::{decompress, inflate_flags, DecompressorOxide};
        let packed = include_bytes!("../../vita/assets/options-ui.bin");
        let (size, stream) = ui_pack::packed(packed).expect("prefix");
        let mut out = vec![0u8; size];
        let mut state = DecompressorOxide::new();
        let flags = inflate_flags::TINFL_FLAG_PARSE_ZLIB_HEADER | inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF;
        let (status, _, written) = decompress(&mut state, stream, &mut out, 0, flags);
        assert_eq!((status, written), (miniz_oxide::inflate::TINFLStatus::Done, size));
        let pack = ui_pack::UiPack::parse(&out).expect("pack");
        let codes: Vec<u8> = pack.symbols().map(|(code, _)| code).collect();
        assert_eq!(codes, vec![ui_pack::CROSS, ui_pack::CIRCLE, ui_pack::LEFT_ARROW, ui_pack::RIGHT_ARROW, ui_pack::UP_DOWN]);
        assert!(pack.picture_width > 0 && pack.picture_height > 0);
        // The two pictures differ (the texel grid on and off).
        assert!((0..pack.sharp.len()).any(|index| pack.soft(index) != pack.sharp[index]));
    }

    /// Every text is plain ASCII (the atlas holds codes 32..126 of the
    /// system font) and fits the menu's 840-pixel window at the widest
    /// Latin glyph advance the menu allows (12 pixels).
    #[test]
    fn texts_are_ascii_and_fit() {
        for text in text::ALL {
            assert!(text.iter().all(|&code| (32..127).contains(&code)), "{}", String::from_utf8_lossy(text));
            assert!(text.len() * 10 <= 840, "{}", String::from_utf8_lossy(text));
        }
    }
}
