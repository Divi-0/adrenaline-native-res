// The site's data: the tested games (games.html) and the releases (releases.html).
//
// GAMES: one line per game. status: "tested" | "partial" | "broken".
//   fps / of: average frames a second shown with the renderer on, against the game's own rate.
//   low: the 1% low. Both are read from the plugin's diagnostics (DRAWN and LOW) in a named
//   scene; null while nobody has read them (fps null: the card says so in place of the
//   two figures; low alone null: a dash). img: the 640x363 tile in img/;
//   beside it <name>-native.jpg and <name>-sony.jpg, the 960x544 pair a click on the tile opens.
//   tested: the parts of the game that were played ("What was tested" on its card).
//   note: what goes wrong ("Notes" on its card). Either one "" leaves its label out.
//   A game known only from a report: id and region "", of null, no img, no tested, until it is
//   tested here; its card says "Reported by players".
//
// RELEASES: newest first. title: two to five words. summary: one sentence.
//   games: the games the release changed. id: a title ID from GAMES. was / now: a status,
//          or "optimized" (only here; the game's line in GAMES stays "tested"); was "" = not listed
//          before. fps / of / scene: as above, for the release's build.
//   changes: one short line each, six words at most (the bullet points under the pictures). How to update is said in the GitHub
//          release notes, not here.
window.NR = {
  repo: "https://github.com/Divi-0/adrenaline-native-res",
  games: [
    { title: "Final Fantasy", id: "ULES00986", region: "Europe", status: "tested", fps: 58, of: 60, low: 34, img: "img/ff1.jpg", tested: "The title screen, field and battles", note: "Short dips when a battle starts" },
    { title: "MTX Mototrax", id: "ULES00581", region: "Europe", status: "tested", fps: 30, of: 30, low: 23, img: "img/mtx.jpg", tested: "The menus and races", note: "" },
    { title: "Kenka Bancho: Badass Rumble", id: "ULUS10442", region: "USA", status: "partial", fps: 30, of: 30, low: 14, img: "img/kb.jpg", tested: "The first day, in town and in fights", note: "Slows down for a few seconds when special moves leave afterimages" },
    { title: "Monster Hunter Freedom", id: "ULES00318", region: "Europe", status: "tested", fps: 30, of: 30, low: 22, img: "img/mhf.jpg", tested: "The village and the first quests", note: "" },
    { title: "God of War: Chains of Olympus", id: "UCES00842", region: "Europe", status: "broken", fps: 6, of: 30, low: 3, img: "img/gow.jpg", tested: "The first level", note: "Too slow to play" },
    { title: "Need for Speed: Underground Rivals", id: "ULES00025", region: "Europe", status: "tested", fps: 30, of: 30, low: 18, img: "img/nfs.jpg", tested: "Races on all ten tracks", note: "" },
    { title: "Persona 2", id: "", region: "", status: "broken", fps: null, of: null, low: null, note: "Cutscenes flicker" },
    { title: "Phantasy Star Portable 2", id: "", region: "", status: "broken", fps: null, of: null, low: null, note: "Black screen after the opening" },
    { title: "MediEvil Resurrection", id: "", region: "", status: "broken", fps: null, of: null, low: null, note: "Black screen when a game starts" },
    { title: "Gran Turismo", id: "", region: "", status: "broken", fps: null, of: null, low: null, note: "Garbled text, picture stands still in races" },
    { title: "LocoRoco", id: "", region: "", status: "broken", fps: null, of: null, low: null, note: "Most of the LocoRoco is not drawn" },
    { title: "Darkstalkers Chronicle: The Chaos Tower", id: "", region: "", status: "broken", fps: null, of: null, low: null, note: "Black screen when a fight starts" },
  ],
  releases: [
    { tag: "v0.4.0", date: "2026-12-18", title: "Need for Speed and optimizations",
      summary: "Need for Speed: Underground Rivals now races at full speed, and Monster Hunter Freedom runs steady at 30 fps.",
      games: [
        { id: "ULES00025", was: "broken", now: "tested", fps: 30, of: 30, scene: "two races" },
        { id: "ULES00318", was: "partial", now: "optimized", fps: 30, of: 30, scene: "quest, 8 minutes" },
        { id: "ULUS10442", was: "partial", now: "partial", fps: 30, of: 30, scene: "town and first fight" },
      ],
      changes: [
        "Need for Speed at full speed",
        "Beams and curved surfaces now drawn",
        "Shorter delay in Monster Hunter quests",
        "No more flicker on passing cars",
        "Fog, lights and highlights match better",
        "New option: sharp or soft 2D",
      ] },
    { tag: "v0.3.0", date: "2026-11-28", title: "Truer colors and effects",
      summary: "More games match the colors of the stock image, glow and shadows are drawn in full, and two more games are on the list.",
      games: [
        { id: "ULUS10442", was: "", now: "partial", fps: 30, of: 30, scene: "first area" },
        { id: "UCES00842", was: "", now: "broken", fps: 7, of: 30, scene: "first level" },
      ],
      changes: [
        "More games match the colors of the stock image",
        "Glow and shadows drawn in full",
        "Videos no longer blurred with the Original filter",
        "New option: distance blur like the PSP",
        "Frame-rate label off by default",
      ] },
    { tag: "v0.2.1", date: "2026-11-22", title: "Menu fix and a start-up log",
      summary: "Brings back the missing menu entry and adds a log that shows whether the plugin started.",
      games: [
        { id: "ULES00025", was: "", now: "broken", scene: "" },
      ],
      changes: [
        "NativeRes entry back in Adrenaline's menu",
        "New start-up log in ux0:data/nativeres",
      ] },
    { tag: "v0.2.0", date: "2026-11-20", title: "Monster Hunter Freedom",
      summary: "Adds Monster Hunter Freedom and improves speed and stability.",
      games: [
        { id: "ULES00318", was: "", now: "partial", scene: "" },
        { id: "ULES00986", was: "tested", now: "tested", scene: "" },
      ],
      changes: [
        "Smoother Monster Hunter Freedom and Final Fantasy",
        "Fewer freezes, glitches and crashes",
      ] },
    { tag: "v0.1.0", date: "2026-11-16", title: "First release",
      summary: "PSP games drawn by the Vita's own GPU at 960×544, where the emulator shows 480×272 scaled up.",
      games: [
        { id: "ULES00986", was: "", now: "tested", scene: "" },
        { id: "ULES00581", was: "", now: "tested", scene: "" },
      ],
      changes: [
        "Better picture at the same speed",
      ] },
  ],
};
