//! What of a light set decides how a draw lit by it is drawn: its programs,
//! its blend, whether its alpha test stays. Two sets that differ only in
//! where the lights are or in their colours are of one kind here.
//!
//! The display keeps how a kind of draw is drawn and finds it by what it asked
//! for that. With the light set's *number* in that key every object lit by a set
//! of its own was a new kind: 117 a frame in Monster Hunter Freedom's village
//! instead of 40, each worked out from the start.
//!
//! `Facts` holds everything that is asked; whoever asks something new of a
//! light set on the way to a draw's program adds it here.

use crate::frame::{GpuLights, MAX_LIGHT_SETS};

/// Whether the flat programs (nativeres_raw_v.cg RAW_FLAT_LIGHTS) light with
/// `lights` exactly as the general ones: the specular coefficient is 0 or
/// less (the GE's pow is 1 for every light) and the fourth light is all zeros
/// (direction, colours, flags: it adds exactly 0; unused lights are zeros,
/// `Lights::gpu`).
pub fn is_flat(lights: &GpuLights) -> bool {
    let coefficient = lights.emissive[3];
    let zeros = |values: &[f32; 4]| values.iter().all(|value| value.to_bits() == 0);
    coefficient <= 0.0 && zeros(&lights.to_light[3]) && zeros(&lights.diffuse[3]) && zeros(&lights.specular[3])
}

/// Whether a light set has point lights (`GpuLights::to_light` w 1): only
/// the point-light programs light with it.
pub fn has_point_lights(lights: &GpuLights) -> bool {
    lights.to_light.iter().any(|light| light[3] > 0.5)
}

/// Whether the specular colour is a part of its own (LIGHTMODE 1).
pub fn separates_specular(lights: &GpuLights) -> bool {
    lights.material_specular[3] > 0.5
}

/// Whether that part can be other than 0: a light that computes specular
/// (`GpuLights::specular` w).
pub fn has_specular_part(lights: &GpuLights) -> bool {
    separates_specular(lights) && lights.specular.iter().any(|light| light[3] > 0.5)
}

/// All that is asked of a light set: the four questions above, and what the
/// lit alpha comes from (`opaque_source::lit_alpha_reaches`), as bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Facts([u32; 3]);

impl Facts {
    pub fn of(lights: &GpuLights) -> Facts {
        let answers = [
            is_flat(lights),
            has_point_lights(lights),
            separates_specular(lights),
            has_specular_part(lights),
            lights.material_diffuse[3] > 0.5,
            lights.from_vertex[0] > 0.5,
        ];
        let answers = answers.iter().enumerate().fold(0, |bits, (k, &yes)| bits | (yes as u32) << k);
        Facts([answers, lights.ambient[3].to_bits(), lights.material_ambient[3].to_bits()])
    }
}

/// The kinds of a scene's light sets, each asked once.
pub struct LightKinds {
    /// By light set (1..): its kind; 0: not asked yet.
    of_set: [u8; MAX_LIGHT_SETS + 1],
    /// Kind `k + 1`'s facts.
    facts: [Facts; MAX_LIGHT_SETS],
    count: usize,
}

const _: () = assert!(MAX_LIGHT_SETS < u8::MAX as usize);

impl LightKinds {
    pub const fn new() -> Self {
        LightKinds { of_set: [0; MAX_LIGHT_SETS + 1], facts: [Facts([0; 3]); MAX_LIGHT_SETS], count: 0 }
    }

    /// Before another frame's light sets.
    pub fn forget(&mut self) {
        self.of_set = [0; MAX_LIGHT_SETS + 1];
        self.count = 0;
    }

    /// The kind of light set number `set`, the same for sets of the same
    /// `Facts` and only for those; 0: no light set (0, or `lights` has none).
    #[inline(always)]
    pub fn of<'a>(&mut self, set: u16, lights: impl FnOnce() -> Option<&'a GpuLights>) -> u8 {
        match self.of_set.get(set as usize) {
            Some(0) if set != 0 => lights().map_or(0, |lights| self.ask(set, lights)),
            Some(&kind) => kind,
            None => 0,
        }
    }

    #[inline(never)]
    fn ask(&mut self, set: u16, lights: &GpuLights) -> u8 {
        let facts = Facts::of(lights);
        let known = self.facts[..self.count].iter().position(|known| *known == facts);
        let index = known.unwrap_or_else(|| {
            // (Room for all: a set is asked once, `of_set`.)
            let index = self.count.min(MAX_LIGHT_SETS - 1);
            self.facts[index] = facts;
            self.count = index + 1;
            index
        });
        self.of_set[set as usize] = index as u8 + 1;
        index as u8 + 1
    }
}

impl Default for LightKinds {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opaque_source::lit_alpha_reaches;

    /// Light sets of a few values in every place that could matter.
    fn sets() -> Vec<GpuLights> {
        let mut seed = 0x1234_5678u32;
        let mut value = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            [0.0f32, 0.0, 0.0, -0.0, 0.25, 0.5, 1.0, 1.0][(seed >> 7) as usize % 8]
        };
        (0..MAX_LIGHT_SETS)
            .map(|k| {
                let mut lights = GpuLights::default();
                let used = if k % 3 == 0 { 4 } else { 1 };
                for light in 0..used {
                    lights.to_light[light] = [value(), value(), value(), (k % 7 == 0) as u8 as f32];
                    lights.diffuse[light] = [value(), value(), value(), 0.0];
                    lights.specular[light] = [value(), 0.0, 0.0, value()];
                }
                lights.ambient = [value(), value(), value(), value()];
                lights.emissive = [value(), 0.0, 0.0, value()];
                lights.material_ambient = [value(), 0.0, 0.0, value()];
                lights.material_diffuse = [value(), 0.0, 0.0, value()];
                lights.material_specular = [value(), 0.0, 0.0, value()];
                lights.from_vertex = [value(), value(), 0.0, 0.0];
                lights
            })
            .collect()
    }

    type Answers = ([bool; 4], Vec<bool>);

    fn answers(lights: &GpuLights) -> Answers {
        let alphas = [None, Some(0), Some(1), Some(127), Some(254), Some(255)];
        let reaches = alphas.iter().flat_map(|&lowest| [0u8, 1, 64, 127, 128, 255].map(|target| lit_alpha_reaches(lights, lowest, target)));
        ([is_flat(lights), has_point_lights(lights), separates_specular(lights), has_specular_part(lights)], reaches.collect())
    }

    #[test]
    fn sets_of_one_kind_answer_the_same() {
        let sets = sets();
        let mut kinds = LightKinds::new();
        let of: Vec<u8> = sets.iter().enumerate().map(|(k, lights)| kinds.of(k as u16 + 1, || Some(lights))).collect();
        assert!(of.iter().all(|&kind| kind != 0));
        let mut shared = 0;
        for (a, first) in sets.iter().enumerate() {
            for (b, second) in sets.iter().enumerate().skip(a + 1) {
                assert_eq!(of[a] == of[b], Facts::of(first) == Facts::of(second), "{a} {b}");
                if of[a] == of[b] {
                    assert_eq!(answers(first), answers(second), "{a} {b}");
                    shared += (first != second) as u32;
                }
            }
        }
        assert!(shared > 0, "no two different sets of one kind");
        // Asked once: known without the set from then on.
        for (k, &kind) in of.iter().enumerate() {
            assert_eq!(kinds.of(k as u16 + 1, || panic!("asked again")), kind);
        }
    }

    #[test]
    fn colours_and_directions_make_no_new_kind() {
        let one = GpuLights { ambient: [0.1, 0.2, 0.3, 1.0], ..Default::default() };
        let mut other = one;
        other.ambient = [0.9, 0.2, 0.3, 1.0];
        other.to_light[0] = [0.0, 1.0, 0.0, 0.0];
        other.diffuse[1] = [0.5, 0.5, 0.5, 0.0];
        let mut kinds = LightKinds::new();
        assert_eq!(kinds.of(1, || Some(&one)), kinds.of(2, || Some(&other)));
        // An alpha does.
        other.ambient[3] = 0.5;
        assert_ne!(kinds.of(1, || Some(&one)), kinds.of(3, || Some(&other)));
    }

    #[test]
    fn no_light_set_and_the_next_scene() {
        let lights = GpuLights::default();
        let mut kinds = LightKinds::new();
        assert_eq!(kinds.of(0, || Some(&lights)), 0);
        assert_eq!(kinds.of(5, || None), 0);
        assert_eq!(kinds.of(u16::MAX, || Some(&lights)), 0);
        // (A set that wasn't there is asked again.)
        assert_eq!(kinds.of(5, || Some(&lights)), 1);
        kinds.forget();
        let point = GpuLights { to_light: [[0.0, 0.0, 0.0, 1.0]; 4], ..Default::default() };
        let mut asked = false;
        assert_eq!(kinds.of(5, || { asked = true; Some(&point) }), 1);
        assert!(asked);
    }
}
