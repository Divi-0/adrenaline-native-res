//! Answers kept by what they were worked out from (`WORDS` words): a small
//! table without chains, where a new answer takes the place of another with
//! the same hash. All of it is forgotten at once, without touching the places.

/// A hash of `words` whose top bits depend on all of them.
#[inline(always)]
pub fn hash(words: impl IntoIterator<Item = u32>) -> u32 {
    words.into_iter().fold(0, |hash: u32, word| (hash.rotate_left(5) ^ word).wrapping_mul(0x9E37_79B1))
}

#[derive(Clone, Copy)]
struct Place<const WORDS: usize, V> {
    /// The table's `round` it was kept in; 0: never.
    round: u32,
    words: [u32; WORDS],
    value: V,
}

/// `PLACES`: a power of two.
pub struct Kept<const WORDS: usize, const PLACES: usize, V> {
    round: u32,
    places: [Place<WORDS, V>; PLACES],
}

impl<const WORDS: usize, const PLACES: usize, V: Copy> Kept<WORDS, PLACES, V> {
    /// An empty table (`value`: what its places hold meanwhile, never given out).
    pub const fn new(value: V) -> Self {
        assert!(PLACES.is_power_of_two() && PLACES > 1);
        Kept { round: 1, places: [Place { round: 0, words: [0; WORDS], value }; PLACES] }
    }

    pub fn forget(&mut self) {
        self.round = self.round.wrapping_add(1);
        if self.round == 0 {
            // (Once in 2^32 times: the places' rounds would count again.)
            self.places.iter_mut().for_each(|place| place.round = 0);
            self.round = 1;
        }
    }

    #[inline(always)]
    fn place(hash: u32) -> usize {
        (hash >> (32 - PLACES.trailing_zeros())) as usize % PLACES
    }

    /// The answer kept for `words` (`hash`: of them, or of anything that is
    /// the same whenever they are the same).
    #[inline(always)]
    pub fn find(&self, hash: u32, words: &[u32; WORDS]) -> Option<&V> {
        self.find_by(hash, |kept| kept.iter().zip(words).all(|(a, b)| a == b))
    }

    /// `find` with the caller's own comparison: `same` is asked about the
    /// words kept at `hash`'s place.
    #[inline(always)]
    pub fn find_by(&self, hash: u32, same: impl FnOnce(&[u32; WORDS]) -> bool) -> Option<&V> {
        let place = &self.places[Self::place(hash)];
        (place.round == self.round && same(&place.words)).then_some(&place.value)
    }

    pub fn keep(&mut self, hash: u32, words: [u32; WORDS], value: V) {
        self.places[Self::place(hash)] = Place { round: self.round, words, value };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Table = Kept<3, 8, u32>;

    fn of(words: [u32; 3]) -> u32 {
        hash(words)
    }

    #[test]
    fn finds_only_the_same_words() {
        let mut table = Table::new(0);
        let words = [1, 2, 3];
        assert_eq!(table.find(of(words), &words), None);
        table.keep(of(words), words, 7);
        assert_eq!(table.find(of(words), &words), Some(&7));
        for word in 0..3 {
            for bit in 0..32 {
                let mut other = words;
                other[word] ^= 1 << bit;
                // Whatever place it would go to: also asked at this one.
                assert_eq!(table.find(of(other), &other), None);
                assert_eq!(table.find(of(words), &other), None);
            }
        }
    }

    #[test]
    fn a_new_answer_takes_the_place() {
        let mut table = Table::new(0);
        table.keep(5, [1, 1, 1], 1);
        table.keep(5, [2, 2, 2], 2);
        assert_eq!(table.find(5, &[1, 1, 1]), None);
        assert_eq!(table.find(5, &[2, 2, 2]), Some(&2));
    }

    #[test]
    fn forgets_everything() {
        let mut table = Table::new(0);
        table.keep(5, [0; 3], 1);
        table.forget();
        assert_eq!(table.find(5, &[0; 3]), None);
        // Also all zeros in a place never used.
        assert_eq!(table.find(0, &[0; 3]), None);
        table.keep(5, [0; 3], 2);
        table.round = u32::MAX;
        table.forget();
        assert_eq!((table.round, table.find(5, &[0; 3])), (1, None));
    }

    #[test]
    fn objects_by_matrix_camera_and_lights() {
        use crate::frame::RawTransform;
        let object = RawTransform { world: [[1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 6.0], [0.0, 0.0, 1.0, 7.0]], camera: 1, light_set: 2, inputs_change: 3, lighting_change: 4, lighting_key: 5 };
        // Its bookkeeping doesn't matter.
        let again = RawTransform { inputs_change: 9, lighting_change: 9, lighting_key: 9, ..object };
        assert!(object.same_object(&again) && object.object_hash() == again.object_hash());
        let mut others = vec![RawTransform { camera: 0, ..object }, RawTransform { light_set: 0, ..object }];
        for at in 0..12 {
            let mut other = object;
            // (Also 0 against -0, which a float comparison takes for the same.)
            other.world[at / 4][at % 4] = -other.world[at / 4][at % 4];
            others.push(other);
        }
        assert!(others.iter().all(|other| !object.same_object(other) && object.object_hash() != other.object_hash()));
        let mut nan = object;
        nan.world[0][0] = f32::NAN;
        assert!(nan.same_object(&nan.clone()));
    }

    #[test]
    fn every_hash_has_a_place() {
        let mut table = Table::new(0);
        for hash in [0, 1, 0x1FFF_FFFF, 0x2000_0000, 0x8000_0000, u32::MAX] {
            table.keep(hash, [hash; 3], hash);
            assert_eq!(table.find(hash, &[hash; 3]), Some(&hash));
        }
    }

    #[test]
    fn the_hash_reaches_its_top_bits_from_every_word() {
        let places = |word: usize| {
            let mut seen = std::collections::HashSet::new();
            for value in 0..64u32 {
                let mut words = [9, 9, 9];
                words[word] = value;
                seen.insert(of(words) >> 24);
            }
            seen.len()
        };
        assert!((0..3).all(|word| places(word) > 48));
    }
}
