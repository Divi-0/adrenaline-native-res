//! Four i32 lanes, a NEON register on the Vita (`texgen_run::F4`'s counterpart for whole
//! numbers and masks).

use crate::texgen_run::F4;

/// Four i32 lanes; as a mask: all bits or none.
#[cfg(target_arch = "arm")]
#[derive(Clone, Copy)]
pub(crate) struct I4(core::arch::arm::int32x4_t);

// Safe throughout: the Vita's Cortex-A9 has NEON (the target enables it).
#[cfg(target_arch = "arm")]
impl I4 {
    #[inline(always)]
    pub(crate) fn splat(value: i32) -> I4 {
        unsafe { I4(core::arch::arm::vdupq_n_s32(value)) }
    }

    /// `as i32`: cut toward zero, held at the ends, NaN 0.
    #[inline(always)]
    pub(crate) fn cut(of: F4) -> I4 {
        unsafe { I4(core::arch::arm::vcvtq_s32_f32(of.0)) }
    }

    /// Where `of` is no NaN.
    #[inline(always)]
    pub(crate) fn numbers(of: F4) -> I4 {
        use core::arch::arm::{vceqq_f32, vreinterpretq_s32_u32};
        unsafe { I4(vreinterpretq_s32_u32(vceqq_f32(of.0, of.0))) }
    }

    /// 1 where the byte at `at` has no bit of `mask`, else 0.
    #[inline(always)]
    pub(crate) unsafe fn one_where_no_bit(at: [*const u8; 4], mask: u8) -> I4 {
        use core::arch::arm::{vadd_u8, vdup_n_u8, vget_low_u16, vld1_lane_u8, vmovl_u16, vmovl_u8, vreinterpretq_s32_u32, vtst_u8};
        let v = vld1_lane_u8::<0>(at[0], vdup_n_u8(0));
        let v = vld1_lane_u8::<1>(at[1], v);
        let v = vld1_lane_u8::<2>(at[2], v);
        let v = vld1_lane_u8::<3>(at[3], v);
        // (All ones with a bit: + 1 is 0.)
        let ones = vadd_u8(vtst_u8(v, vdup_n_u8(mask)), vdup_n_u8(1));
        I4(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(ones)))))
    }

    #[inline(always)]
    pub(crate) fn add(self, other: I4) -> I4 {
        unsafe { I4(core::arch::arm::vaddq_s32(self.0, other.0)) }
    }

    #[inline(always)]
    pub(crate) fn min(self, other: I4) -> I4 {
        unsafe { I4(core::arch::arm::vminq_s32(self.0, other.0)) }
    }

    #[inline(always)]
    pub(crate) fn max(self, other: I4) -> I4 {
        unsafe { I4(core::arch::arm::vmaxq_s32(self.0, other.0)) }
    }

    /// Where self > `than`.
    #[inline(always)]
    pub(crate) fn above(self, than: I4) -> I4 {
        use core::arch::arm::{vcgtq_s32, vreinterpretq_s32_u32};
        unsafe { I4(vreinterpretq_s32_u32(vcgtq_s32(self.0, than.0))) }
    }

    #[inline(always)]
    pub(crate) fn and(self, other: I4) -> I4 {
        unsafe { I4(core::arch::arm::vandq_s32(self.0, other.0)) }
    }

    /// `yes` where this mask is set, else `no`.
    #[inline(always)]
    pub(crate) fn select(self, yes: I4, no: I4) -> I4 {
        use core::arch::arm::{vbslq_s32, vreinterpretq_u32_s32};
        unsafe { I4(vbslq_s32(vreinterpretq_u32_s32(self.0), yes.0, no.0)) }
    }

    /// `>> by`, the floor.
    #[inline(always)]
    pub(crate) fn shift_right(self, by: i32) -> I4 {
        use core::arch::arm::{vdupq_n_s32, vshlq_s32};
        unsafe { I4(vshlq_s32(self.0, vdupq_n_s32(-by))) }
    }

    /// Lane by lane `[a, b]` (their low 16 bits) into the four pairs at `out`.
    #[inline(always)]
    pub(crate) unsafe fn store_pairs(a: I4, b: I4, out: *mut [i16; 2]) {
        use core::arch::arm::{int16x4x2_t, vmovn_s32, vst2_s16};
        vst2_s16(out as *mut i16, int16x4x2_t(vmovn_s32(a.0), vmovn_s32(b.0)));
    }
}

/// Four i32 lanes; as a mask: all bits or none.
#[cfg(not(target_arch = "arm"))]
#[derive(Clone, Copy)]
pub(crate) struct I4([i32; 4]);

#[cfg(not(target_arch = "arm"))]
impl I4 {
    pub(crate) fn splat(value: i32) -> I4 {
        I4([value; 4])
    }

    pub(crate) fn cut(of: F4) -> I4 {
        I4(of.lanes().map(|lane| lane as i32))
    }

    pub(crate) fn numbers(of: F4) -> I4 {
        I4(of.lanes().map(|lane| -(!lane.is_nan() as i32)))
    }

    pub(crate) unsafe fn one_where_no_bit(at: [*const u8; 4], mask: u8) -> I4 {
        I4(at.map(|at| (*at & mask == 0) as i32))
    }

    fn zip(self, other: I4, f: impl Fn(i32, i32) -> i32) -> I4 {
        I4(core::array::from_fn(|lane| f(self.0[lane], other.0[lane])))
    }

    pub(crate) fn add(self, other: I4) -> I4 {
        self.zip(other, i32::wrapping_add)
    }

    pub(crate) fn min(self, other: I4) -> I4 {
        self.zip(other, i32::min)
    }

    pub(crate) fn max(self, other: I4) -> I4 {
        self.zip(other, i32::max)
    }

    pub(crate) fn above(self, than: I4) -> I4 {
        self.zip(than, |a, b| -((a > b) as i32))
    }

    pub(crate) fn and(self, other: I4) -> I4 {
        self.zip(other, |a, b| a & b)
    }

    pub(crate) fn select(self, yes: I4, no: I4) -> I4 {
        I4(core::array::from_fn(|lane| if self.0[lane] != 0 { yes.0[lane] } else { no.0[lane] }))
    }

    pub(crate) fn shift_right(self, by: i32) -> I4 {
        I4(self.0.map(|lane| lane >> by))
    }

    pub(crate) unsafe fn store_pairs(a: I4, b: I4, out: *mut [i16; 2]) {
        (out as *mut [[i16; 2]; 4]).write_unaligned(core::array::from_fn(|lane| [a.0[lane] as i16, b.0[lane] as i16]));
    }
}
