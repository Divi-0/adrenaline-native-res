//! A reserve lent out until its owner needs it.
//!
//! Sony's emulator takes 2 MiB of CDRAM (the GPU's own memory) when a PSP
//! game starts a movie; without them the game hangs for good. Kept free
//! always, they are missing where the GPU needs them most: the depth of a
//! frame drawn in several scenes is stored and loaded several times (Need
//! for Speed's race: 1.4 of 38 ms more in main memory). So the reserve is
//! lent to one user, the display thread, and called back by the thread about
//! to make a movie's decoder.
//!
//! Both sides write their own flag first and then read the other's, so one of
//! them always sees the other: either the owner waits for the loan to come
//! back, or nothing is lent.

use core::sync::atomic::{AtomicBool, Ordering::SeqCst};

pub struct Loan {
    /// The owner needs its reserve.
    called: AtomicBool,
    /// The borrower has it (or is about to take it).
    lent: AtomicBool,
}

impl Default for Loan {
    fn default() -> Self {
        Self::new()
    }
}

impl Loan {
    pub const fn new() -> Self {
        Loan { called: AtomicBool::new(false), lent: AtomicBool::new(false) }
    }

    /// Borrower: takes the reserve with `take` unless its owner needs it;
    /// None if so, if it is lent already or if `take` found nothing.
    pub fn borrow<T>(&self, take: impl FnOnce() -> Option<T>) -> Option<T> {
        if self.lent.load(SeqCst) {
            return None;
        }
        self.lent.store(true, SeqCst);
        let taken = if self.called.load(SeqCst) { None } else { take() };
        if taken.is_none() {
            self.lent.store(false, SeqCst);
        }
        taken
    }

    /// Borrower: to be given back now (`give_back` once it is free again).
    pub fn is_called_back(&self) -> bool {
        self.lent.load(SeqCst) && self.called.load(SeqCst)
    }

    /// Borrower: the reserve is free again.
    pub fn give_back(&self) {
        self.lent.store(false, SeqCst);
    }

    pub fn is_lent(&self) -> bool {
        self.lent.load(SeqCst)
    }

    /// Owner: calls the reserve back; nothing is lent until `release`.
    /// The reserve is there once `is_lent` is false.
    pub fn call(&self) {
        self.called.store(true, SeqCst);
    }

    /// Owner: it has what it needed (or needs nothing any more).
    pub fn release(&self) {
        self.called.store(false, SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lent_reserve_comes_back_before_its_owner_goes_on() {
        let loan = Loan::new();
        assert_eq!(loan.borrow(|| Some(7)), Some(7));
        assert!(loan.is_lent() && !loan.is_called_back());
        loan.call();
        assert!(loan.is_called_back());
        loan.give_back();
        assert!(!loan.is_lent() && !loan.is_called_back());
        // Not lent again while the movie's decoder is being made.
        assert_eq!(loan.borrow(|| -> Option<u32> { unreachable!() }), None);
        assert!(!loan.is_lent());
        loan.release();
        assert_eq!(loan.borrow(|| Some(8)), Some(8));
    }

    #[test]
    fn nothing_is_lent_twice_or_without_memory() {
        let loan = Loan::new();
        assert_eq!(loan.borrow(|| None::<u32>), None);
        assert!(!loan.is_lent());
        assert_eq!(loan.borrow(|| Some(1)), Some(1));
        assert_eq!(loan.borrow(|| -> Option<u32> { unreachable!() }), None);
        assert!(loan.is_lent());
    }

    /// A call that comes while the borrower takes the memory waits for it.
    #[test]
    fn a_call_during_the_taking_sees_the_loan() {
        let loan = Loan::new();
        let taken = loan.borrow(|| {
            loan.call();
            assert!(loan.is_lent());
            Some(1)
        });
        assert_eq!(taken, Some(1));
        assert!(loan.is_called_back());
    }
}
