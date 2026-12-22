/// Specifies when a Capability is invalid.
///
/// The value is a wall-clock expiry time in nanoseconds since the unix epoch.
/// `0` (the default) means the capability never expires, which is what every
/// capability minted before expiry was enforced carries -- so those keep
/// working unchanged.
///
/// The kernel enforces this at fault time (`SecurityContext::lookup`): a
/// capability whose expiry has passed grants nothing. If the kernel has no
/// wall clock, every capability *with* an expiry is treated as expired (fail
/// closed); capabilities without one are unaffected.
///
/// Expiry stops new grants. Pages already mapped through a capability stay
/// mapped until something unmaps them; revoking the holding security context
/// (`sys_sctx_revoke`) is what cuts those off immediately.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Revoc {
    inner: u128,
}

impl Revoc {
    /// Create a new `Revoc` that expires at `time` (nanoseconds since the unix
    /// epoch). `0` means never.
    pub fn new(time: u128) -> Self {
        Revoc { inner: time }
    }

    /// A `Revoc` that never expires.
    pub const fn never() -> Self {
        Revoc { inner: 0 }
    }

    /// Expiry in nanoseconds since the unix epoch, or `None` if this never
    /// expires.
    pub fn expires_at(&self) -> Option<u128> {
        (self.inner != 0).then_some(self.inner)
    }

    /// Whether a capability carrying this `Revoc` is still valid at `now`
    /// (nanoseconds since the unix epoch). `now == None` means no wall clock is
    /// available: only a `Revoc` that never expires is valid then.
    pub fn is_valid_at(&self, now: Option<u128>) -> bool {
        match self.expires_at() {
            None => true,
            Some(expiry) => now.is_some_and(|now| now < expiry),
        }
    }

    /// Represents a revocation as an owned array of bytes
    pub fn to_bytes(&self) -> [u8; 16] {
        self.inner.to_le_bytes()
    }
}

impl Default for Revoc {
    fn default() -> Self {
        Self::never()
    }
}

#[cfg(test)]
mod tests {
    use super::Revoc;

    #[test]
    fn never_is_always_valid() {
        assert!(Revoc::never().is_valid_at(None));
        assert!(Revoc::default().is_valid_at(Some(u128::MAX)));
        assert_eq!(Revoc::new(0).expires_at(), None);
    }

    #[test]
    fn expiry_is_exclusive_and_fails_closed_without_a_clock() {
        let r = Revoc::new(1_000);
        assert!(r.is_valid_at(Some(999)));
        assert!(!r.is_valid_at(Some(1_000)));
        assert!(!r.is_valid_at(None));
    }
}
