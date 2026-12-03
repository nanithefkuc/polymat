//! Polynomial matrices and finitely generated row modules over Fq\[x\].
//!
//! The owned [`PolynomialMatrix`] holds explicit m-by-n row-major normalized
//! polynomial entries with checked construction and staged arithmetic. The
//! public reducer operates on caller-owned polynomial rows or indexed,
//! slab-backed bases. It preserves the generated row module and produces
//! shifted weak Popov form without imposing a storage representation.
//!
//! Matrix methods provide kernels, membership witnesses, exact solving,
//! canonical Popov forms, structured module bases, and normal forms. Field
//! arithmetic comes from `fgf`; scalar polynomial arithmetic composes
//! `poly-ring`. Ordinary field matrices belong to `gfm`, while consuming
//! engines own interpolation geometry and decoding decisions.
//!
//! The crate forbids unsafe code. Polynomial operations dispatch through
//! `fgf`'s SIMD tiers when the `simd` feature is enabled; without default
//! features it uses `no_std` plus `alloc`, and field arithmetic inherits
//! the variable-time behavior of `fgf`. Secret material requires a separate
//! audit.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]

extern crate alloc;

mod approximant;
mod congruence;
mod error;
mod interpolation;
mod kernel;
mod matrix;
mod normal;
mod popov;
mod reduction;
mod slab;

#[cfg(feature = "internals")]
pub mod internals;

pub use approximant::ApproximantBasis;
pub use congruence::CongruenceCertificate;
pub use error::ReduceError;
pub use interpolation::{InterpolationBasis, InterpolationConstraint, PadeRelation};
pub use kernel::{ExactSolution, MembershipWitness};
pub use matrix::{MatrixError, PolynomialMatrix, ShiftPreparation};
pub use normal::{HermiteForm, SmithForm};
pub use reduction::{
    PopovLeadingTerm, WeakPopovBasis, WeakPopovRow, WeakPopovScratch, weak_popov,
    weak_popov_basis_scratch, weak_popov_scratch,
};
