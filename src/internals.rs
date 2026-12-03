//! Re-export-only implementation surface for differential checks and
//! benchmarking.
//!
//! This module exposes the full-rescan scalar reducer control, the owned
//! per-entry weak Popov reduction controls behind
//! [`crate::PolynomialMatrix::reduce_weak_popov`] and
//! [`crate::PolynomialMatrix::reduce_weak_popov_tracked`], the
//! per-constraint scalar approximant control behind
//! [`crate::PolynomialMatrix::approximant_basis`], `leibniz_determinant`,
//! `minor_gcd`, and the reusable and width-parameterized slab reducers.
//! It changes reachability only and carries no compatibility promise. The
//! stable surface is the crate root; `minor_gcd` and these APIs are
//! reachable only through this facade.

pub use crate::basis::approximant::approximant_basis_scalar_reference;
pub use crate::matrix::reference::{
    reduce_weak_popov_owned_reference, reduce_weak_popov_tracked_owned_reference,
};
pub use crate::normal::det::{leibniz_determinant, minor_gcd};
pub use crate::reduction::slab::{
    SlabWorkspace, reduce_weak_popov_slab_scratch, reduce_weak_popov_slab_with_initial_width,
    reduce_weak_popov_tracked_slab_scratch, reduce_weak_popov_tracked_slab_with_initial_width,
};
pub use crate::reduction::weak_popov_basis_reference;
