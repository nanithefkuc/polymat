//! Structured module bases from approximant, congruence, and interpolation
//! problems.
//!
//! Each submodule solves one constraint family on a
//! [`PolynomialMatrix`](crate::PolynomialMatrix) through shifted weak Popov
//! reduction; the order of the module declarations names them.

pub(crate) mod approximant;
pub(crate) mod congruence;
pub(crate) mod interpolation;

pub use approximant::ApproximantBasis;
pub use congruence::CongruenceCertificate;
pub use interpolation::{InterpolationBasis, InterpolationConstraint, PadeRelation};
