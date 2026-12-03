use fgf::{FiniteField, binary};

pub type Gf8B = FiniteField<2, 8, binary::Polynomial<{ binary::AES }>>;
