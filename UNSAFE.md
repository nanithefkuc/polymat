# `polymat` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` at the crate root and
owns zero `unsafe`: field and polynomial kernels live upstream in `fgf` and
`poly-ring`. `benches/` contains no `unsafe` either.

The sole surviving `unsafe` residue in the library crate is the trait-mandated
`GlobalAlloc` surface of two test-only counting allocators used to prove
steady-state zero-allocation guarantees. Any new `unsafe` requires a per-item
`#[allow(unsafe_code)]`, an adjacent `SINCE–THUS` safety proof, and an entry
here.

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `CountingAllocator` (`GlobalAlloc`) | Test-only allocation counter proving steady-state zero allocation for public scratch-owning paths. Unchanged pointers and layouts forward to `std::alloc::System`. |
| `tests/slab_zero_alloc.rs`: `CountingAllocator` (`GlobalAlloc`) | Test-only allocation counter proving steady-state zero allocation for slab reduction workspaces. Unchanged pointers and layouts forward to `std::alloc::System`; carries per-item `#[allow(unsafe_code)]`. |

The `external/flint-comp` competitor harness is a separate `publish = false`
development crate with its own workspace, outside the library package; its
system-FLINT FFI calls are not part of this library's unsafe ledger.

`MIRI` is empty: the library owns no `unsafe`, so `just validate miri` reports
and skips.
