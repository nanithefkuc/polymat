//! Counting-allocator proof that a warmed slab-backed reduction replay
//! allocates nothing.
//!
//! The test binary holds a single test, so no other thread allocates
//! concurrently with the measured region.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};

use fgf::FiniteField;
use fgf::binary::Rijndael16;
use fgf::extension::Extension;
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;
use polymat::internals::{
    SlabWorkspace, reduce_weak_popov_owned_reference, reduce_weak_popov_slab_scratch,
};

type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SINCE: the counter is a lock-free atomic, `System` accepts concurrent calls,
// and neither `fetch_add` nor the forwarded call can unwind.
// THUS: allocator callbacks race on no shared mutable state and never panic.
// SINCE: every pointer this wrapper releases came from `System` and is
// forwarded with the layout of its allocation.
// THUS: each release matches the allocation that produced the pointer.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    // SINCE: the `GlobalAlloc::alloc` caller supplies a nonzero, valid layout.
    // THUS: forwarding that layout satisfies the `alloc` safety contract.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
        // SINCE: `layout` is the caller's nonzero, valid layout and `System`
        // accepts it unchanged.
        // THUS: `System.alloc` may be called.
        unsafe { System.alloc(layout) }
    }

    // SINCE: the `GlobalAlloc::dealloc` caller supplies a pointer returned by
    // this allocator's `alloc`, with its original layout.
    // THUS: the `dealloc` safety contract holds.
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SINCE: `pointer` was produced by `System.alloc` with `layout`,
        // because `alloc` forwards to `System` without altering either.
        // THUS: `System.dealloc` may be called.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

const SHIFTS: [usize; 4] = [12, 0, 0, 0];

/// 4-by-4 fixture with degree-16 leading entries that collide on column 0
/// under shifts `[12, 0, 0, 0]`, so the reduction repeatedly repacks every
/// column window while it descends the cascade.
const SPEC: [&[u64]; 16] = [
    &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    &[0, 1],
    &[0, 0, 1],
    &[0, 0, 0, 3],
    &[1, 7, 2, 1],
    &[0, 0, 4],
    &[0, 0, 0, 6],
    &[0, 5],
    &[2],
    &[0, 1],
    &[0, 0, 0, 0, 0, 0, 0, 3],
    &[0, 1],
    &[4],
    &[0, 0, 2],
    &[0, 1],
    &[0, 0, 0, 0, 1],
];

fn build_fixture() -> PolynomialMatrix<Gf16> {
    let mut entries = Vec::with_capacity(SPEC.len());
    for coefficients in SPEC {
        let coefficients: Vec<u16> = coefficients.iter().map(|&value| value as u16).collect();
        let coefficients: Vec<fgf::Elem<Gf16>> = coefficients
            .iter()
            .map(|&value| fgf::Elem::<Gf16>::from_raw(value))
            .collect();
        entries.push(Polynomial::from_coefficients(&coefficients).unwrap());
    }
    PolynomialMatrix::from_entries(4, 4, entries).unwrap()
}

/// Builds the input matrix with entry buffers that already retain the
/// reduced entry lengths, so the measured replay writes back without
/// growing any entry.
fn replay_matrix(
    input: &PolynomialMatrix<Gf16>,
    warm: &PolynomialMatrix<Gf16>,
) -> PolynomialMatrix<Gf16> {
    let (rows, columns) = input.shape();
    let mut entries = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        for column in 0..columns {
            let source = input.entry(row, column).unwrap().as_packed();
            let reduced = warm.entry(row, column).unwrap().as_packed().len();
            let mut bytes = Vec::with_capacity(reduced.max(source.len()));
            bytes.extend_from_slice(source);
            entries.push(Polynomial::from_packed(bytes).unwrap());
        }
    }
    PolynomialMatrix::from_entries(rows, columns, entries).unwrap()
}

#[test]
fn warmed_slab_replay_allocates_nothing() {
    let input = build_fixture();
    let mut warm = input.clone();
    let mut workspace = SlabWorkspace::<Gf16>::new();
    reduce_weak_popov_slab_scratch(&mut warm, &SHIFTS, &mut workspace).unwrap();

    let mut reference = input.clone();
    reduce_weak_popov_owned_reference(&mut reference, &SHIFTS).unwrap();
    assert_eq!(warm, reference, "warm run disagrees with the owned reducer");
    assert!(workspace.retained_bytes() > 0, "workspace retained nothing");

    let mut replay = replay_matrix(&input, &warm);
    let before = ALLOCATIONS.load(Ordering::SeqCst);
    reduce_weak_popov_slab_scratch(black_box(&mut replay), &SHIFTS, black_box(&mut workspace))
        .unwrap();
    let allocations = ALLOCATIONS.load(Ordering::SeqCst) - before;
    assert_eq!(
        replay, reference,
        "replay run disagrees with the owned reducer"
    );
    assert_eq!(allocations, 0, "warmed replay allocated");
}
