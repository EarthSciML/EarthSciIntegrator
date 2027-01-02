//! The Jacobians of `newton.chord: "subcycle"` (spec/methods.md §15.3,
//! D310): each solve node's last formed rows, block by block and unscaled,
//! kept over one invocation of the subcycle around it (of one group of a
//! grouped one).
//!
//! Every solve of a trial starts with the matrices held at the trial's
//! start, `at`; those its runs form go to `next`, which an accepted trial
//! hands on and a discarded run gives up.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// A block's rows of `G_z`, unscaled.
type Rows = Vec<((usize, usize), f64)>;

/// Per block of the node's step (one without a convergence per block), the
/// matrix kept for it.
type Kept = Vec<Option<Rc<Rows>>>;

#[derive(Default)]
pub(crate) struct Node {
    at: Kept,
    next: Kept,
}

type Nodes = HashMap<String, Node>;

thread_local! {
    static KEPT: RefCell<Option<Nodes>> = const { RefCell::new(None) };
    /// What the scopes that ended leave to the next: their nodes, which hold
    /// no matrix, and the memory of the matrices.
    static SPARE: RefCell<(Vec<Nodes>, Vec<Rc<Rows>>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Puts `new` in the place of a matrix, whose memory is kept if no one else
/// holds it.
fn put(place: &mut Option<Rc<Rows>>, new: Option<Rc<Rows>>) {
    if let Some(mut old) = std::mem::replace(place, new) {
        if Rc::get_mut(&mut old).is_some() {
            SPARE.with(|s| s.borrow_mut().1.push(old));
        }
    }
}

/// Makes `to` hold the matrices of `from`.
fn hand_on(to: &mut Kept, from: &Kept) {
    if to.len() != from.len() {
        empty(to);
        to.resize(from.len(), None);
    }
    for (to, from) in to.iter_mut().zip(from) {
        put(to, from.clone());
    }
}

fn empty(kept: &mut Kept) {
    kept.iter_mut().for_each(|place| put(place, None));
}

fn empty_all(nodes: &mut Nodes) {
    for node in nodes.values_mut() {
        empty(&mut node.at);
        empty(&mut node.next);
    }
}

/// One invocation of a subcycle, or of one group of it. A subcycle inside
/// another has its own; the outer one's is back when it ends.
pub(crate) struct KeptChordScope(Option<Nodes>);

impl KeptChordScope {
    pub(crate) fn enter() -> Self {
        let nodes = SPARE.with(|s| s.borrow_mut().0.pop()).unwrap_or_default();
        KeptChordScope(KEPT.with(|k| k.replace(Some(nodes))))
    }

    fn each(&self, f: impl FnMut(&mut Node)) {
        KEPT.with(|k| {
            if let Some(nodes) = k.borrow_mut().as_mut() {
                nodes.values_mut().for_each(f);
            }
        });
    }

    /// A substep or a trial was taken: the next one starts with the
    /// matrices its runs left.
    pub(crate) fn accept(&self) {
        self.each(|n| hand_on(&mut n.at, &n.next));
    }

    /// A run was discarded: what it formed is given up.
    pub(crate) fn discard(&self) {
        self.each(|n| hand_on(&mut n.next, &n.at));
    }

    /// The regime changed, and the solves' equations with it: every solve
    /// forms its own again.
    pub(crate) fn clear(&self) {
        KEPT.with(|k| {
            if let Some(nodes) = k.borrow_mut().as_mut() {
                empty_all(nodes);
            }
        });
    }
}

/// The matrices of one invocation, by solve node.
pub(crate) type Invocation = HashMap<String, Node>;

/// Exchanges the calling thread's kept matrices with `parked`, those of a
/// lane that is not running: a batch does so before and after a lane's code.
pub(crate) fn swap(parked: &mut Option<Invocation>) {
    KEPT.with(|k| std::mem::swap(&mut *k.borrow_mut(), parked));
}

impl Drop for KeptChordScope {
    fn drop(&mut self) {
        let outer = self.0.take();
        if let Some(mut ended) = KEPT.with(|k| k.replace(outer)) {
            empty_all(&mut ended);
            SPARE.with(|s| s.borrow_mut().0.push(ended));
        }
    }
}

/// Gives `each` the matrices node `id`'s solve starts with, for its `ng`
/// blocks; none outside a subcycle or where none is held.
pub(crate) fn held(id: &str, ng: usize, mut each: impl FnMut(usize, &[((usize, usize), f64)])) {
    KEPT.with(|k| {
        let k = k.borrow();
        let Some(node) = k.as_ref().and_then(|k| k.get(id)) else {
            return;
        };
        if node.at.len() == ng {
            for (b, rows) in node.at.iter().enumerate() {
                if let Some(rows) = rows {
                    each(b, rows);
                }
            }
        }
    })
}

/// Whether a solve of node `id` starts with a kept matrix.
pub(crate) fn any(id: &str) -> bool {
    KEPT.with(|k| {
        let k = k.borrow();
        let node = k.as_ref().and_then(|k| k.get(id));
        node.is_some_and(|n| n.at.iter().any(Option::is_some))
    })
}

/// Block `b` of node `id` formed `rows` in the run in progress.
pub(crate) fn formed(id: &str, ng: usize, b: usize, rows: &[((usize, usize), f64)]) {
    KEPT.with(|k| {
        if let Some(nodes) = k.borrow_mut().as_mut() {
            if !nodes.contains_key(id) {
                nodes.insert(id.to_owned(), Node::default());
            }
            let node = nodes.get_mut(id).expect("inserted above");
            for v in [&mut node.at, &mut node.next] {
                if v.len() != ng {
                    empty(v);
                    v.resize(ng, None);
                }
            }
            // The rows of the run before, if it alone holds them.
            put(&mut node.next[b], None);
            let spare = SPARE.with(|s| s.borrow_mut().1.pop());
            let mut kept = spare.unwrap_or_default();
            let own = Rc::get_mut(&mut kept).expect("no one else holds spare rows");
            own.clear();
            own.extend_from_slice(rows);
            node.next[b] = Some(kept);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(v: f64) -> Rows {
        vec![((0, 0), v)]
    }

    fn first(id: &str) -> Option<f64> {
        let mut first = None;
        held(id, 2, |b, rows| {
            if b == 0 {
                first = Some(rows[0].1);
            }
        });
        first
    }

    #[test]
    fn a_trial_hands_on_only_what_it_accepts() {
        formed("s", 2, 0, &rows(1.0));
        assert!(first("s").is_none(), "outside a subcycle nothing is kept");
        let scope = KeptChordScope::enter();
        formed("s", 2, 0, &rows(1.0));
        assert!(first("s").is_none(), "a trial starts with its start's");
        scope.accept();
        assert_eq!(first("s"), Some(1.0));
        formed("s", 2, 0, &rows(2.0));
        scope.discard();
        scope.accept();
        assert_eq!(first("s"), Some(1.0));
        {
            let inner = KeptChordScope::enter();
            formed("s", 2, 0, &rows(3.0));
            inner.accept();
            assert_eq!(first("s"), Some(3.0));
        }
        assert_eq!(first("s"), Some(1.0));
        scope.clear();
        assert!(first("s").is_none());
        drop(scope);
        assert!(first("s").is_none());
    }

    #[test]
    fn a_scope_leaves_its_memory_and_no_matrix_to_the_next() {
        let spare = || SPARE.with(|s| (s.borrow().0.len(), s.borrow().1.len()));
        let step = || {
            let scope = KeptChordScope::enter();
            assert!(!any("s") && first("s").is_none());
            for v in [1.0, 2.0] {
                formed("s", 2, 0, &rows(v));
                formed("s", 2, 1, &rows(v));
                scope.accept();
            }
            formed("s", 2, 0, &rows(3.0));
            scope.discard();
            assert_eq!(first("s"), Some(2.0));
        };
        step();
        let after_one = spare();
        step();
        assert_eq!(spare(), after_one);
        assert_eq!(after_one.0, 1);
    }
}
