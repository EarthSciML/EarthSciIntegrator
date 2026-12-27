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
pub(crate) type Rows = Rc<Vec<((usize, usize), f64)>>;

/// Per block of the node's step (one without a convergence per block), the
/// matrix kept for it.
type Kept = Vec<Option<Rows>>;

#[derive(Default)]
pub(crate) struct Node {
    at: Kept,
    next: Kept,
}

thread_local! {
    static KEPT: RefCell<Option<HashMap<String, Node>>> = const { RefCell::new(None) };
}

/// One invocation of a subcycle, or of one group of it. A subcycle inside
/// another has its own; the outer one's is back when it ends.
pub(crate) struct KeptChordScope(Option<HashMap<String, Node>>);

impl KeptChordScope {
    pub(crate) fn enter() -> Self {
        KeptChordScope(KEPT.with(|k| k.replace(Some(HashMap::new()))))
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
        self.each(|n| n.at.clone_from(&n.next));
    }

    /// A run was discarded: what it formed is given up.
    pub(crate) fn discard(&self) {
        self.each(|n| n.next.clone_from(&n.at));
    }

    /// The regime changed, and the solves' equations with it: every solve
    /// forms its own again.
    pub(crate) fn clear(&self) {
        KEPT.with(|k| {
            if let Some(nodes) = k.borrow_mut().as_mut() {
                nodes.clear();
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
        KEPT.with(|k| *k.borrow_mut() = outer);
    }
}

/// The matrices node `id`'s solve starts with, for its `ng` blocks; `None`
/// outside a subcycle or where none is held.
pub(crate) fn held(id: &str, ng: usize) -> Option<Kept> {
    KEPT.with(|k| {
        let k = k.borrow();
        let at = &k.as_ref()?.get(id)?.at;
        (at.len() == ng && at.iter().any(Option::is_some)).then(|| at.clone())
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
pub(crate) fn formed(id: &str, ng: usize, b: usize, rows: Rows) {
    KEPT.with(|k| {
        if let Some(nodes) = k.borrow_mut().as_mut() {
            if !nodes.contains_key(id) {
                nodes.insert(id.to_owned(), Node::default());
            }
            let node = nodes.get_mut(id).expect("inserted above");
            for v in [&mut node.at, &mut node.next] {
                if v.len() != ng {
                    *v = vec![None; ng];
                }
            }
            node.next[b] = Some(rows);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(v: f64) -> Rows {
        Rc::new(vec![((0, 0), v)])
    }

    fn first(id: &str) -> Option<f64> {
        held(id, 2).and_then(|k| k[0].as_ref().map(|r| r[0].1))
    }

    #[test]
    fn a_trial_hands_on_only_what_it_accepts() {
        formed("s", 2, 0, rows(1.0));
        assert!(first("s").is_none(), "outside a subcycle nothing is kept");
        let scope = KeptChordScope::enter();
        formed("s", 2, 0, rows(1.0));
        assert!(first("s").is_none(), "a trial starts with its start's");
        scope.accept();
        assert_eq!(first("s"), Some(1.0));
        formed("s", 2, 0, rows(2.0));
        scope.discard();
        scope.accept();
        assert_eq!(first("s"), Some(1.0));
        {
            let inner = KeptChordScope::enter();
            formed("s", 2, 0, rows(3.0));
            inner.accept();
            assert_eq!(first("s"), Some(3.0));
        }
        assert_eq!(first("s"), Some(1.0));
        scope.clear();
        assert!(first("s").is_none());
        drop(scope);
        assert!(first("s").is_none());
    }
}
