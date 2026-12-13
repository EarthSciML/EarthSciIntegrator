//! Step-size controllers (spec/methods.md §8): PI (default), I, PID and, for
//! KPP's Rosenbrock methods, KPP's own rule (§8.7, D222).
//!
//! `q` is the factor that divides `h` (OrdinaryDiffEq's convention).

use crate::tableau::{ControllerConstants, Tableau};

/// Which controller a leaf uses (`control.controller`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControllerKind {
    PI,
    I,
    PID,
    /// KPP's own rule (`rosenbrock.f90`), for KPP methods only (spec/methods.md §8.7).
    KPP,
}

/// The controller's error history, part of a leaf's persistent state
/// (spec/methods.md §8.6) and of checkpoints (spec/tape.md §4).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ControllerState {
    /// `E_old` of the PI controller.
    pub eold: f64,
    /// The PID controller's `ε₂`, `ε₃` (previous two accepted steps).
    pub pid_eps: [f64; 2],
    /// Whether the leaf has accepted a step this run (`qmax_first_step` before).
    pub accepted_any: bool,
    /// KPP: the previous attempt was rejected (KPP's `RejectLastH`).
    #[serde(default)]
    pub reject_last: bool,
    /// KPP: the two previous attempts were rejected (KPP's `RejectMoreH`).
    #[serde(default)]
    pub reject_more: bool,
}

/// The outcome of the controller on one step attempt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Decision {
    /// Accept; the proposal for the next step is `h_base * factor`.
    Accept,
    /// Reject; retry with `h_attempted * factor`.
    Reject,
}

/// Controller constants plus the method's orders.
#[derive(Debug, Clone)]
pub struct Controller {
    pub kind: ControllerKind,
    pub beta1: f64,
    pub beta2: f64,
    pub beta3: f64,
    pub gamma: f64,
    pub qmin: f64,
    pub qmax: f64,
    pub qmax_first_step: f64,
    pub qsteady_min: f64,
    pub qsteady_max: f64,
    pub failfactor: f64,
    pub qoldinit: f64,
    pub accept_safety: f64,
    pub order: u32,
    pub embedded_order: u32,
    /// KPP's `FacMin`, `FacMax`, `FacRej`, `FacSafe` and `ros_ELO` (KPP only).
    pub kpp: Option<KppConstants>,
}

/// KPP's step-size constants (spec/methods.md §8.7), from the table's `kpp` entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KppConstants {
    pub fac_min: f64,
    pub fac_max: f64,
    pub fac_rej: f64,
    pub fac_safe: f64,
    pub elo: f64,
}

/// Intermediate values of one evaluation, kept between the decision and the
/// update so the arithmetic is done once.
#[derive(Debug, Clone, Copy)]
pub struct Evaluation {
    pub decision: Decision,
    /// PI: `q11`; I: unused; PID: unused.
    q11: f64,
    /// PI and I: the clamped `q`; PID: `φ`.
    q: f64,
    /// PID: `ε₁`.
    eps1: f64,
}

impl Controller {
    /// The controller for a method's table, or `None` when it has no
    /// error estimate, or when `kind` is KPP and the method is not one of
    /// KPP's (its table has no `kpp` entry).
    pub fn new(kind: ControllerKind, t: &Tableau) -> Option<Self> {
        let c: &ControllerConstants = t.controller.as_ref()?;
        let kpp = t.kpp.as_ref().map(|k| KppConstants {
            fac_min: k.controller.fac_min,
            fac_max: k.controller.fac_max,
            fac_rej: k.controller.fac_rej,
            fac_safe: k.controller.fac_safe,
            elo: k.elo,
        });
        if kind == ControllerKind::KPP && kpp.is_none() {
            return None;
        }
        Some(Controller {
            kind,
            beta1: c.beta1,
            beta2: c.beta2,
            beta3: c.pid_beta3,
            gamma: c.gamma,
            qmin: c.qmin,
            qmax: c.qmax,
            qmax_first_step: c.qmax_first_step,
            qsteady_min: c.qsteady_min,
            qsteady_max: c.qsteady_max,
            failfactor: c.failfactor,
            qoldinit: c.qoldinit,
            accept_safety: c.pid_accept_safety,
            order: t.order,
            embedded_order: t.embedded_order.unwrap_or(t.order),
            kpp,
        })
    }

    /// A fresh controller state (spec/methods.md §8.2: `E_old` starts at
    /// `qoldinit`; §8.4: `ε₂ = ε₃ = 1`).
    pub fn initial_state(&self) -> ControllerState {
        ControllerState {
            eold: self.qoldinit,
            pid_eps: [1.0, 1.0],
            accepted_any: false,
            reject_last: false,
            reject_more: false,
        }
    }

    fn qmax_now(&self, s: &ControllerState) -> f64 {
        if s.accepted_any {
            self.qmax
        } else {
            self.qmax_first_step
        }
    }

    /// Evaluates the controller on a finite scaled error `e` (spec/methods.md §8.1–§8.4).
    pub fn evaluate(&self, s: &ControllerState, e: f64) -> Evaluation {
        match self.kind {
            ControllerKind::PI => {
                // OrdinaryDiffEqCore src/integrators/controllers.jl:805-843:
                // q11 = E^β1; q = q11 / E_old^β2; q = clamp(q/γ, 1/qmax, 1/qmin).
                // spec/methods.md §8.2 writes q11/(E_old^β2 γ); we divide in
                // OrdinaryDiffEq's order, which the formula does not fix.
                let qmax = self.qmax_now(s);
                let q11 = e.powf(self.beta1);
                let mut q = q11 / s.eold.powf(self.beta2);
                q = (1.0 / qmax).max((1.0 / self.qmin).min(q / self.gamma));
                if e == 0.0 {
                    q = 1.0 / qmax;
                }
                Evaluation {
                    decision: if e <= 1.0 {
                        Decision::Accept
                    } else {
                        Decision::Reject
                    },
                    q11,
                    q,
                    eps1: 0.0,
                }
            }
            ControllerKind::I => {
                let qmax = self.qmax_now(s);
                let expo = 1.0 / (self.embedded_order as f64 + 1.0);
                let qtmp = e.powf(expo) / self.gamma;
                let mut q = (1.0 / qmax).max((1.0 / self.qmin).min(qtmp));
                if e == 0.0 {
                    q = 1.0 / qmax;
                }
                Evaluation {
                    decision: if e <= 1.0 {
                        Decision::Accept
                    } else {
                        Decision::Reject
                    },
                    q11: 0.0,
                    q,
                    eps1: 0.0,
                }
            }
            ControllerKind::KPP => {
                // rosenbrock.f90:631-633: Fac = MIN(FacMax, MAX(FacMin,
                // FacSafe/Err**(ONE/ros_ELO))); E = 0 gives FacMax. `q` holds
                // Fac, the factor that MULTIPLIES h.
                let k = self.kpp.expect("KPP controller has KPP constants");
                let fac = k
                    .fac_max
                    .min(k.fac_min.max(k.fac_safe / e.powf(1.0 / k.elo)));
                Evaluation {
                    decision: if e <= 1.0 {
                        Decision::Accept
                    } else {
                        Decision::Reject
                    },
                    q11: 0.0,
                    q: fac,
                    eps1: 0.0,
                }
            }
            ControllerKind::PID => {
                let k = self.order.min(self.embedded_order) as f64 + 1.0;
                let ep = e.max(f64::EPSILON);
                let eps1 = 1.0 / ep;
                let mut phi = eps1.powf(self.beta1 / k)
                    * s.pid_eps[0].powf(self.beta2 / k)
                    * s.pid_eps[1].powf(self.beta3 / k);
                phi = 1.0 + (phi - 1.0).atan();
                Evaluation {
                    decision: if phi >= self.accept_safety {
                        Decision::Accept
                    } else {
                        Decision::Reject
                    },
                    q11: 0.0,
                    q: phi,
                    eps1,
                }
            }
        }
    }

    /// Updates the history after an accepted step and returns the proposed
    /// next size from `h_base`, the size of the step just taken (shortened if it
    /// landed on a stop; D61, spec/methods.md §8.6), before rounding and clamping.
    pub fn accept(&self, s: &mut ControllerState, ev: &Evaluation, e: f64, h_base: f64) -> f64 {
        let out = match self.kind {
            ControllerKind::PI | ControllerKind::I => {
                let mut q = ev.q;
                if self.qsteady_min <= q && q <= self.qsteady_max {
                    q = 1.0;
                }
                if self.kind == ControllerKind::PI {
                    s.eold = e.max(self.qoldinit);
                }
                h_base / q
            }
            ControllerKind::PID => {
                let mut phi = ev.q;
                let inv = 1.0 / phi;
                if self.qsteady_min <= inv && inv <= self.qsteady_max {
                    phi = 1.0;
                }
                s.pid_eps[1] = s.pid_eps[0];
                s.pid_eps[0] = ev.eps1;
                h_base * phi
            }
            ControllerKind::KPP => {
                // rosenbrock.f90:640-648: Hnew = H*Fac, no larger than H right
                // after a rejection; both rejection flags cleared.
                let mut hn = h_base * ev.q;
                if s.reject_last {
                    hn = hn.min(h_base);
                }
                s.reject_last = false;
                s.reject_more = false;
                hn
            }
        };
        s.accepted_any = true;
        out
    }

    /// The new size for a rejection, without advancing the controller history.
    /// A singular iteration matrix uses this with a synthetic error of 2 (§8.5).
    pub fn rejection_size(&self, s: &ControllerState, ev: &Evaluation, h: f64) -> f64 {
        match self.kind {
            ControllerKind::PI => h / (1.0 / self.qmin).min(ev.q11 / self.gamma),
            ControllerKind::I => h / ev.q,
            ControllerKind::PID => h * ev.q,
            ControllerKind::KPP => {
                // rosenbrock.f90:650-656: Hnew = H*Fac, or H*FacRej from the
                // third rejection in a row on.
                let k = self.kpp.expect("KPP controller has KPP constants");
                if s.reject_more {
                    h * k.fac_rej
                } else {
                    h * ev.q
                }
            }
        }
    }

    /// The new size after a step of size `h` was rejected by its error
    /// estimate. Only KPP's rule keeps rejection history in `s`.
    pub fn reject(&self, s: &mut ControllerState, ev: &Evaluation, h: f64) -> f64 {
        let hn = self.rejection_size(s, ev, h);
        if self.kind == ControllerKind::KPP {
            s.reject_more = s.reject_last;
            s.reject_last = true;
        }
        hn
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tableau::tableau;

    #[test]
    fn pi_accepts_and_grows() {
        let c = Controller::new(ControllerKind::PI, tableau("Tsit5").unwrap()).unwrap();
        let mut s = c.initial_state();
        let ev = c.evaluate(&s, 0.5);
        assert_eq!(ev.decision, Decision::Accept);
        let h = c.accept(&mut s, &ev, 0.5, 0.1);
        let q = (0.5f64.powf(0.14) / 1e-4f64.powf(0.08)) / 0.9;
        assert_eq!(h, 0.1 / q.clamp(1.0 / 10000.0, 5.0));
        assert_eq!(s.eold, 0.5);
        assert!(s.accepted_any);
        let ev = c.evaluate(&s, 4.0);
        assert_eq!(ev.decision, Decision::Reject);
        let hr = c.reject(&mut s, &ev, 0.1);
        assert_eq!(hr, 0.1 / (5.0f64).min(4.0f64.powf(0.14) / 0.9));
    }

    #[test]
    fn kpp_rule() {
        // rosenbrock.f90's rule on KPP_Rodas3 (ros_ELO = 3).
        let t = tableau("KPP_Rodas3").unwrap();
        assert!(Controller::new(ControllerKind::KPP, tableau("Rodas3").unwrap()).is_none());
        let c = Controller::new(ControllerKind::KPP, t).unwrap();
        let mut s = c.initial_state();
        let fac = |e: f64| 6.0f64.min(0.2f64.max(0.9 / e.powf(1.0 / 3.0)));
        // An accepted step grows by Fac, at most 6.
        let ev = c.evaluate(&s, 0.5);
        assert_eq!(ev.decision, Decision::Accept);
        assert_eq!(c.accept(&mut s, &ev, 0.5, 0.6), 0.6 * fac(0.5));
        let ev = c.evaluate(&s, 0.0);
        assert_eq!(c.accept(&mut s, &ev, 0.0, 1.0), 6.0);
        // Three rejections in a row: Fac, Fac, then FacRej.
        let ev = c.evaluate(&s, 8.0);
        assert_eq!(ev.decision, Decision::Reject);
        assert_eq!(c.reject(&mut s, &ev, 1.0), fac(8.0));
        assert_eq!(c.reject(&mut s, &ev, 1.0), fac(8.0));
        assert_eq!(c.reject(&mut s, &ev, 1.0), 0.1);
        assert!(s.reject_last && s.reject_more);
        // After a rejection an accepted step does not grow, and the flags clear.
        let ev = c.evaluate(&s, 0.01);
        assert_eq!(c.accept(&mut s, &ev, 0.01, 2.0), 2.0);
        assert!(!s.reject_last && !s.reject_more);
        let ev = c.evaluate(&s, 0.01);
        assert_eq!(c.accept(&mut s, &ev, 0.01, 2.0), 2.0 * fac(0.01));
    }

    #[test]
    fn pid_limiter() {
        let c = Controller::new(ControllerKind::PID, tableau("Tsit5").unwrap()).unwrap();
        let s = c.initial_state();
        let ev = c.evaluate(&s, 1e-30);
        assert!(ev.q < 1.0 + std::f64::consts::FRAC_PI_2);
        let ev = c.evaluate(&s, 1e30);
        assert_eq!(ev.decision, Decision::Reject);
    }
}
