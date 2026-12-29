"""Finding the size of a trial that just reaches a regime switch (spec/methods.md §18.6).

A location brackets the smallest size at which a trial has switched. It knows the sizes tried,
and for each the value `phi` of the switching functions, which is positive before the switch and
negative past it. The trials themselves are the caller's.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..time_arithmetic import eps, landing_tolerance

LOCATION_SHARE = 1e-8
"""The share of a trial that bounds the fine tolerance, that an event trial ends past its switch,
and that the run after a start on a threshold takes."""

LEAST_SPACINGS = 4.0
"""The least location tolerance, and the least such run, in spacings of the times there."""

MOST_ITERATES = 200


def location_tolerance(a: jax.Array, h: jax.Array, reltol: float) -> jax.Array:
    """Return the width at which the bracket of one switch, in a trial of size `h` from `a`, is
    narrow enough: the share `reltol` of the trial."""
    return jnp.maximum(_least_tolerance(a, h), reltol * h)


def fine_tolerance(a: jax.Array, h: jax.Array, reltol: float) -> jax.Array:
    """Return the width to which a bracket is narrowed when several switches are in it."""
    most = jnp.minimum(landing_tolerance(jnp, a, a + h), LOCATION_SHARE * h)
    fine = jnp.maximum(_least_tolerance(a, h), most)
    return jnp.minimum(fine, location_tolerance(a, h, reltol))


def _least_tolerance(a: jax.Array, h: jax.Array) -> jax.Array:
    return LEAST_SPACINGS * eps(jnp, jnp.maximum(jnp.abs(a), jnp.abs(a + h)))


def size_past(switched: jax.Array, h: jax.Array, fine: jax.Array) -> jax.Array:
    """Return the size that is a margin past the `switched` end of a bracket, at most `h`."""
    return jnp.minimum(h, switched + jnp.maximum(LOCATION_SHARE * h, fine))


def entering_size(a: jax.Array, h: jax.Array) -> jax.Array:
    """Return the size of the run that finds the regimes entered from a threshold at `a`, before
    a trial of size `h`."""
    return jnp.maximum(LOCATION_SHARE * h, _least_tolerance(a, h))


class LocationCounts(NamedTuple):
    """The work of locating the regime switches of `subcycle` nodes (spec/methods.md §18.6)."""

    switches: jax.Array | int = 0
    """Those located."""
    sliding: jax.Array | int = 0
    """Trials accepted although a regime switched, one that the event before had switched."""
    iterates: jax.Array | int = 0
    """The sizes tried."""
    margins: jax.Array | int = 0
    """The runs past a located switch."""

    def with_more(self, **more: jax.Array | int) -> "LocationCounts":
        return self._replace(**{name: getattr(self, name) + n for name, n in more.items()})


class Point(NamedTuple):
    """A size tried."""

    x: jax.Array
    """f64"""
    phi: jax.Array
    """f64: NaN where it is not usable: not finite, zero, or of the other side's sign."""


class Location(NamedTuple):
    """The bracket of a switch, `lo` before it and `hi` past it, and how it was found."""

    lo: Point
    hi: Point
    before_lo: Point
    """The end that `lo` replaced last and that had a usable `phi`. NaN if there was none."""
    before_hi: Point
    coarse: jax.Array
    """f64: the `location_tolerance`."""
    fine: jax.Array
    """f64: the `fine_tolerance`."""
    tolerance: jax.Array
    """f64: the one of the two that the sizes to try are chosen by."""
    several: jax.Array
    """bool: whether several thresholds are crossed at `hi`."""
    close: jax.Array
    """bool: whether the run a margin past `hi` crossed another one."""
    at_start: jax.Array
    """bool: whether to try `tolerance` itself next, for a switch at the start of the trial."""
    monitored: jax.Array
    """bool: whether switching functions tell where the switch is."""
    misled: jax.Array
    """bool: whether one had the sign of the other side at a size tried."""
    iterates: jax.Array
    """int32"""
    width_before: jax.Array
    """f64: the bracket's width one iterate ago."""
    width_two_before: jax.Array

    @classmethod
    def of(
        cls,
        h: jax.Array,
        coarse: jax.Array,
        fine: jax.Array,
        phi_start: jax.Array,
        phi_end: jax.Array,
        *,
        monitored: jax.Array,
        several: jax.Array,
    ) -> "Location":
        """Return the location of a switch in a trial of size `h`."""
        nan = jnp.float64(jnp.nan)
        none = Point(nan, nan)
        return cls(
            lo=Point(jnp.float64(0.0), _usable(phi_start, jnp.bool_(False), monitored)),
            hi=Point(h, _usable(phi_end, jnp.bool_(True), monitored)),
            before_lo=none,
            before_hi=none,
            coarse=coarse,
            fine=fine,
            tolerance=coarse,
            several=several,
            close=jnp.bool_(False),
            at_start=~monitored,
            monitored=monitored,
            misled=jnp.bool_(False),
            iterates=jnp.int32(0),
            width_before=nan,
            width_two_before=nan,
        )

    @property
    def width(self) -> jax.Array:
        return self.hi.x - self.lo.x

    @property
    def found(self) -> jax.Array:
        """Whether the bracket is as narrow as what is in it asks for."""
        return self.width <= jnp.where(self.several | self.close, self.tolerance, self.coarse)

    @property
    def goes_on(self) -> jax.Array:
        """Whether another size is to be tried."""
        return ~self.found & (self.iterates < MOST_ITERATES)

    @property
    def is_fine(self) -> jax.Array:
        """Whether the bracket is too narrow to tell switches in it apart."""
        return self.width <= self.fine

    def tightened(self, which: jax.Array) -> "Location":
        """Return the location with the fine tolerance, if `which` holds."""
        return self._replace(
            tolerance=jnp.where(which, self.fine, self.tolerance),
            at_start=jnp.where(which, self.lo.x == 0.0, self.at_start),
        )

    def without_doubt(self) -> "Location":
        """Return the location with the fine tolerance if the bracket has been found at the
        other one and holds several switches."""
        return self.tightened(self.found & self.several & ~self.is_fine)

    def closer(self) -> "Location":
        """Return the location after the run a margin past `hi` crossed another threshold."""
        return self._replace(close=jnp.bool_(True)).tightened(jnp.bool_(True))

    def next_size(self) -> jax.Array:
        """Return the next size to try."""
        lo, hi, tolerance, n = self.lo.x, self.hi.x, self.tolerance, self.iterates
        stalled = (n >= 2) & (self.width > 0.5 * self.width_two_before)
        secant = self._secant()
        follows = self.monitored & ~self.misled & ~stalled & jnp.isfinite(secant)
        split = jnp.where((lo > 0.0) & (hi > 4.0 * lo), jnp.sqrt(lo * hi), 0.5 * (lo + hi))
        x = jnp.select(
            [
                self.at_start,
                # A switch without monitors is often at the start of the trial, or at its end.
                ~self.monitored & (n == 1) & (lo > 0.0),
                follows,
            ],
            [tolerance, hi - tolerance, secant],
            split,
        )
        return jnp.minimum(jnp.maximum(x, lo + 0.25 * tolerance), hi - 0.25 * tolerance)

    def _secant(self) -> jax.Array:
        """Return the zero of the line through two sizes, or NaN if they do not give one between
        the ends of the bracket."""
        # A comparison with NaN is false, so an end without a usable value is not `b` unless
        # neither has one, and then the result is NaN.
        from_hi = (jnp.abs(self.hi.phi) < jnp.abs(self.lo.phi)) | jnp.isnan(self.lo.phi)
        b, c, before = jax.tree.map(
            lambda x, y: jnp.where(from_hi, x, y),
            (self.hi, self.lo, self.before_hi),
            (self.lo, self.hi, self.before_lo),
        )
        a = jax.tree.map(lambda x, y: jnp.where(jnp.isnan(before.phi), x, y), c, before)
        x = b.x - b.phi * (b.x - a.x) / (b.phi - a.phi)
        toward = jnp.where(c.x > b.x, 1.0, -1.0)
        inside = (toward * (x - b.x) > 0.0) & (toward * (c.x - x) >= 0.0)
        nearest = 0.5 * self.tolerance
        near_c = c.x - toward * nearest
        moved = jnp.where(toward * (x - b.x) < nearest, b.x + toward * nearest, x)
        moved = jnp.where(toward * (c.x - moved) < nearest, near_c, moved)
        return jnp.where(inside, moved, jnp.nan)

    def tried(
        self, x: jax.Array, switched: jax.Array, phi: jax.Array, several: jax.Array
    ) -> "Location":
        """Return the location after a trial of size `x`, which had `switched` or not, and which
        crossed `several` thresholds or not."""
        opposite = self.monitored & jnp.where(switched, phi > 0.0, phi < 0.0)
        opposite = opposite & jnp.isfinite(phi)
        point = Point(x, _usable(phi, switched, self.monitored))

        def moved(end: Point, before: Point, moves: jax.Array) -> tuple[Point, Point]:
            keeps = moves & ~jnp.isnan(end.phi)
            return (
                jax.tree.map(lambda new, old: jnp.where(moves, new, old), point, end),
                jax.tree.map(lambda new, old: jnp.where(keeps, new, old), end, before),
            )

        lo, before_lo = moved(self.lo, self.before_lo, ~switched)
        hi, before_hi = moved(self.hi, self.before_hi, switched)
        return self._replace(
            lo=lo,
            hi=hi,
            before_lo=before_lo,
            before_hi=before_hi,
            several=jnp.where(switched, several, self.several),
            at_start=jnp.bool_(False),
            misled=self.misled | opposite,
            iterates=self.iterates + 1,
            width_before=self.width,
            width_two_before=self.width_before,
        )


def _usable(phi: jax.Array, switched: jax.Array, monitored: jax.Array) -> jax.Array:
    own_side = jnp.where(switched, phi < 0.0, phi > 0.0)
    return jnp.where(monitored & jnp.isfinite(phi) & own_side, phi, jnp.nan)
