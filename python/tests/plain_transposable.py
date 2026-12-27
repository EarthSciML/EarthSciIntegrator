"""Steps of the methods with linear systems in plain JAX, for automatic differentiation.

They follow the formulas of spec/methods.md §4 to §6 with dense matrices, which JAX derives from
the right-hand side. They share nothing with the runtime but the coefficient tables.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from earthsci_integrator.tableau import tableau
from plain_implicit import plain_one_stage, plain_sdirk_step


class Solutions:
    """The unknowns of the implicit stages of a run, in order.

    A first run finds them with `plain_implicit`, whose iterations end where the runtime's do. In
    later ones each stage is the exact solution of its equation to first order around the recorded
    one, which is where spec/adjoint.md §4.3 linearizes it.
    """

    def __init__(self):
        self.recorded = False
        self._steps = []

    def of_a_run(self):
        """Return a function from what finds the unknowns of a step to these unknowns."""
        steps = iter(self._steps)

        def of_step(find):
            if self.recorded:
                return next(steps)
            self._steps.append(find())
            return self._steps[-1]

        return of_step


class ImplicitSteps:
    """The steps of one leaf. The last element of a state is the integral of `weights @ u`."""

    def __init__(self, problem, node, weights):
        self.problem, self.node, self.weights = problem, node, jnp.asarray(weights)
        self.table = tableau(node.alg)
        self.own = np.unique([problem.operators[name].writes for name in node.operators])
        family, linearized = self.table.family, node.implicit_solve == "linearized"
        self.iterates = family != "rosenbrock" and not linearized
        if self.iterates:
            step = self._sdirk if family == "sdirk" else self._one_stage
        else:
            step = self._rosenbrock if family == "rosenbrock" else self._linearized
        self._step = jax.jit(step)
        self._slope = jax.jit(self.slope, static_argnums=0)
        self._jacobian = jax.jit(jax.jacfwd(self.slope, 1), static_argnums=0)

    @property
    def parts(self):
        """The explicit and the implicit operators, and the weight of the implicit ones."""
        node, everything = self.node, tuple(self.node.operators)
        if node.imex is not None:
            return tuple(node.imex.explicit), tuple(node.imex.implicit), 1.0
        return everything, everything, node.theta if node.alg == "Theta" else 1.0

    def slope(self, names, x, u, p, t):
        """Return the sum of some operators at the leaf's states `x` in the model state `u`."""
        u = u.at[self.own].set(x)
        total = jnp.zeros_like(u)
        for name in names:
            operator = self.problem.operators[name]
            total = total.at[operator.writes].add(operator.rhs(u, p, t, ()).value)
        return total[self.own]

    def take(self, y, p, t, h, solutions):
        """Return the state after a step."""
        x, u, stages = y[:-1][self.own], y[:-1], ()
        if self.iterates:
            stages = solutions(lambda: self._solved(np.asarray(x), u, p, t, h))
        new, more = self._step(x, u, p, t, h, stages)
        return y.at[self.own].set(new).at[-1].add(more)

    def _solved(self, x, u, p, t, h):
        """Return the unknowns of the implicit stages, found as spec/methods.md §5.2 says."""
        control = self.node.control
        tolerances = np.full(x.size, control.abstol), control.reltol
        explicit, implicit, theta = self.parts

        def part(function, names):
            return lambda x, t: np.asarray(function(names, x, u, p, t))

        f, jacobian = part(self._slope, implicit), part(self._jacobian, implicit)
        if self.table.family == "sdirk":
            made = plain_sdirk_step(
                self.table, f, jacobian, x, t, h, tolerances, adaptive=self.node.dt is None
            )
        elif theta == 0.0:
            return []
        else:
            weight = h if self.node.imex is not None else h * (1.0 - theta)
            first = part(self._slope, explicit)
            made = plain_one_stage(
                lambda x, t: weight * first(x, t), f, jacobian, x, t, h, tolerances, theta
            )
        assert not made.failure
        return made.z

    def _integrand(self, x, u):
        return self.weights @ u.at[self.own].set(x)

    def _exactly(self, f, known, gamma, h, z):
        """Return the solution of z = h f(known + gamma z), given its value `z`."""

        def residual(z):
            return z - h * f(known + gamma * z)

        matrix, left = jax.jacfwd(residual)(z), residual(z)
        zero = left - jax.lax.stop_gradient(left)
        return z - jnp.linalg.solve(jax.lax.stop_gradient(matrix), zero)

    def _sdirk(self, x, u, p, t, h, stages):
        table, stages = self.table, list(stages)
        z, total = [], 0.0
        for i in range(table.stages):
            known = x + sum(table.A[i][j] * z[j] for j in range(i))
            f = partial(self.slope, self.node.operators, u=u, p=p, t=t + table.c[i] * h)
            if i == 0 and table.explicit_first_stage:
                z.append(h * f(x))
                state = x
            else:
                gamma = table.A[i][i]
                z.append(self._exactly(f, known, gamma, h, stages.pop(0)))
                state = known + gamma * z[i]
            total += h * table.b[i] * self._integrand(state, u)
        return x + sum(b * value for b, value in zip(table.b, z, strict=True)), total

    def _one_stage(self, x, u, p, t, h, stages):
        explicit, implicit, theta = self.parts
        weight = 1.0 if self.node.imex is not None else 1.0 - theta
        new = x + h * weight * self.slope(explicit, x, u, p, t)
        if theta != 0.0:
            f = partial(self.slope, implicit, u=u, p=p, t=t + h)
            new = new + theta * self._exactly(f, new, theta, h, stages[0])
        ends = self._integrand(x, u), self._integrand(new, u)
        return new, h * ((1.0 - theta) * ends[0] + theta * ends[1])

    def _linearized(self, x, u, p, t, h, stages):
        _, implicit, _ = self.parts
        jacobian = jax.jacfwd(self.slope, 1)(implicit, x, u, p, t)
        slope = self.slope(self.node.operators, x, u, p, t)
        new = x + jnp.linalg.solve(jnp.eye(x.size) - h * jacobian, h * slope)
        return new, h * self._integrand(new, u)

    def _rosenbrock(self, x, u, p, t, h, stages):
        """Take a step of the system with the integral as one more state."""
        table = self.table

        def f(y, t):
            slope = self.slope(self.node.operators, y[:-1], u, p, t)
            return jnp.append(slope, self._integrand(y[:-1], u))

        y = jnp.append(x, 0.0)
        jacobian, identity = jax.jacfwd(f)(y, t), jnp.eye(y.size)
        by_time = jax.jvp(lambda t: f(y, t), (t,), (1.0,))[1]
        if table.form == "rosenbrock23":
            size = h * table.d
            solve = partial(jnp.linalg.solve, identity - size * jacobian)
            k1 = solve(f(y, t) + size * by_time)
            k2 = solve(f(y + h / 2 * k1, t + h / 2) - k1) + k1
            new = y + h * k2
        else:
            solve = partial(jnp.linalg.solve, identity / (h * table.gamma) - jacobian)
            k = []
            for i in range(table.stages):
                state = y + sum(table.A[i][j] * k[j] for j in range(i))
                coupled = sum(table.C[i][j] / h * k[j] for j in range(i))
                slope = f(state, t + table.c[i] * h)
                k.append(solve(slope + h * table.d[i] * by_time + coupled))
            new = y + sum(b * x for b, x in zip(table.b, k, strict=True))
        return new[:-1], new[-1]
