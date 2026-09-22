import jax.numpy as jnp
import numpy as np

from robayesed.policy import Tanh


def test_inverse_preserves_interior_actions_near_bounds():
    actions = jnp.array([-0.999999, -0.99999, 0.0, 0.99999, 0.999999])
    bijector = Tanh()
    np.testing.assert_allclose(bijector.inverse(actions), np.arctanh(np.asarray(actions, dtype=np.float64)), rtol=2e-6)
    np.testing.assert_allclose(bijector.forward(bijector.inverse(actions)), actions, atol=1.2e-7)


def test_saturated_actions_have_finite_inverse_and_log_jacobian():
    inverse, log_jacobian = Tanh().inverse_and_log_det(jnp.array([-1.0, 1.0]))
    assert jnp.all(jnp.isfinite(inverse))
    assert jnp.all(jnp.isfinite(log_jacobian))
