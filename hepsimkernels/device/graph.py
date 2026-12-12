"""Connected components on the device for small dense graphs (batches of H x H adjacency matrices, H up to a few
hundred): reachability by repeated boolean matrix squaring, ceil(log2 H) matmuls, no data-dependent loop."""
import numpy as np

import jax.numpy as jnp

from ..precision import TF32_EXACT


def closure(A):
    """Reachability [..., H, H] of a symmetric boolean adjacency A [..., H, H] whose diagonal is set for the valid
    nodes. The products are of 0/1 values with sums below 2**24, so they are exact in float32 and in TF32."""
    R = A.astype(jnp.float32)
    for _ in range(int(np.ceil(np.log2(max(A.shape[-1], 2))))):
        R = (jnp.matmul(R, R, precision=TF32_EXACT) > 0).astype(jnp.float32)
    return R > 0


def components(A, valid):
    """Component label per node [..., H]: the smallest node index in its component (jnp.argmax's integer dtype: int64
    with x64 on); -1 where valid is false. A as for closure()."""
    return jnp.where(valid, jnp.argmax(closure(A), axis=-1), -1)
