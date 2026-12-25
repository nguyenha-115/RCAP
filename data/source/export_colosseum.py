"""Xuất P, R của ba môi trường Colosseum (mục 4.6 của md/benchmark_RCAMDP.md) ra colosseum.npz.

Chỉ cần chạy lại khi muốn đổi tham số; generate.py đọc thẳng colosseum.npz đã có.
Cần Python 3.9, numpy<1.24, gym<0.26 và kho https://github.com/MichelangeloConserva/Colosseum (MIT):
    python export_colosseum.py <thư mục Colosseum>
"""
import os
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from colosseum.mdp.frozen_lake import FrozenLakeContinuous  # noqa: E402
from colosseum.mdp.river_swim import RiverSwimContinuous  # noqa: E402
from colosseum.mdp.taxi import TaxiContinuous  # noqa: E402

ENVS = {
    'riverswim30': (RiverSwimContinuous, dict(size=30, p_lazy=.1, p_rand=.2), (30, 2)),
    'frozenlake': (FrozenLakeContinuous, dict(size=5, p_lazy=.01, p_frozen=.95, p_rand=.05), (23, 4)),
    'taxi': (TaxiContinuous, dict(size=4, length=1, width=1, space=1, n_locations=3, p_rand=.1, p_lazy=.01), (108, 6)),
}
out = {}
for name, (cls, kw, shape) in ENVS.items():
    mdp = cls(seed=0, make_reward_stochastic=False, randomize_actions=False, **kw)
    P, R = (np.asarray(x, float) for x in mdp.transition_matrix_and_rewards)
    err = abs(P.sum(-1) - 1).max()
    print(name, P.shape, 'R trong [%g, %g]' % (R.min(), R.max()), 'sai số tổng hàng %.1e' % err)
    assert R.shape == shape and P.shape == (*shape, shape[0]), 'khác kích thước trong đặc tả'
    assert err < 1e-5 and P.min() >= 0 and 0 <= R.min() and R.max() <= 1
    out[name + '_P'] = P / P.sum(-1, keepdims=True)      # Colosseum lưu float32
    out[name + '_R'] = R
np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'colosseum.npz'), **out)
