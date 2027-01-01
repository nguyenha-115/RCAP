"""Sinh dữ liệu cho dự án RCAMDP

Gồm bốn phần:
  1. Bộ chuẩn theo md/benchmark_RCAMDP.md, mục 4: crs, queue, streaming, replacement, garnet, colosseum
  2. Các họ tự dựng của bài: machine, multichain, lb_instance, hard_instance, random_kernel
  3. Ngưỡng tau của ràng buộc và lấy mẫu từ mô hình sinh
  4. Dòng lệnh: xuất ra tệp .npz

Quy ước: phần thưởng R và độ hữu ích U nằm trong [0, 1]; ràng buộc là giá trị bền vững của U >= tau.
Hai cách biểu diễn mô hình chuyển:
  - dày:  P có kích thước (S, A, S)
  - thưa: rows là danh sách S*A phần tử (chỉ số, xác suất), hàng k = s*A + a

Không đổi thứ tự các lệnh gọi rng: các tệp r_*.json phụ thuộc vào thứ tự đó.

Ví dụ:
  python generate.py all                              # toàn bộ bộ chuẩn, lấy mẫu với 5 seed
  python generate.py crs --N 100 300 --reps 20        # tự chọn cỡ mẫu và số seed
  python generate.py crs --N                          # chỉ môi trường, không lấy mẫu
  python generate.py queue --L 50
  python generate.py garnet --S 20 --A 15             # 20 MDP, seed 20..39 như trong bộ chuẩn
  python generate.py garnet --S 10 --A 3 --b 4 --seed 1000 --utility conflict    # Garnet của e4_learn.py
  python generate.py lb --n 32 --sigma 0.0625
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(HERE, '..', 'output')


def output(kb, name):
    """Đường dẫn tệp kết quả của một kịch bản trong md/thuc_nghiem.md: ../output/<kb>/<name>; tạo thư mục nếu chưa có."""
    os.makedirs(os.path.join(OUTPUT, kb), exist_ok=True)
    return os.path.join(OUTPUT, kb, name)


# ---------------------------------------------------------------------------
# 1. Bộ chuẩn (md/benchmark_RCAMDP.md, mục 4), dạng dày
# ---------------------------------------------------------------------------
def _birth_death(up, down):
    """P của chuỗi sinh-tử: từ x lên x+1 với up[x,a], xuống x-1 với down[x,a], còn lại đứng yên."""
    S, A = up.shape
    P = np.zeros((S, A, S))
    x = np.arange(S)
    P[x[:-1], :, x[:-1] + 1] = up[:-1]
    P[x[1:], :, x[1:] - 1] = down[1:]
    P[x, :, x] = 1 - P.sum(-1)
    return P


def crs():
    """Constrained RiverSwim (4.1): 6 trạng thái; hành động 0 bơi trái, 1 bơi phải."""
    S = 6
    up = np.tile([.1, .3], (S, 1)); down = np.tile([.3, .1], (S, 1))
    R = np.zeros((S, 2)); R[0, 0] = .1; R[S - 1, 1] = 1.
    U = np.repeat(1 - np.arange(S)[:, None] / (S - 1), 2, axis=1)
    return _birth_death(up, down), R, U


QUEUE_ACTIONS = [(a, b) for a in (.2, .4, .6, .8) for b in (.4, .5, .6, .7)]   # (phục vụ, luồng vào)
QUEUE_TAU = 1 / 3       # ngưỡng gốc, từ ràng buộc phục vụ -10a + 6 >= 0


def queue(L=5):
    """Hàng đợi một máy phục vụ (4.2): số khách x = 0..L, 16 hành động QUEUE_ACTIONS."""
    a, b = np.array(QUEUE_ACTIONS).T
    S = L + 1
    up = np.tile((1 - a) * b, (S, 1))
    down = np.tile(a * (1 - b), (S, 1)); down[L] = a
    R = np.repeat(1 - np.arange(S)[:, None] / L, len(a), axis=1)
    U = np.clip(np.tile((.8 - a) / .6, (S, 1)), 0, 1)
    return _birth_death(up, down), R, U


def streaming(S=11, rho=.2):
    """Truyền phát video (4.3): bộ đệm 0..10; hành động 0 nhanh (mu = 0,7), 1 chậm (mu = 0,3)."""
    mu = np.array([.7, .3])
    R = np.ones((S, 2)); R[0] = 0
    U = np.tile([0., 1.], (S, 1))
    return _birth_death(np.tile((1 - rho) * mu, (S, 1)), np.tile(rho * (1 - mu), (S, 1))), R, U


def replacement(path=os.path.join(HERE, 'source', 'machine_replacement_mdp.csv')):
    """Thay thế máy (4.4), P lấy từ craam2. r = 1 - (chi phí sửa kỳ vọng)/10; u = 1 - P(hỏng).
    Trong tệp gốc, thưởng -2 và -10 là chi phí sửa, -20 là máy hỏng."""
    with open(path, newline='') as f:
        rows = [(int(d['idstatefrom']), int(d['idaction']), int(d['idstateto']), float(d['probability']), float(d['reward']))
                for d in csv.DictReader(f)]
    S = 1 + max(r[0] for r in rows); A = 1 + max(r[1] for r in rows)
    P = np.zeros((S, A, S)); cost = np.zeros((S, A)); broken = np.zeros((S, A))
    for s, a, s2, p, w in rows:
        P[s, a, s2] += p
        if w == -20:
            broken[s, a] += p
        else:
            cost[s, a] -= p * w
    return P, 1 - cost / 10, 1 - broken


COLOSSEUM = ('riverswim30', 'frozenlake', 'taxi')
COLOSSEUM_NPZ = os.path.join(HERE, 'source', 'colosseum.npz')


def colosseum(name, seed=0, frac=.15, path=COLOSSEUM_NPZ):
    """Phần mở rộng (4.6): P, R do source/export_colosseum.py xuất. Vùng nguy hiểm (u = 0) là 15% trạng thái
    chọn ngẫu nhiên theo seed, loại trừ trạng thái có thưởng cao nhất."""
    with np.load(path) as z:
        P, R = z[name + '_P'], z[name + '_R']
    S, A = R.shape
    best = R.max(1)
    bad = np.random.default_rng(seed).choice(np.nonzero(best < best.max())[0], size=round(frac * S), replace=False)
    U = np.ones((S, A)); U[bad] = 0
    return P, R, U


def garnet(S=10, A=3, b=4, seed=0, utility='conflict'):
    """MDP ngẫu nhiên (4.5): mỗi cặp (s,a) chuyển tới b trạng thái, xác suất ~ Dirichlet(1), r ~ U[0, 1].
    utility='uniform': u ~ U[0, 1], đúng bộ chuẩn (dùng b = 5).
    utility='conflict': u ngược với r, dùng trong các thí nghiệm cũ ở code/."""
    rng = np.random.default_rng(seed)
    P = np.zeros((S, A, S))
    for s in range(S):
        for a in range(A):
            nxt = rng.choice(S, size=b, replace=False)
            P[s, a, nxt] = rng.dirichlet(np.ones(b))
    R = rng.uniform(0, 1, (S, A))
    if utility == 'uniform':
        U = rng.uniform(0, 1, (S, A))
    elif utility == 'conflict':
        U = np.clip(1.0 - R + 0.15 * rng.standard_normal((S, A)), 0, 1)
    else:
        raise ValueError(f'utility phải là uniform hoặc conflict, không phải {utility!r}')
    return P, R, U


# ---------------------------------------------------------------------------
# 2a. Các họ tự dựng, dạng dày
# ---------------------------------------------------------------------------
def machine(S=8):
    """Bảo trì máy: trạng thái 0 (mới) .. S-1 (hỏng); hành động 0 vận hành, 1 bảo dưỡng, 2 thay mới.
    Thưởng là sản lượng; tiện ích bằng 1 khi máy ở vùng an toàn s <= 2."""
    A = 3
    P = np.zeros((S, A, S)); R = np.zeros((S, A)); U = np.zeros((S, A))
    for s in range(S):
        q = min(0.25 + 0.05 * s, 0.9)                       # xác suất mòn thêm khi vận hành
        if s < S - 1:
            P[s, 0, s + 1] += q; P[s, 0, s] += 1 - q; R[s, 0] = 1.0
        else:
            P[s, 0, s] = 1.0; R[s, 0] = 0.0
        P[s, 1, max(s - 1, 0)] += 0.6; P[s, 1, s] += 0.4; R[s, 1] = 0.2      # bảo dưỡng
        P[s, 2, 0] += 0.9; P[s, 2, s] += 0.1; R[s, 2] = 0.0                  # thay mới
        U[s, :] = 1.0 if s <= 2 else 0.0
    return P, R, U


def multichain(S=6, A=2, seed=0):
    """MDP có hai trạng thái hấp thụ (đa chuỗi). Chỉ trả về P, R."""
    rng = np.random.default_rng(seed)
    P = np.zeros((S, A, S))
    for s in range(S):
        for a in range(A):
            if s in (0, S - 1):
                P[s, a, s] = 1.0
            else:
                nxt = rng.choice(S, size=3, replace=False)
                P[s, a, nxt] = rng.dirichlet(np.ones(3))
    R = rng.uniform(0, 1, (S, A))
    R[0, :] = 1.0; R[S - 1, :] = 0.0
    return P, R


def random_kernel(S, A, rng):
    """Mô hình chuyển ngẫu nhiên với số trạng thái kế tiếp cũng ngẫu nhiên (1..S)."""
    P = np.zeros((S, A, S))
    for s in range(S):
        for a in range(A):
            k = rng.integers(1, S + 1)
            nxt = rng.choice(S, k, replace=False)
            P[s, a, nxt] = rng.dirichlet(np.ones(k))
    return P


# ---------------------------------------------------------------------------
# 2b. Họ bài toán khó cho cận dưới (Định lý 6), dạng thưa
# ---------------------------------------------------------------------------
LB0 = 6     # chỉ số của y_0 trong lb_instance


def lb_theta(n, rng):
    """Dấu ẩn theta: n/2 cặp (+1,-1) hoặc (-1,+1), n chẵn."""
    return np.repeat(rng.choice([-1., 1.], n // 2), 2) * np.tile([1., -1.], n // 2)


def lb_q(theta, eps):
    """Phân phối trên n lá, lệch khỏi phân phối đều theo theta."""
    return (1 + eps * theta) / len(theta)


def lb_instance(n, sg, q):
    """Trạng thái m=0,a=1,z=2,z0=3,or=4,ou=5,y_j=6+j,l_j=6+n+j; A=2 (hành động chỉ có tác dụng ở l_j: 0->z0, 1->z).
    Trả về S, A, rows, r, u."""
    S = 2 * n + 6
    m, a, z, z0, o_r, o_u = range(6)
    y = LB0 + np.arange(n)
    l = LB0 + n + np.arange(n)
    row = {}
    row[m] = (np.r_[y, a, m], np.r_[sg * q, sg, 1 - 2 * sg])
    row[a] = (np.r_[z, l, m], np.r_[sg, np.full(n, (1 - sg) / 2 / n), (1 - sg) / 2])
    row[z] = ([z, m], [1 - 2 * sg, 2 * sg])
    row[z0] = ([z0, m], [1 - 2 * sg, 2 * sg])
    row[o_r] = ([m], [1.])
    row[o_u] = ([z], [1.])
    for j in range(n):
        row[y[j]] = ([m, z, l[j]], [sg, .75 - sg, .25])
    rows = []
    for s in range(S):
        rows += [([z0], [1.]), ([z], [1.])] if s >= LB0 + n else [row[s], row[s]]
    r = np.zeros((S, 2)); u = np.zeros((S, 2))
    r[z] = 1; r[z0] = .25
    u[m] = 1; u[z0] = .5; u[y] = .25
    return S, 2, rows, r, u


# ---------------------------------------------------------------------------
# 2c. Bài toán NP-khó dựng từ đồ thị bậc 3 (Định lý 8), dạng thưa
# ---------------------------------------------------------------------------
GR = {      # danh sách kề
    'K4': [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]],
    'K33': [[3, 4, 5]] * 3 + [[0, 1, 2]] * 3,
    'Prism': [[1, 2, 3], [0, 2, 4], [0, 1, 5], [0, 4, 5], [1, 3, 5], [2, 3, 4]],
    'Cube': [[i ^ 1, i ^ 2, i ^ 4] for i in range(8)],
    'Petersen': [[(i + 1) % 5, (i - 1) % 5, i + 5] for i in range(5)]
              + [[i, 5 + (i + 2) % 5, 5 + (i - 2) % 5] for i in range(5)],
}


def hard_instance(nbr, sg):
    """Trạng thái 0=trung tâm, 1=t, 2=w, 3+i = đỉnh i. Trả về S, A, rows, r, u."""
    n = len(nbr); S = n + 3; V = 3 + np.arange(n)
    hub = (np.r_[1, V], np.r_[sg, np.full(n, (1 - sg) / n)])
    wrow = ([1, 0], [sg, 1 - sg])
    rows = [hub, hub] + [([1], [1.])] * 2 + [wrow, wrow]
    for i in range(n):
        rows += [([1, 0], [sg, 1 - sg]),
                 (np.r_[3 + np.array(nbr[i]), 0], np.r_[np.full(3, sg / 3), 1 - sg])]
    r = np.zeros((S, 2)); u = np.zeros((S, 2))
    r[1] = u[1] = 1; u[0] = 1
    r[V, 0] = .75; r[V, 1] = 1; u[V, 0] = .5; u[V, 1] = .25
    return S, 2, rows, r, u


# ---------------------------------------------------------------------------
# Đổi giữa dạng dày và dạng thưa
# ---------------------------------------------------------------------------
def to_rows(P):
    S, A, _ = P.shape
    return [(np.nonzero(P[s, a])[0], P[s, a][P[s, a] > 0]) for s in range(S) for a in range(A)]


def to_dense(S, A, rows):
    P = np.zeros((S * A, S))
    for k, (ix, p) in enumerate(rows):
        np.add.at(P[k], np.asarray(ix), p)
    return P.reshape(S, A, S)


# ---------------------------------------------------------------------------
# 3a. Ngưỡng tau (mục 6: 25%, 50%, 75% của khoảng [u tại tối ưu thưởng, u lớn nhất])
# ---------------------------------------------------------------------------
SIGMAS = (.02, .05, .1)
LEVELS = (.25, .5, .75)


def robust_opt(P, c, sigma, allowed=None, tol=1e-10, maxit=200000):
    """Gain bền vững (TV, bán kính sigma > 0) lớn nhất của c khi chỉ dùng các hành động allowed.
    Trả về gain và mặt nạ các hành động tối ưu. Phép lặp co với hệ số 1 - sigma nên luôn hội tụ."""
    code = os.path.join(HERE, '..', 'code')
    if code not in sys.path:
        sys.path.append(code)
    from rcamdp import robust_backup
    allowed = np.ones(c.shape, bool) if allowed is None else allowed
    h = np.zeros(len(c))
    for _ in range(maxit):
        Q = np.where(allowed, c + robust_backup(P, h, sigma)[0], -np.inf)
        Th = Q.max(1); d = Th - h
        h = Th - Th[0]
        if d.max() - d.min() < tol:
            return .5 * (d.max() + d.min()), Q >= Th[:, None] - 1e-8
    raise RuntimeError('robust_opt không hội tụ')


def u_range(P, R, U, sigma):
    """(u tại tối ưu thưởng, u lớn nhất), đều là giá trị bền vững.
    Nếu nhiều chính sách cùng tối ưu thưởng thì lấy chính sách có u cao nhất."""
    _, opt = robust_opt(P, R, sigma)
    return robust_opt(P, U, sigma, opt)[0], robust_opt(P, U, sigma)[0]


# ---------------------------------------------------------------------------
# 3b. Lấy mẫu: N trạng thái kế tiếp độc lập cho mỗi cặp (s,a)
# ---------------------------------------------------------------------------
def sample_rows(rows, N, rng):
    """Trả về các hàng của mô hình ước lượng (tần suất trong N mẫu)."""
    out = []
    for ix, p in rows:
        p = np.asarray(p, float)
        c = rng.multinomial(N, p / p.sum())
        k = c > 0
        out.append((np.asarray(ix)[k], c[k] / N))
    return out


def sample_dense(P, N, rng):
    """Như sample_rows, nhưng nhận và trả về dạng dày."""
    S, A, _ = P.shape
    return to_dense(S, A, sample_rows(to_rows(P), N, rng))


def leaf_counts(q, sg, N, rng):
    """Số lần mỗi lá xuất hiện trong N mẫu lấy từ trạng thái m (bài toán chọn lá, e3b.py)."""
    return rng.multinomial(N, np.r_[sg * q, 1 - sg])[:len(q)]


# ---------------------------------------------------------------------------
# 4. Xuất ra tệp
# ---------------------------------------------------------------------------
def make(kind, seed=0, **a):
    """Sinh một môi trường dạng dày theo tên lệnh. Trả về P, R, U (multichain không có ràng buộc: U là None)."""
    if kind in COLOSSEUM:
        return colosseum(kind, seed)
    if kind in ('garnet', 'multichain'):
        return (*{'garnet': garnet, 'multichain': multichain}[kind](seed=seed, **a), None)[:3]
    if kind in ('crs', 'queue', 'streaming', 'replacement', 'machine'):
        return globals()[kind](**a)
    if kind == 'lb':
        q = lb_q(lb_theta(a['n'], np.random.default_rng(seed)), a['eps'])
        S, A, rows, R, U = lb_instance(a['n'], a['sigma'], q)
    elif kind == 'hard':
        S, A, rows, R, U = hard_instance(GR[a['graph']], a['sigma'])
    else:
        raise ValueError(f'không có loại môi trường {kind!r}')
    return to_dense(S, A, rows), R, U


# Toàn bộ bộ chuẩn: tên tệp -> (loại, seed của bài đầu tiên, số bài, tham số).
# Hai cỡ Garnet phải khác seed: cùng 300 cặp (s,a) nên cùng seed thì r và u trùng nhau.
SUITE = {
    'crs': ('crs', 0, 1, {}),
    'queue_L5': ('queue', 0, 1, dict(L=5)),
    'queue_L20': ('queue', 0, 1, dict(L=20)),
    'streaming': ('streaming', 0, 1, {}),
    'replacement': ('replacement', 0, 1, {}),
    'garnet_S15A20': ('garnet', 0, 20, dict(S=15, A=20, b=5, utility='uniform')),
    'garnet_S20A15': ('garnet', 20, 20, dict(S=20, A=15, b=5, utility='uniform')),
    **{k: (k, 0, 1, {}) for k in COLOSSEUM},
}


# Lấy mẫu mặc định cho bộ chuẩn (mục 6)
REPS = 5                                        # số seed lấy mẫu mỗi MDP
NS = (100, 300, 1000, 3000, 10000, 30000)       # số mẫu mỗi cặp (s,a)
NS_EXTRA = {k: (100000,) for k in ('crs', 'riverswim30', 'taxi')}
BENCH = {j[0] for j in SUITE.values()}


def default_N(kind):
    return NS + NS_EXTRA.get(kind, ()) if kind in BENCH else ()


def build(kind, seed, count, a, Ns=(), reps=1):
    """Các mảng của một tệp .npz."""
    envs = [make(kind, seed=seed + i, **a) for i in range(count)]
    data = {k: np.stack([e[j] for e in envs]) for j, k in enumerate('PRU') if envs[0][j] is not None}
    if 'U' in data:
        sig = (a['sigma'],) if 'sigma' in a else SIGMAS       # họ lb, hard gắn với một sigma cố định
        rng_u = np.array([[u_range(*e, s) for s in sig] for e in envs])
        data['sigma'] = np.array(sig)
        data['u_opt'], data['u_max'] = rng_u[..., 0], rng_u[..., 1]
        data['level'] = np.array(LEVELS)
        data['tau'] = data['u_opt'][..., None] + data['level'] * (data['u_max'] - data['u_opt'])[..., None]
    if kind == 'queue':
        data['tau_goc'] = np.array(QUEUE_TAU)
    for N in Ns:        # seed [seed của bài, N, lần lặp]
        data[f'Phat_N{N}'] = np.stack([[sample_dense(e[0], N, np.random.default_rng([seed + i, N, k])) for k in range(reps)]
                                       for i, e in enumerate(envs)])
    data['meta'] = np.array(json.dumps(dict(kind=kind, seed=seed, count=count, N=list(Ns), reps=reps, **a)))
    return data


def main(argv=None):
    for f in (sys.stdout, sys.stderr):      # console Windows mặc định không in được tiếng Việt
        if hasattr(f, 'reconfigure'):
            f.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description='Sinh môi trường RCAMDP và lưu ra .npz')
    sub = ap.add_subparsers(dest='kind', required=True)
    par = {}
    for k, h in [('all', 'toàn bộ bộ chuẩn, mỗi bộ một tệp'), ('crs', 'Constrained RiverSwim'),
                 ('queue', 'hàng đợi một máy phục vụ'), ('streaming', 'truyền phát video'), ('replacement', 'thay thế máy'),
                 ('garnet', 'MDP ngẫu nhiên'), *((k, 'mở rộng, từ Colosseum') for k in COLOSSEUM),
                 ('machine', 'bảo trì máy (tự dựng)'), ('multichain', 'MDP đa chuỗi (tự dựng)'),
                 ('lb', 'họ bài toán khó cho cận dưới'), ('hard', 'bài toán NP-khó từ đồ thị bậc 3')]:
        p = par[k] = sub.add_parser(k, help=h)
        p.add_argument('--N', type=int, nargs='*',
                       help='số mẫu mỗi cặp (s,a); mặc định theo mục 6 với bộ chuẩn, không lấy mẫu với các họ khác; '
                            'ghi --N không kèm số để không lấy mẫu')
        p.add_argument('--reps', type=int, default=REPS, help='số seed lấy mẫu cho mỗi N (mặc định %(default)s)')
        p.add_argument('--out', help='thư mục đích; mặc định là data/ cạnh script này' if k == 'all'
                       else 'tệp .npz; mặc định là data/<tên>.npz cạnh script này')
        p.add_argument('--force', action='store_true', help='cho phép ghi đè tệp đã có')
    for k, c in (('garnet', 20), ('multichain', 1), ('lb', 1), *((k, 1) for k in COLOSSEUM)):
        par[k].add_argument('--seed', type=int, help='seed của bài đầu tiên (mặc định như trong bộ chuẩn, nếu không có thì 0)')
        par[k].add_argument('--count', type=int, default=c, help='số bài, dùng seed, seed+1, ... (mặc định %(default)s)')
    for k, S in (('garnet', 15), ('machine', 8), ('multichain', 6)):
        par[k].add_argument('--S', type=int, default=S, help='số trạng thái (mặc định %(default)s)')
    for k, A in (('garnet', 20), ('multichain', 2)):
        par[k].add_argument('--A', type=int, default=A, help='số hành động (mặc định %(default)s)')
    par['queue'].add_argument('--L', type=int, default=5, help='sức chứa (mặc định %(default)s)')
    par['garnet'].add_argument('--b', type=int, default=5, help='số trạng thái kế tiếp mỗi cặp (mặc định %(default)s)')
    par['garnet'].add_argument('--utility', choices=('uniform', 'conflict'), default='uniform',
                               help='uniform: bộ chuẩn; conflict: thí nghiệm cũ')
    par['lb'].add_argument('--n', type=int, default=8, help='số lá (chẵn)')
    par['lb'].add_argument('--eps', type=float, default=.5, help='độ lệch của q')
    par['hard'].add_argument('--graph', choices=list(GR), default='K4')
    for k in ('lb', 'hard'):
        par[k].add_argument('--sigma', type=float, default=1 / 16)
    a = vars(ap.parse_args(argv))
    kind, Ns, reps, out, force = (a.pop(k) for k in ('kind', 'N', 'reps', 'out', 'force'))
    seed, count = a.pop('seed', None), a.pop('count', 1)
    if seed is None:
        seed = next((j[1] for j in SUITE.values() if j[0] == kind and j[3] == a), 0)
    if count < 1 or reps < 1 or any(N < 1 for N in Ns or ()):
        ap.error('--count, --reps và --N phải >= 1')
    if kind == 'queue' and a['L'] < 1:
        ap.error('--L phải >= 1')
    if kind == 'lb' and (a['n'] < 2 or a['n'] % 2):
        ap.error('--n phải là số chẵn >= 2')
    if kind == 'garnet' and not 1 <= a['b'] <= a['S']:
        ap.error('--b phải nằm trong 1..S')
    if kind == 'multichain' and a['S'] < 3:
        ap.error('--S của multichain phải >= 3')

    missing = not os.path.exists(COLOSSEUM_NPZ)
    if kind in COLOSSEUM and missing:
        ap.error(f'thiếu {COLOSSEUM_NPZ}; tạo bằng source/export_colosseum.py')
    if kind == 'all':
        jobs = {os.path.join(out or os.path.join(HERE, 'data'), k + '.npz'): j for k, j in SUITE.items()
                if not (missing and k in COLOSSEUM)}
        if missing:
            print(f'BỎ QUA {", ".join(COLOSSEUM)}: thiếu {COLOSSEUM_NPZ} (tạo bằng source/export_colosseum.py)', file=sys.stderr)
    else:
        name = {'queue': 'queue_L{L}', 'garnet': 'garnet_S{S}A{A}'}.get(kind, kind).format(**a)
        out = out or os.path.join(HERE, 'data', name)
        jobs = {out if out.endswith('.npz') else out + '.npz': (kind, seed, count, a)}
    old = [f for f in jobs if os.path.exists(f)]
    if old and not force:
        ap.error(f'{", ".join(old)} đã tồn tại; thêm --force để ghi đè hoặc chọn --out khác')
    for f, j in jobs.items():
        data = build(*j, default_N(j[0]) if Ns is None else Ns, reps)
        os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True)
        np.savez_compressed(f, **data)
        print(f)
        print('  ' + ', '.join(f'{k} {v.shape}' for k, v in data.items() if k != 'meta'))


if __name__ == '__main__':
    main()
