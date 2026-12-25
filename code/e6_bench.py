"""E6: RCAP trên bộ chuẩn (md/benchmark_RCAMDP.md), dùng các mẫu Phat_N* đã lưu trong ../data/data/*.npz.

  python3 e6_bench.py                          # mọi bộ, sigma = 0,1, tau ở mức 50%
  python3 e6_bench.py crs taxi --sigma 0.05 --level 0.25 --jobs 4
  python3 e6_bench.py --summary                # chỉ in bảng từ kết quả đã có
  python3 e6_bench.py --refs 48                # tính lại tham chiếu: 48 nhóm x 12 điểm khởi đầu mỗi MDP, ghi ../data/r_ref.jsonl

Mỗi dòng của ../data/r_bench.jsonl là một lần chạy; chạy lại lệnh thì chỉ tính các dòng còn thiếu.
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')     # song song theo tiến trình
import argparse, glob, json, multiprocessing, time
from functools import lru_cache
from rc import *
from e4_learn import lp_camdp, etaN, practical

DATA = os.path.join(gen.HERE, 'data')
METHODS = ['relaxed', 'strict', 'strict-th', 'nonrob', 'rob-unc']


@lru_cache(None)
def load(name):
    with np.load(os.path.join(DATA, name + '.npz')) as z: return {k: z[k] for k in z.files}


def problem(name, i, sg, lv):
    z = load(name); a = np.nonzero(np.isclose(z['sigma'], sg))[0]; b = np.nonzero(np.isclose(z['level'], lv))[0]
    if not (len(a) and len(b)): raise SystemExit(f'{name}: không có tau cho sigma={sg}, level={lv}')
    return z['P'][i], z['R'][i], z['U'][i], float(z['tau'][i, a[0], b[0]])


def run(task):
    name, i, N, k, sg, lv = task; t = time.time()
    P, R, U, tau = problem(name, i, sg, lv); S, A = R.shape; M = dense(P)
    out = dict(name=name, i=i, N=N, k=k, sigma=sg, level=lv, tau=tau)
    if N == 0:                                              # lời giải tham chiếu, biết đúng P
        g = M.plan(R, U, sg, tau, T=800, starts=48, seed=999); ix, w, ok = best_mix(g[0], g[1], tau); j, _ = best_single(g[0], g[1], tau)
        return dict(out, OPT=float(np.dot(w, g[0][ix])), OPTst=float(g[0][j]), ok=bool(ok), sec=time.time() - t)
    E = dense(load(name)[f'Phat_N{N}'][i, k])
    def true(pis, w): return [float(sum(a * M.ev(c, p, sg, tol=1e-10)[0] for a, p in zip(w, pis))) for c in (R, U)]
    ends = E.ends(R, U, sg); umax = E.ev(U, ends[1], sg)[0]
    g0 = E.plan(R, U, sg, tau, T=600, starts=20, seed=k); H = min(g0[3], 1 / sg); res = {}
    for m, d_ in (('relaxed', 0.), ('strict', H * practical(S, A, N)), ('strict-th', H * etaN(S, A, N))):
        if d_ and umax < tau + d_ - 1e-6: pis, w, ok = [ends[1]], [1.], False      # chắc chắn vô nghiệm: chính sách an toàn nhất
        else:
            g = g0                                          # các lần chạy rải mục tiêu và hai đầu mút không phụ thuộc ngưỡng: dùng lại, chỉ thêm phần nhắm ngưỡng mới
            if d_: g = [np.concatenate(q) for q in zip(g0[:3], E.plan(R, U, sg, tau + d_, T=600, starts=10, seed=k, tails=False, spread=False)[:3])]
            ix, w, ok = best_mix(g[0], g[1], tau + d_); pis = [g[2][j] for j in ix]
        res[m] = [*true(pis, w), bool(ok)]
    pi = lp_camdp(E, R, U, tau); res['nonrob'] = [np.nan, np.nan, False] if pi is None else [*true([pi], [1.]), True]
    res['rob-unc'] = [*true([ends[0]], [1.]), True]
    return dict(out, H=H, res=res, sec=time.time() - t)


def run_ref(task):
    """Một nhóm 12 điểm khởi đầu, biết đúng P. Nhóm chẵn nhắm vào tau; nhóm lẻ nhắm vào các mức rải đều giữa g_u của
    chính sách tối ưu r và g_u lớn nhất, vì hai chính sách của lời giải luân phiên thường không nằm sát tau.
    Bước học lần lượt là 1, 10, 100: với thưởng nhỏ (FrozenLake), bước 1 đi quá chậm."""
    name, i, c, sg, lv = task; t = time.time(); eta = (1., 10., 100.)[c // 2 % 3]; P, R, U, tau = problem(name, i, sg, lv); M = dense(P); target = tau
    if c % 2:
        lo, hi = [M.ev(U, p, sg)[0] for p in M.ends(R, U, sg)]; n, q, x = c // 2 + 1, .5, 0.
        while n: x += q * (n & 1); n >>= 1; q /= 2                                  # dãy van der Corput
        target = lo + x * (hi - lo)
    g = M.plan(R, U, sg, target, T=800, starts=12, eta=eta, seed=1000 + c, tails=c == 0); f = frontier(g[0], g[1]); j, ok = best_single(g[0], g[1], tau)
    return dict(name=name, i=i, c=c, sigma=sg, level=lv, target=target, eta=eta, gr=g[0][f].tolist(), gu=g[1][f].tolist(), single=float(g[0][j]) if ok else None, sec=time.time() - t)


def better_refs(rows, path):
    """thay OPT, OPTst bằng giá trị tốt nhất giữa tham chiếu cũ và các nhóm trong r_ref.jsonl"""
    pts, one = {}, {}
    for r in read(path):
        k = r['name'], r['i'], r['sigma']; pts.setdefault(k, []).append((r['gr'], r['gu']))
        if r['single'] is not None: k += r['level'],; one[k] = max(one.get(k, -9), r['single'])
    out = []
    for r in rows:
        k = r['name'], r['i'], r['sigma']
        if r['N'] == 0 and k in pts:
            gr, gu = [np.concatenate([p[j] for p in pts[k]]) for j in (0, 1)]; ix, w, ok = best_mix(gr, gu, r['tau'])
            st = max(r['OPTst'], one.get((*k, r['level']), -9)); r = dict(r, OPT=max(r['OPT'], st, float(np.dot(w, gr[ix])) if ok else -9), OPTst=st)
        out.append(r)
    return out


def read(path):
    rows = []
    if os.path.exists(path):
        for l in open(path):
            try: rows.append(json.loads(l))
            except ValueError: pass                         # dòng cuối bị cắt khi dừng giữa chừng
    return rows


def summary(rows, sg, lv):
    rows = [r for r in rows if r['sigma'] == sg and r['level'] == lv]
    ref = {(r['name'], r['i']): r for r in rows if r['N'] == 0}
    print(f'sigma={sg}, mức tau={lv}. Mỗi ô: khoảng cách tối ưu | vi phạm trung bình | % lần vi phạm > 0,005 | % vô nghiệm')
    for name in sorted({r['name'] for r in rows}):
        O = [r for r in ref.values() if r['name'] == name]
        print(f'\n{name}: {len(O)} MDP, tau {np.mean([r["tau"] for r in O]):.3f}, tham chiếu {np.mean([r["OPT"] for r in O]):.4f}, một chính sách {np.mean([r["OPTst"] for r in O]):.4f}')
        for m in METHODS:
            line = f'  {m:9s}'
            for N in sorted({r['N'] for r in rows if r['name'] == name} - {0}):
                X = [r for r in rows if r['name'] == name and r['N'] == N and (name, r['i']) in ref]
                gap = np.array([ref[name, r['i']]['OPT'] - r['res'][m][0] for r in X]); vi = np.array([max(0, r['tau'] - r['res'][m][1]) for r in X])
                line += f'  N={N}: {gap.mean():.4f}|{vi.mean():.4f}|{100 * (vi > .005).mean():.0f}|{100 * np.mean([not r["res"][m][2] for r in X]):.0f}'
            print(line)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*', help='tên tệp trong ../data/data, bỏ trống là tất cả')
    ap.add_argument('--sigma', type=float, default=.1); ap.add_argument('--level', type=float, default=.5)
    ap.add_argument('--jobs', type=int, default=max(1, os.cpu_count() - 2)); ap.add_argument('--out', default=os.path.join(gen.HERE, 'r_bench.jsonl'))
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--refs', type=int, default=0, metavar='C', help='chỉ tính lại tham chiếu với C nhóm 12 điểm khởi đầu mỗi MDP')
    ap.add_argument('--refs-out', default=os.path.join(gen.HERE, 'r_ref.jsonl'))
    a = ap.parse_args(); rows = read(a.out)
    if a.refs:
        done = {(r['name'], r['i'], r['c'], r['sigma'], r['level']) for r in read(a.refs_out)}
        names = a.names or sorted(os.path.basename(f)[:-4] for f in glob.glob(DATA + '/*.npz'))
        tasks = [t for n in names for i in range(len(load(n)['P'])) for c in range(a.refs) if (t := (n, i, c, a.sigma, a.level)) not in done]
        tasks.sort(key=lambda t: -load(t[0])['P'][0].size); print(len(tasks), 'nhóm,', a.jobs, 'tiến trình', flush=True); t0 = time.time()
        with multiprocessing.Pool(a.jobs) as pool, open(a.refs_out, 'a') as f:
            for j, r in enumerate(pool.imap_unordered(run_ref, tasks), 1):
                f.write(json.dumps(r) + '\n'); f.flush()
                if j % 100 == 0: print(f'{j}/{len(tasks)}  {time.time() - t0:.0f}s', flush=True)
    elif not a.summary:
        names = a.names or sorted(os.path.basename(f)[:-4] for f in glob.glob(DATA + '/*.npz'))
        done = {(r['name'], r['i'], r['N'], r['k'], r['sigma'], r['level']) for r in rows}; tasks = []
        for n in names:
            z = load(n)
            if 'tau' not in z: raise SystemExit(f'{n} không có ràng buộc')
            for i in range(len(z['P'])):
                problem(n, i, a.sigma, a.level)
                tasks += [(n, i, 0, 0, a.sigma, a.level)] + [(n, i, int(q[6:]), k, a.sigma, a.level) for q in z if q.startswith('Phat_N') for k in range(z[q].shape[1])]
        tasks = [t for t in tasks if t not in done]; tasks.sort(key=lambda t: (-load(t[0])['P'][0].size, t[2]))      # việc nặng trước
        print(len(tasks), 'lần chạy,', a.jobs, 'tiến trình', flush=True); t0 = time.time()
        with multiprocessing.Pool(a.jobs) as pool, open(a.out, 'a') as f:
            for j, r in enumerate(pool.imap_unordered(run, tasks), 1):
                f.write(json.dumps(r) + '\n'); f.flush(); rows.append(r)
                if j % 50 == 0: print(f'{j}/{len(tasks)}  {time.time() - t0:.0f}s', flush=True)
    summary(better_refs(rows, a.refs_out), a.sigma, a.level)
