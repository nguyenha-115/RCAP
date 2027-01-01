"""E10: các phương pháp so sánh trên đúng mẫu của KB7, sigma = 0,1, ngưỡng ở mức 50%. Mỗi dòng kết quả ghi method và lam.

  python3 e10_compare.py rnpg --jobs 6    # KB13: RNPG với lam = 20, 100, 200 (lam = 50 đã có ở KB8); ghi ../output/KB13/r_rnpg.jsonl
  python3 e10_compare.py poc --jobs 6     # KB28: thuật toán của Satheesh và cs. (poc.py), lam = 50; ghi ../output/KB28/r_poc.jsonl
  python3 e10_compare.py poc --lam 20 100 200 --seeds 2 --out ../output/KB41/r_poc.jsonl    # KB41: các lam khác
"""
import argparse, os, time
from e6_bench import load, problem, pending, execute, key, gen, dense, np
import rnpg, poc


def task(t):
    """một phương pháp, một lam, một mẫu: cả bản thường (xi = 0) và bản siết thêm 2/lam"""
    method, lam, name, i, N, k = t; t0 = time.time(); P, R, U, tau = problem(name, i, .1, .5); M = dense(P); E = dense(load(name)[f'Phat_N{N}'][i, k]) if N else M; res = {}
    for m, safe in ((method, False), (method + '-safe', True)):
        if method == 'rnpg': rnpg.LAM = lam; p = rnpg.rnpg(E, R, U, .1, tau, safe, seed=k)
        else: p = poc.poc(E, R, U, .1, tau, safe, seed=k, lam=lam)
        res[m] = [float(M.ev(c, p, .1, tol=1e-10)[0]) for c in (R, U)]
    return dict(name=name, i=i, N=N, k=k, c=f'{method}-{lam:g}', sigma=.1, level=.5, tau=tau, method=method, lam=lam, res=res, sec=time.time() - t0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('method', choices=['rnpg', 'poc']); ap.add_argument('names', nargs='*')
    ap.add_argument('--lam', type=float, nargs='*'); ap.add_argument('--N', type=int, nargs='*'); ap.add_argument('--seeds', type=int, default=5, help='số mẫu dùng cho mỗi MDP Garnet (các bộ khác luôn dùng cả 5)')
    ap.add_argument('--jobs', type=int, default=max(1, os.cpu_count() - 2)); ap.add_argument('--resume', action='store_true'); ap.add_argument('--out')
    a = ap.parse_args(); kb13 = a.method == 'rnpg'; T = []
    for n in a.names or (['crs', 'queue_L5', 'streaming', 'garnet_S15A20'] if kb13 else sorted(gen.SUITE)):
        for i in range(len(load(n)['P'])):
            for N in a.N or ([1000, 10000] if kb13 else [100, 1000, 10000]):
                for k in range(a.seeds if n.startswith('garnet') else 5): T += [(a.method, l, n, i, N, k) for l in a.lam or ([20., 100., 200.] if kb13 else [50.])]
    out = a.out or (gen.output('KB13', 'r_rnpg.jsonl') if kb13 else gen.output('KB28', 'r_poc.jsonl')); done = pending(out, a.resume)
    T = [t for t in T if key(dict(name=t[2], i=t[3], N=t[4], k=t[5], c=f'{t[0]}-{t[1]:g}', sigma=.1, level=.5)) not in done]
    T.sort(key=lambda t: (t[5], -load(t[2])['P'][0].size)); execute(task, T, out, a.jobs)
