"""E7: RCAP chặt với khoản siết nhân hệ số kappa: ngưỡng tau + kappa * H * practical(S, A, N). kappa = 1 là bản 'strict' của e6_bench.py.

  python3 e7_tighten.py                 # mọi bộ, sigma = 0,1, tau ở mức 50%
  python3 e7_tighten.py crs --jobs 4
  python3 e7_tighten.py --sigma 0.02 0.05 0.1 --level 0.25 0.5 0.75 --skip 0.1,0.5 --out ../output/KB10/r_tight.jsonl     # KB10; kịch bản khác thì ghi vào thư mục của kịch bản đó

Dùng đúng mẫu, seed và bộ lập kế hoạch của e6_bench.py. Mỗi dòng của ../output/KB9/r_tight.jsonl là một lần chạy.
Chạy lại lệnh thì tính lại và ghi đè các dòng tương ứng (chỉ thay khi đã chạy xong); --resume để chạy tiếp lần chạy bị ngắt.
  full : như 'strict', có thêm 10 điểm khởi đầu nhắm vào ngưỡng đã siết; chỉ chạy ở MDP 0, seed 0 để đối chiếu với grid
  grid : chỉ ghép lại từ các ứng viên của lần chạy đầu (gần như miễn phí nên thử được lưới dày); kappa = 0 trùng với 'relaxed'
  fixed: như grid nhưng khoản siết là hằng số, không phụ thuộc N; 0,04 là mức của rnpg-safe
  root : như grid nhưng khoản siết theo căn của độ trải: c * sqrt(H) * practical(S, A, N) thay cho kappa * H * practical(S, A, N)
Mỗi kết quả là [g_r thật, g_u thật, có nghiệm].
"""
from e6_bench import *

FULL = (.1, .25, .5)
GRID = (0., .02, .05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9, 1.)
FIXED = (.01, .02, .04)
ROOT = (.05, .1, .125, .15, .175, .2, .3)


def share(E):
    """Nhớ kết quả các lần gọi RAL-NPG trên cùng mô hình E: phần rải mục tiêu và hai đầu mút không phụ thuộc tau nên các mức ngưỡng dùng chung."""
    ral = E._ral; memo = {}
    def f(R, U, *a):
        q = (id(R), id(U), *a)
        if q not in memo: memo[q] = ral(R, U, *a)
        return memo[q]
    E._ral = f; return E


def run_tight(task):
    """một mẫu, một sigma, nhiều mức ngưỡng: trả về một dòng cho mỗi mức, giống hệt khi chạy riêng từng mức"""
    name, i, N, k, sg, lvs = task; P, R, U, _ = problem(name, i, sg, lvs[0]); M = dense(P); E = share(dense(load(name)[f'Phat_N{N}'][i, k]))
    ends = E.ends(R, U, sg); umax = E.ev(U, ends[1], sg)[0]; seen = {}
    rows = [run_level(name, i, N, k, sg, lv, R, U, M, E, ends, umax, seen) for lv in lvs]
    del E._ral; return rows      # cắt vòng tham chiếu E <-> memo, nếu không bộ nhớ tích dần qua từng việc cho tới khi hết RAM


def run_level(name, i, N, k, sg, lv, R, U, M, E, ends, umax, seen):
    t = time.time(); tau = problem(name, i, sg, lv)[3]; S, A = R.shape
    def true(p):
        b = p.tobytes()
        if b not in seen: seen[b] = [M.ev(c, p, sg, tol=1e-10)[0] for c in (R, U)]
        return seen[b]
    def pick(g, d_):
        if d_ and umax < tau + d_ - 1e-6: pis, w, ok = [ends[1]], [1.], False      # như e6_bench.run
        else: ix, w, ok = best_mix(g[0], g[1], tau + d_); pis = [g[2][j] for j in ix]
        return [float(sum(a * true(p)[c] for a, p in zip(w, pis))) for c in (0, 1)] + [bool(ok)]
    g0 = E.plan(R, U, sg, tau, T=600, starts=20, seed=k); H = min(g0[3], 1 / sg); s = H * practical(S, A, N); full = {}
    for c in FULL if i == k == 0 else ():
        g = g0
        if umax >= tau + c * s - 1e-6: g = [np.concatenate(q) for q in zip(g0[:3], E.plan(R, U, sg, tau + c * s, T=600, starts=10, seed=k, tails=False, spread=False)[:3])]
        full[c] = pick(g, c * s)
    return dict(name=name, i=i, N=N, k=k, sigma=sg, level=lv, tau=tau, H=H, slack=float(s), full=full, grid={c: pick(g0, c * s) for c in GRID},
                fixed={c: pick(g0, c) for c in FIXED}, root={c: pick(g0, c * s / H ** .5) for c in ROOT}, sec=time.time() - t)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*', help='tên tệp trong ../data/data, bỏ trống là 10 bộ chuẩn')
    ap.add_argument('--sigma', type=float, nargs='+', default=[.1]); ap.add_argument('--level', type=float, nargs='+', default=[.5])
    ap.add_argument('--resume', action='store_true', help='chạy tiếp lần chạy bị ngắt thay vì tính lại từ đầu')
    ap.add_argument('--skip', nargs='*', default=[], metavar='SIGMA,MUC', help='các cặp không chạy, ví dụ 0.1,0.5'); ap.add_argument('--jobs', type=int, default=max(1, os.cpu_count() - 2)); ap.add_argument('--out', default=gen.output('KB9', 'r_tight.jsonl'))
    a = ap.parse_args(); skip = {tuple(map(float, q.split(','))) for q in a.skip}; names = a.names or sorted(gen.SUITE)
    done = pending(a.out, a.resume)
    tasks = [(*t, lv) for n in names for i in range(len(load(n)['P'])) for q, z in load(n).items() if q.startswith('Phat_N') for k in range(z.shape[1]) for sg in a.sigma
             if (lv := tuple(l for l in a.level if key(dict(zip(('name', 'i', 'N', 'k', 'sigma', 'level'), (*(t := (n, i, int(q[6:]), k, sg)), l)))) not in done and (sg, l) not in skip))]
    tasks.sort(key=lambda t: (-load(t[0])['P'][0].size, t[2])); execute(run_tight, tasks, a.out, a.jobs)
