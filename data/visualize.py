"""Vẽ dữ liệu của bộ chuẩn từ data/*.npz (do generate.py sinh), lưu vào img/data_*.png.

  python3 visualize.py                      # mọi bộ
  python3 visualize.py crs taxi --out thu_muc

Chỉ vẽ dữ liệu đầu vào. Hình kết quả của RCAP nằm ở ../hinh/plots_bench.py, tệp đó dùng lại kiểu dáng ở đây.
"""
import argparse, glob, os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

DATA = os.path.dirname(os.path.abspath(__file__))
have = {f.name for f in fm.fontManager.ttflist}
INK, SEC, GRID = '#191919', '#666666', '#e7e7e7'
plt.rcParams.update({'font.family': [f for f in ('Inter', 'Segoe UI', 'DejaVu Sans') if f in have], 'font.size': 8, 'axes.titlesize': 8.5, 'axes.titleweight': 'semibold',
    'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'axes.linewidth': .6, 'axes.labelcolor': SEC,
    'text.color': INK, 'xtick.color': SEC, 'ytick.color': SEC, 'xtick.major.size': 2.5, 'xtick.minor.size': 0, 'ytick.major.size': 2.5, 'ytick.minor.size': 0, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': .5, 'axes.axisbelow': True, 'legend.frameon': False, 'legend.fontsize': 8, 'lines.linewidth': 1.6, 'savefig.dpi': 200})
B, O, A, Y, M = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
BLUES = LinearSegmentedColormap.from_list('b', ['#ffffff', '#cce3fd', '#84b9f3', '#257de0', '#0e3d7e'])
NAMES = {'crs': 'CRS', 'queue_L5': 'Queue L=5', 'queue_L20': 'Queue L=20', 'streaming': 'Streaming', 'replacement': 'Replacement', 'garnet_S15A20': 'Garnet 15×20',
         'garnet_S20A15': 'Garnet 20×15', 'riverswim30': 'RiverSwim-30', 'frozenlake': 'FrozenLake', 'taxi': 'Taxi'}
vn = lambda v, _=None: ('%g' % round(v, 6)).replace('.', ',').replace('-', '−')
p10 = FuncFormatter(lambda v, _: r'$10^{%d}$' % round(np.log10(v)))


def grid(n, h=1.75, **k):
    c = min(5, n); r = -(-n // c); f, ax = plt.subplots(r, c, figsize=(max(2.05 * c + .3, 6), h * r + .75), squeeze=False, **k); ax = ax.ravel()
    for a in ax[n:]: a.set_visible(False)
    return f, ax[:n], c


def finish(f, path, title, note, top=.62, legend=None, ncol=6):
    h = f.get_figheight(); f.tight_layout(rect=(0, (.3 if legend else 0) / h, 1, 1 - top / h), w_pad=1, h_pad=1.2)
    f.text(.008, 1 - .09 / h, title, fontsize=11, fontweight='semibold', va='top'); f.text(.008, 1 - .33 / h, note, fontsize=8, color=SEC, va='top')
    if legend: f.legend(handles=legend, loc='lower center', ncol=ncol, handlelength=2, columnspacing=1.8)
    f.savefig(path, facecolor='white'); plt.close(f); print(os.path.normpath(path))


def logN(a):
    a.set_xscale('log'); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xticks([100, 1000, 10000, 100000][:3 + (a.get_xlim()[1] > 6e4)]); a.xaxis.set_major_formatter(p10)


def dot(c, l, m='o', **k): return plt.Line2D([], [], ls='', marker=m, color=c, label=l, **{'ms': 7, **k})


def title(n, many): return NAMES.get(n, n) + (' (MDP 0)' if many else '')


def fig_range(D, out):
    """g_u của chính sách tối ưu thưởng, g_u lớn nhất và các ngưỡng tau, mỗi sigma một ô"""
    sg = sorted({float(s) for z in D.values() for s in z['sigma']}); f, ax = plt.subplots(1, len(sg), figsize=(3.1 * len(sg) + 1.6, .42 * len(D) + 1.5), sharey=True, sharex=True, squeeze=False); names = list(D)[::-1]
    for a, s in zip(ax[0], sg):
        for y, n in enumerate(names):
            z = D[n]; j = np.nonzero(np.isclose(z['sigma'], s))[0]
            if not len(j): continue
            lo, hi, t = z['u_opt'][:, j[0]].mean(), z['u_max'][:, j[0]].mean(), z['tau'][:, j[0]].mean(0)
            a.plot([lo, hi], [y, y], color='#b6d5f8', lw=4, solid_capstyle='round'); a.plot(t, [y] * len(t), ls='', marker='|', ms=9, mew=1.5, color=INK)
            a.plot(lo, y, 'o', color=O, ms=6.5, mec='white', mew=1.1); a.plot(hi, y, 'o', color=B, ms=6.5, mec='white', mew=1.1)
        a.set_title(f'σ = {vn(s)}'); a.grid(axis='y', visible=False); a.xaxis.set_major_formatter(FuncFormatter(vn)); a.set_xlabel('giá trị ràng buộc bền vững $g_u$')
    lab = [f'{NAMES.get(n, n)}\n{D[n]["R"].shape[1]} trạng thái × {D[n]["R"].shape[2]} hành động' + (f', {len(D[n]["R"])} MDP' if len(D[n]['R']) > 1 else '') for n in names]
    ax[0, 0].set_yticks(range(len(names)), lab, fontsize=7); ax[0, 0].set_ylim(-.6, len(names) - .4); lv = sorted({float(v) for z in D.values() for v in z['level']})
    finish(f, out + 'data_1_nguong.png', 'Bộ dữ liệu và ngưỡng ràng buộc', f'Ngưỡng τ đặt ở {", ".join(vn(100 * v) for v in lv)}% quãng giữa hai đầu. Garnet lấy trung bình trên các MDP.',
           legend=[dot(O, 'chính sách tối ưu thưởng'), dot(INK, 'các ngưỡng τ', '|', ms=10, mew=1.6), dot(B, 'mức cao nhất đạt được')])


def fig_transition(D, out):
    f, ax, c = grid(len(D), 2.3)
    for j, (a, (n, z)) in enumerate(zip(ax, D.items())):
        P = z['P'][0]; k = (P > 0).sum(-1); a.imshow(P.mean(1)**.5, cmap=BLUES, vmin=0, vmax=1, interpolation='nearest'); a.grid(False); a.spines[:].set_visible(True)
        a.set_title(title(n, len(z['P']) > 1)); a.text(1, -.03, f'{vn(round(k.mean(), 1))} đích mỗi cặp', transform=a.transAxes, ha='right', va='top', fontsize=6.5, color=SEC)
        for x in (a.xaxis, a.yaxis): x.set_major_locator(MaxNLocator(3, integer=True))
        a.xaxis.tick_top(); a.set_xticks([]); a.set_ylabel('trạng thái $s$' if j % c == 0 else '')
    finish(f, out + 'data_2_chuyen_trang_thai.png', 'Xác suất chuyển trạng thái', "Hàng là trạng thái hiện tại s, cột là trạng thái kế tiếp s′, trung bình trên các hành động. Đậm hơn là xác suất lớn hơn (thang căn bậc hai).")


def fig_reward(D, out):
    f, ax, c = grid(len(D))
    for j, (a, (n, z)) in enumerate(zip(ax, D.items())):
        q, m = np.unique(np.round(np.c_[z['U'][0].ravel(), z['R'][0].ravel()], 6), axis=0, return_counts=True)      # các cặp trùng nhau gộp thành một chấm to
        a.scatter(q[:, 0], q[:, 1], s=9 + 150 * m / m.sum(), color=B, alpha=.65, lw=.6, edgecolor='white', clip_on=False, zorder=3); a.set_title(title(n, len(z['R']) > 1)); a.margins(.08)
        for x in (a.xaxis, a.yaxis): x.set_major_formatter(FuncFormatter(vn)); x.set_major_locator(MaxNLocator(3))
        if j >= len(D) - c: a.set_xlabel('ràng buộc $u(s,a)$')
        if j % c == 0: a.set_ylabel('thưởng $r(s,a)$')
    finish(f, out + 'data_3_thuong_rang_buoc.png', 'Thưởng và ràng buộc của từng cặp trạng thái – hành động', 'Mỗi chấm là một cặp giá trị (u, r); chấm càng to thì càng nhiều cặp (s, a) có đúng giá trị đó.')


def fig_sampling(D, out):
    f, ax, c = grid(len(D))
    for j, (a, (n, z)) in enumerate(zip(ax, D.items())):
        N = sorted(int(k[6:]) for k in z if k.startswith('Phat_N')); tv = [np.abs(z[f'Phat_N{q}'] - z['P'][:, None]).sum(-1) / 2 for q in N]    # TV theo (MDP, seed, s, a)
        s = float(z['sigma'].max()); a.axhline(s, color=SEC, lw=1.1, ls=(0, (5, 3))); a.set_yscale('log')
        for g, cl, mk in ((np.max, O, 's'), (np.mean, B, 'o')): a.plot(N, [g(t.reshape(*t.shape[:2], -1), -1).mean() for t in tv], color=cl, marker=mk, ms=5, mec='white', mew=.8)
        logN(a); a.yaxis.set_minor_formatter(NullFormatter()); a.yaxis.set_major_formatter(p10); a.set_title(NAMES.get(n, n)); a.set_ylim(2e-4, 1)
        if j >= len(D) - c: a.set_xlabel('số mẫu mỗi cặp $N$')
        if j % c == 0: a.set_ylabel('sai số TV')
    finish(f, out + 'data_4_sai_so_mau.png', 'Mô hình ước lượng từ mẫu lệch bao nhiêu so với mô hình thật', 'Khoảng cách biến phân toàn phần giữa xác suất ước lượng và xác suất thật, trung bình trên các seed (và các MDP).', legend=[
        plt.Line2D([], [], color=O, marker='s', ms=5, mec='white', label='cặp (s, a) lệch nhất'), plt.Line2D([], [], color=B, marker='o', ms=5, mec='white', label='trung bình các cặp (s, a)'),
        plt.Line2D([], [], color=SEC, lw=1.1, ls=(0, (5, 3)), label=f'bán kính σ = {vn(s)}')])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('names', nargs='*', help='tên tệp trong data/, bỏ trống là tất cả'); ap.add_argument('--out', default=os.path.join(DATA, 'img')); a = ap.parse_args()
    have = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(DATA, 'data', '*.npz'))}; names = a.names or [n for n in NAMES if n in have] + sorted(have - set(NAMES))
    if not names or set(names) - have: raise SystemExit(f'không có dữ liệu cho: {", ".join(sorted(set(names) - have)) or "bộ nào"}; hãy chạy generate.py trước')
    D = {}
    for n in names:
        with np.load(os.path.join(DATA, 'data', n + '.npz')) as z: D[n] = {k: z[k] for k in z.files if k != 'meta'}
        if 'tau' not in D[n]: raise SystemExit(f'{n} không có ràng buộc')
    os.makedirs(a.out, exist_ok=True); out = os.path.join(a.out, '')
    for fig in (fig_range, fig_transition, fig_reward, fig_sampling): fig(D, out)
