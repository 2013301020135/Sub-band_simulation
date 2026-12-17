#imports

import argparse
import os
import gc

import numpy as np
import matplotlib
matplotlib.use('Agg')            # ★ 脚本模式：无窗口、只保存文件
import matplotlib.pyplot as plt
import h5py
import emcee
import emcee.autocorr            # ★ 显式导入子模块，避免 AttributeError


# ============================================================
# 工具函数：保存 + 关闭
# ============================================================
def save_trace(fig, outdir, name):
    fig.savefig(os.path.join(outdir, name), dpi=100, bbox_inches='tight')
    plt.close(fig)
    del fig


# ============================================================
# 计算 95% UL vs 频率
# ============================================================
def get_UL_vs_freq(log10_fgws, log10_hs, f_bounds, n_bins, debug_plot=False):
    f_min, f_max = f_bounds[0], f_bounds[1]

    f_bins = np.logspace(np.log10(f_min), np.log10(f_max), n_bins + 1)
    f_bincenters = (f_bins[1:] + f_bins[:-1]) / 2

    log10_h_bins = np.linspace(-18, -11, 100)

    plt.figure(0, figsize=(8, 7))
    h, xedges, yedges, _ = plt.hist2d(
        log10_fgws, log10_hs,
        bins=[np.log10(f_bins), log10_h_bins]
    )

    bincenters = (xedges[1:] + xedges[:-1]) / 2
    freq_idx = np.digitize(log10_fgws, xedges)

    UL_freq = np.zeros(bincenters.size)
    UL_sigma = np.zeros(bincenters.size)

    for i in range(bincenters.size):
        print('---')
        print(i)
        hs = 10 ** log10_hs[np.where(freq_idx == i + 1)]
        if hs.size == 0:
            UL_freq[i] = 0.0
            continue

        UL_freq[i] = np.percentile(hs, 95)

        cc = emcee.autocorr.integrated_time(hs, c=10, quiet=True)
        N_eff = hs.size / cc
        print(N_eff)

        h_bins = np.linspace(0, np.max(hs), 100)
        hist, bin_edges = np.histogram(hs, bins=h_bins, density=True)
        ul_idx = np.where(UL_freq[i] < bin_edges)[0][0] - 1
        UL_sigma[i] = np.sqrt(0.95 * (1 - 0.95) / N_eff) / hist[ul_idx]

        if debug_plot:
            plt.figure(i + 1)
            plt.plot(hs)
            plt.gca().axhline(UL_freq[i])
            plt.gca().axhline(UL_freq[i] + UL_sigma[i], ls='-.')
            plt.gca().axhline(UL_freq[i] - UL_sigma[i], ls='-.')

    return UL_freq, UL_sigma, bincenters, xedges


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Plot UL vs frequency and MCMC trace diagnostics from QuickCW chains.")
    parser.add_argument('--outdir', type=str, dest='outdir', required=True,
                        help='Output directory for chains')
    parser.add_argument('--hdf_file', type=str, dest='hdf_file', default='quickCW_UL.h5',
                        help='Path to input h5 file. (default: quickCW_UL.h5)')
    parser.add_argument('--burnin', type=int, dest='burnin', default=0,
                        help='Samples to discard at the start. Default: 0')
    parser.add_argument('--extra_thin', type=int, dest='extra_thin', default=1,
                        help='Additional thinning factor. Default: 1')
    parser.add_argument('--thin', type=int, dest='thin', default=10,
                        help='Thinning factor. Default: 10')
    parser.add_argument('--Npulsars', type=int, dest='Npulsars', default=50,
                        help='Number of pulsars. Default: 50')
    parser.add_argument('--n_bins', type=int, dest='n_bins', default=37,
                        help='Number of frequency bins for UL. Default: 37')
    parser.add_argument('--max_points', type=int, dest='max_points', default=100000,
                        help='Max points per trace plot. Default: 100000')
    args = parser.parse_args()

    # --- 解析 outdir / hdf_file ---
    outdir = args.outdir
    print("outdir   =", outdir)

    hdf_file = os.path.join(outdir, args.hdf_file)
    print("hdf_file =", hdf_file)

    # ---------------- 读取数据 ----------------
    with h5py.File(hdf_file, 'r') as f:
        print(list(f.keys()))
        Ts = f['T-ladder'][...]
        samples_cold = f['samples_cold'][0, args.burnin::args.extra_thin, :]
        log_likelihood = f['log_likelihood'][:, args.burnin::args.extra_thin]
        par_names = [x.decode('UTF-8') for x in list(f['par_names'])]
        acc_fraction = f['acc_fraction'][...]
        fisher_diag = f['fisher_diag'][...]

    print(samples_cold.shape)
    print(log_likelihood.shape)

    # ---------------- likelihood trace ----------------
    fig = plt.figure()
    for j in range(1):
        plt.plot(log_likelihood[j, 1_000::1], label=str(j))
        print(np.max(log_likelihood[j, 1_000::1]))
        print(np.argmax(log_likelihood[j, 1_000::1]))
    plt.legend(loc=2)
    fig.tight_layout()
    save_trace(fig, outdir, "log_likelihood_trace.png")
    plt.close('all')

    # ---------------- 参数 trace ----------------
    burnin = args.burnin
    thin = args.thin
    max_points = args.max_points

    n_samples = samples_cold.shape[0]
    idx = np.arange(burnin, n_samples, thin)
    if len(idx) > max_points:
        idx = np.sort(np.random.choice(idx, max_points, replace=False))
    print(f"plotting {len(idx)} points per trace")

    # 1) 全局参数 0..7
    global_idx = list(range(0, 8))
    fig, axes = plt.subplots(len(global_idx), 1,
                             figsize=(10, 2 * len(global_idx)),
                             sharex=True)
    for ax, i in zip(axes, global_idx):
        ax.plot(samples_cold[idx, i], ls='', marker=',', rasterized=True)
        ax.set_title(f"{i}: {par_names[i]}", fontsize=8)
    fig.tight_layout()
    save_trace(fig, outdir, "traces_global.png")
    print("global done")

    # 2) 50 颗脉冲星，每颗 4 参数
    n_pulsars = args.Npulsars
    for p in range(n_pulsars):
        base = 8 + p * 4
        fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
        for k in range(4):
            i = base + k
            axes[k].plot(samples_cold[idx, i], ls='', marker=',', rasterized=True)
            axes[k].set_title(f"{i}: {par_names[i]}", fontsize=8)

        full = str(par_names[base])
        if "_cw0_" in full:
            pulsar = full.split("_cw0_")[0]
        elif "_red_noise_" in full:
            pulsar = full.split("_red_noise_")[0]
        else:
            pulsar = full
        pulsar = pulsar.replace('/', '_')

        fig.tight_layout()
        save_trace(fig, outdir, f"trace_{p:02d}_{pulsar}.png")

        if p % 10 == 9:
            gc.collect()
            print(f"{p + 1}/{n_pulsars} pulsars done")

    # 3) GWB 参数 208..209
    gwb_idx = [8 + n_pulsars * 4, 9 + n_pulsars * 4]
    fig, axes = plt.subplots(len(gwb_idx), 1, figsize=(10, 4), sharex=True)
    for ax, i in zip(axes, gwb_idx):
        ax.plot(samples_cold[idx, i], ls='', marker=',', rasterized=True)
        ax.set_title(f"{i}: {par_names[i]}", fontsize=8)
    fig.tight_layout()
    save_trace(fig, outdir, "traces_gwb.png")

    plt.close('all')
    gc.collect()

    # ---------------- UL vs freq ----------------
    plt.close('all')
    plt.rcParams.update({'font.size': 18})

    burnin = 0
    thin = args.thin

    log10_fgws = samples_cold[burnin::thin, 3]
    log10_hs = samples_cold[burnin::thin, 4]
    print(log10_fgws.shape)
    print(log10_hs.shape)

    f_min, f_max = 1e-9, 3e-7
    n_bins = args.n_bins

    UL_freq, UL_sigma, bincenters, xedges = get_UL_vs_freq(
        log10_fgws, log10_hs, [f_min, f_max], n_bins,
        debug_plot=True
    )

    # --- 保存所有 debug 图（figure 1..N），保留 figure 0 ---
    for num in plt.get_fignums():
        if num == 0:
            continue
        fig = plt.figure(num)
        fig.savefig(os.path.join(outdir, f"UL_debug_fig{num:02d}.png"),
                    dpi=100, bbox_inches='tight')
        plt.close(fig)

    # --- 最终叠加图 ---
    fig = plt.figure(0)
    plt.gca().axvline(x=-np.log10(3600 * 24 * 365.24), ls='--', lw=2,
                      color='white', label='1/yr')
    plt.gca().axvline(x=-np.log10(3600 * 24 * 365.24 * 0.5), ls=':', lw=2,
                      color='white', label='2/yr')
    plt.errorbar(xedges[:-1], np.log10(UL_freq), ls='-', lw=2,
                 color="xkcd:red", drawstyle='steps-post',
                 label="95% UL - this run")
    plt.ylim(-16, -11)
    plt.xlabel(r"$\log_{10} f_{\rm GW}$")
    plt.ylabel(r"$\log_{10} A_{\rm e}$")

    cbar = plt.colorbar(location='top')
    cbar.set_label('#')

    plt.legend(loc=2)
    fig.tight_layout()
    plt.savefig(os.path.join(outdir, "UL_vs_freq.png"), dpi=150, bbox_inches='tight')

    # ---------------- Strain vs freq ----------------
    matplotlib.rcParams.update({'font.size': 25})

    fig = plt.figure(figsize=(10, 7))
    plt.gca().axvline((365.25 * 86400) ** -1, color='black', ls='--', lw=2,
                      label='1/yr')
    plt.gca().axvline(10 ** -8.704, color='gray', ls='--', lw=2,
                      label=r'$1/T_{\rm obs}$')

    plt.errorbar(10 ** bincenters, UL_freq, yerr=UL_sigma,
                 ls='', lw=2, marker='', alpha=1.0, color="xkcd:red")

    plt.step(10 ** xedges, np.concatenate((UL_freq, [0.0, ])), where='post',
             ls='-', lw=2, marker='', alpha=1.0, color="xkcd:red",
             label="15-year")

    plt.xscale('log')
    plt.yscale('log')
    plt.ylim(1e-16, 4e-12)
    plt.xlim(1e-9, 3e-7)
    plt.xlabel(r"$f_{\rm GW}$ [Hz]")
    plt.ylabel(r"GW Strain Upper Limit")

    plt.legend(bbox_to_anchor=(0.12, 1), loc="upper left")
    plt.grid(which='both', linestyle='--', alpha=0.5)

    fig.tight_layout()
    plt.savefig(os.path.join(outdir, "UL_strain_vs_freq.png"), dpi=150, bbox_inches='tight')

    plt.close('all')
    print("All plots saved to:", outdir)


if __name__ == '__main__':
    main()
