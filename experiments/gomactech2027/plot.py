"""Render Figure 1 with the paper's layout and parameter selections."""

import matplotlib
import numpy as np
from matplotlib import cm, colors as mcolors, lines as mlines

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def make_figure_one(sweeps, output_dir):
    with plt.rc_context():
        plt.rcParams.update({
            'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
            'font.size': 8.5, 'axes.titlesize': 8, 'axes.labelsize': 9, 'xtick.labelsize': 8,
            'ytick.labelsize': 8, 'legend.fontsize': 8.5, 'axes.linewidth': 0.8,
            'lines.linewidth': 1.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        })

        # The phase-flip probability in (b) and the bath excitation in (c)
        # are both stored at half the displayed q.
        shown_q = [0.1, 0.4, 0.7, 1.0]
        panels = [
            ('DEP_PD', '(a) Depolarizing\n+ dephasing', 1.0),
            ('BF_PF', '(b) Bit flip\n+ dephasing', 0.5),
            ('GAD', '(c) Thermal damping,\n$N = q/2$', 0.5),
            ('AD_DEP', '(d) Amplitude damping\n+ depolarizing', 1.0),
        ]
        cmap = cm.viridis
        norm = mcolors.Normalize(vmin=0.1, vmax=1.0)

        fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.75), sharey=True)
        for ax, (key, title, q_scale) in zip(axes.ravel(), panels, strict=True):
            primary, secondary = sweeps[key + '_p'], sweeps[key + '_q']
            for q in shown_q:
                index = np.argmin(np.abs(secondary - q * q_scale))
                color = cmap(norm(q))
                ax.plot(primary, sweeps[key + '_F'][index], '-', color=color)
                ax.plot(primary, sweeps[key + '_EoF'][index], '--', color=color)
                ax.plot(primary, sweeps[key + '_QD'][index], ':', color=color)
            ax.set_title(title, pad=2, linespacing=1.0)
            ax.set_xlim(primary.min(), primary.max())
            ax.set_ylim(0, 1.02)
            xt = np.linspace(primary.min(), primary.max(), 3)
            ax.set_xticks(xt, [f'{v:g}' for v in xt])
            ax.set_yticks([0, 0.5, 1.0], ['0', '0.5', '1'])
            ax.tick_params(length=2.5, pad=2)
        axes[1, 0].annotate('same $F$ for all $N$', xy=(0.62, 0.66), xytext=(0.04, 0.10), fontsize=7.5,
                            arrowprops=dict(arrowstyle='->', lw=0.7, color='0.3'))
        fig.supylabel('Fidelity, EoF, QD', x=0.015, y=0.58)
        fig.supxlabel('p', fontsize=12, y=0.175)

        handles = [mlines.Line2D([], [], color='black', linestyle='-', label='Fidelity'),
                   mlines.Line2D([], [], color='black', linestyle='--', label='EoF'),
                   mlines.Line2D([], [], color='black', linestyle=':', label='QD')]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.01), ncol=3,
                   handlelength=2.4, columnspacing=1.6, borderpad=0.35)

        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, orientation='horizontal', fraction=0.05, pad=0.16, aspect=35)
        cbar.set_ticks(shown_q)
        cbar.set_label('q values', labelpad=3)
        cbar.ax.tick_params(length=2.5, pad=2)

        fig.subplots_adjust(left=0.12, right=0.98, top=0.80, bottom=0.30, wspace=0.18, hspace=0.78)
        fig.savefig(output_dir / 'figure_1.pdf')
        fig.savefig(output_dir / 'figure_1.png', dpi=250)
        plt.close(fig)
