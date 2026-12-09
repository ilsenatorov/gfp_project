"""Figures for the peak-characterisation report.

Styling follows the project's existing panels (scripts/structure_model/plot_transfer.py,
scripts/ortholog_holdout/finalize.py) so these drop into the same reports.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results/peak_characterization'

ORDER = ['cgreGFP', 'cgre132', 'cgre9708', 'cgre1338', 'cgre4111', 'Minis']
COLORS = {'cgreGFP': '#000000', 'cgre132': '#0072B2', 'cgre9708': '#56B4E9',
          'cgre1338': '#D55E00', 'cgre4111': '#E69F00', 'Minis': '#009E73'}
MODEL_COLORS = {'mlp_small': '#CC79A7', 'ours': '#009E73', 'ours_descr': '#56B4E9'}
MODEL_LABELS = {'mlp_small': 'MLP', 'ours': 'Structure descriptors (ours)',
                'ours_descr': 'Descriptors only, 31 parameters'}


def style(ax, zero=False):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#AAB2BF')
    ax.yaxis.grid(True, color='#DDE2EA', linestyle=':', linewidth=.9)
    ax.set_axisbelow(True)
    if zero:
        ax.axhline(0, color='#737E8D', linewidth=.8)
    ax.tick_params(colors='#344052', labelsize=10)


def save(figure, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        figure.savefig(RESULTS / f'{name}.{suffix}', dpi=200, bbox_inches='tight')
    plt.close(figure)
    print(f'  wrote {name}.png/.pdf')


def read(name):
    return list(csv.DictReader((RESULTS / name).open()))


def fragility():
    """Fitness and dark fraction against mutational load, every landscape overlaid."""
    rows = read('peak_profiles.csv')
    props = {r['landscape']: r for r in read('landscape_properties.csv')}
    by = defaultdict(list)
    for row in rows:
        if row['landscape'] in ORDER:
            by[row['landscape']].append(row)

    figure, axes = plt.subplots(1, 3, figsize=(17.4, 4.8))
    for name in ORDER:
        data = [r for r in sorted(by[name], key=lambda r: int(r['n_mutations']))
                if int(r['n_genotypes']) >= 10]
        x = [int(r['n_mutations']) for r in data]
        median = [float(r['median']) for r in data]
        q25 = [float(r['q25']) for r in data]
        q75 = [float(r['q75']) for r in data]
        dark = [float(r['dark_fraction']) for r in data]
        axes[0].plot(x, median, '-o', color=COLORS[name], markersize=4,
                     linewidth=2, label=name)
        axes[0].fill_between(x, q25, q75, color=COLORS[name], alpha=.10, linewidth=0)
        axes[1].plot(x, dark, '-o', color=COLORS[name], markersize=4,
                     linewidth=2, label=name)

    style(axes[0], zero=True)
    axes[0].set_xlabel('substitutions from this landscape\'s own wild type', fontsize=11)
    axes[0].set_ylabel('median log$_{10}$ brightness relative to wild type', fontsize=11)
    axes[0].set_title('Fitness peak shape', fontsize=12, color='#17202B')
    axes[0].axhline(-1.0, color='#C2CAD6', linewidth=.9, linestyle='--')
    axes[0].text(0.15, -1.06, 'dark threshold (10-fold loss)', fontsize=8.5,
                 color='#737E8D', va='top')
    axes[0].legend(frameon=False, fontsize=9.5, loc='lower left')

    style(axes[1])
    axes[1].set_xlabel('substitutions from this landscape\'s own wild type', fontsize=11)
    axes[1].set_ylabel('fraction of genotypes that are dark', fontsize=11)
    axes[1].set_title('Mutational fragility', fontsize=12, color='#17202B')
    axes[1].axhline(0.5, color='#C2CAD6', linewidth=.9, linestyle='--')
    axes[1].set_ylim(-0.02, 1.02)
    labels = []
    for name in ORDER:
        value = props[name]['fragility_n50']
        shown = 'not reached' if value in ('', 'nan') else f'{float(value):.1f}'
        labels.append(f'{name}: {shown}')
    epistasis = defaultdict(list)
    for row in read('epistasis_by_load.csv'):
        if row['landscape'] in ORDER and row['fraction_without_epistasis']:
            epistasis[row['landscape']].append(row)
    for name in ORDER:
        data = sorted(epistasis.get(name, []), key=lambda r: int(r['n_mutations']))
        if not data:
            continue
        axes[2].plot([int(r['n_mutations']) for r in data],
                     [float(r['fraction_without_epistasis']) for r in data],
                     '-o', color=COLORS[name], markersize=4, linewidth=2, label=name)
    style(axes[2])
    axes[2].axhline(1.0, color='#737E8D', linewidth=.8)
    axes[2].set_ylim(0, 1.1)
    axes[2].set_xlabel("substitutions from this landscape's own wild type",
                       fontsize=11)
    axes[2].set_ylabel('observed functional / predicted functional', fontsize=11)
    axes[2].set_title('Fraction explainable without epistasis', fontsize=12,
                      color='#17202B')
    axes[2].text(0.5, -0.30, 'Shown only where additivity predicts at least fifty '
                 'functional genotypes;\nbelow that the ratio is dominated by its '
                 'denominator.',
                 transform=axes[2].transAxes, ha='center', va='top', fontsize=8.5,
                 color='#737E8D')

    axes[1].text(0.98, 0.04, 'mutations to 50 % dark\n' + '\n'.join(labels),
                 transform=axes[1].transAxes, ha='right', va='bottom', fontsize=8.5,
                 color='#344052',
                 bbox=dict(facecolor='white', edgecolor='#DDE2EA', boxstyle='round,pad=0.4'))
    save(figure, 'fragility')


def distances():
    """Distribution of Hamming distances from each source library to each target wild type."""
    rows = read('distance_histograms.csv')
    by = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        by[row['target']][row['source']][int(row['distance'])] = int(row['count'])
    targets = [t for t in ORDER if t != 'Minis']
    figure, axes = plt.subplots(1, len(targets), figsize=(4.0 * len(targets), 3.9),
                               sharey=True)
    for ax, target in zip(axes, targets):
        for source in ORDER:
            counts = by[target].get(source)
            if not counts:
                continue
            total = sum(counts.values())
            x = sorted(counts)
            y = [counts[k] / total for k in x]
            if source == target:
                ax.plot(x, y, color='#C2CAD6', linewidth=1.6, linestyle='--')
                continue
            ax.plot(x, y, color=COLORS[source], linewidth=2.0, label=source)
        style(ax)
        ax.set_title(f'distance to {target} wild type', fontsize=11, color='#17202B')
        ax.set_xlabel('Hamming distance', fontsize=10)
        ax.set_xlim(0, 36)
    axes[0].set_ylabel('fraction of the source library', fontsize=10.5)
    handles = [plt.Line2D([], [], color=COLORS[n], linewidth=2.0, label=n)
               for n in ORDER]
    handles.append(plt.Line2D([], [], color='#C2CAD6', linewidth=1.6, linestyle='--',
                              label="the target's own library"))
    axes[-1].legend(handles=handles, frameon=False, fontsize=8.5,
                    title='source library', title_fontsize=8.5)
    figure.suptitle('The libraries occupy disjoint shells: no source overlaps another '
                    'in distance to a given target',
                    fontsize=12, color='#17202B', y=1.04)
    save(figure, 'distance_distributions')


def diversity():
    """Rarefaction curves: richness once sample size is equalised."""
    rows = read('rarefaction.csv')
    props = {r['landscape']: r for r in read('landscape_properties.csv')}
    by = defaultdict(list)
    for row in rows:
        by[row['landscape']].append(row)
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    for name in ORDER:
        data = sorted(by[name], key=lambda r: int(r['sample']))
        x = [int(r['sample']) for r in data]
        y = [float(r['richness_by_genotype']) for r in data
             if r['richness_by_genotype']]
        axes[0].plot([int(r['sample']) for r in data if r['richness_by_genotype']],
                     y, '-o', color=COLORS[name], markersize=4, linewidth=2,
                     label=name)
        y2 = [float(r['richness_by_observation']) for r in data
              if r['richness_by_observation']]
        axes[0].plot([int(r['sample']) for r in data if r['richness_by_observation']],
                     y2, ':', color=COLORS[name], linewidth=1.5)
    style(axes[0])
    axes[0].axvline(4000, color='#C2CAD6', linewidth=.9, linestyle='--')
    axes[0].set_xlabel('sample size', fontsize=11)
    axes[0].set_ylabel('distinct substitutions observed', fontsize=11)
    axes[0].set_title('Rarefaction: diversity at matched depth\n'
                      'solid: genotypes sampled   dotted: substitution events sampled',
                      fontsize=11, color='#17202B')
    axes[0].legend(frameon=False, fontsize=9.5, loc='lower right')

    names = [n for n in ORDER]
    raw = [int(props[n]['n_substitutions_local']) for n in names]
    rarefied = [float(props[n]['rarefied_richness_4000_genotypes']) for n in names]
    x = np.arange(len(names))
    axes[1].bar(x - 0.2, raw, 0.38, color='#C2CAD6', label='as measured')
    axes[1].bar(x + 0.2, rarefied, 0.38, color=[COLORS[n] for n in names],
                label='rarefied to 4,000 genotypes')
    style(axes[1])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha='right', fontsize=9.5)
    axes[1].set_ylabel('distinct substitutions', fontsize=11)
    axes[1].set_title('cgreGFP\'s extra diversity is sample size, not biology',
                      fontsize=12, color='#17202B')
    axes[1].legend(frameon=False, fontsize=9)
    save(figure, 'diversity')


def ruggedness():
    """Where each landscape sits on the fragility and ruggedness axes."""
    props = [r for r in read('landscape_properties.csv') if r['landscape'] in ORDER]
    gamma = defaultdict(dict)
    for row in read('gamma_decay.csv'):
        gamma[row['landscape']][int(row['background_distance'])] = float(row['gamma'])

    figure, axes = plt.subplots(1, 3, figsize=(15.2, 4.4))
    for row in props:
        name = row['landscape']
        dark3 = float(row['dark_fraction_at_3_mutations'])
        axes[0].margins(x=.14, y=.18)
        axes[1].margins(x=.14, y=.22)
        additive = float(row['additive_cv_r2'])
        axes[0].scatter(dark3, additive, s=140, color=COLORS[name],
                        edgecolor='white', linewidth=1.4, zorder=3)
        axes[0].annotate(name, (dark3, additive), textcoords='offset points',
                         xytext=(0, 12), fontsize=9, color='#344052', ha='center')
        strong = float(row['strong_epistasis_fraction'])
        axes[1].scatter(dark3, strong, s=140, color=COLORS[name],
                        edgecolor='white', linewidth=1.4, zorder=3)
        axes[1].annotate(name, (dark3, strong), textcoords='offset points',
                         xytext=(0, 12), fontsize=9, color='#344052', ha='center')
    style(axes[0])
    axes[0].set_xlabel('dark fraction at 3 mutations  (fragility)', fontsize=10.5)
    axes[0].set_ylabel('additive model, cross-validated $R^2$', fontsize=10.5)
    axes[0].set_title('Fragile peaks are less additive', fontsize=11.5, color='#17202B')
    style(axes[1])
    axes[1].set_xlabel('dark fraction at 3 mutations  (fragility)', fontsize=10.5)
    axes[1].set_ylabel('fraction with strong epistasis (>10-fold)', fontsize=10.5)
    axes[1].set_title('Epistasis is only visible mid-range', fontsize=11.5,
                      color='#17202B')
    axes[1].text(0.5, -0.30, 'A flat peak has nothing deleterious to interact; in a peak '
                 'already at the floor\nthe departure cannot be measured. Both ends read '
                 'as little epistasis.',
                 transform=axes[1].transAxes, ha='center', va='top', fontsize=8.5,
                 color='#737E8D')

    for name in ORDER:
        if not gamma[name]:
            continue
        x = sorted(gamma[name])
        axes[2].plot([0] + x, [1.0] + [gamma[name][k] for k in x], '-o',
                     color=COLORS[name], markersize=5, linewidth=2, label=name)
    style(axes[2])
    axes[2].set_xlabel('substitutions in the background', fontsize=10.5)
    axes[2].set_ylabel(r'correlation of a mutation$\prime$s effect ($\gamma$)',
                       fontsize=10.5)
    axes[2].set_title(r'$\gamma$ decay: how context-dependent each landscape is',
                      fontsize=11.5, color='#17202B')
    axes[2].set_ylim(0, 1.08)
    axes[2].legend(frameon=False, fontsize=8.5, loc='lower left', ncol=2)
    save(figure, 'ruggedness')


def overlap():
    """Distance and mutation-overlap matrices side by side."""
    rows = read('pairwise_distances.csv')
    table = {(r['source'], r['target']): r for r in rows}
    names = ORDER
    panels = [('wt_hamming', 'Hamming distance between wild types',
               'the only distance used so far', '%d', 'Blues'),
              ('expected_cloud_hamming', 'Expected distance between genotype clouds',
               'E[Hamming] over random pairs', '%.1f', 'Blues'),
              ('jaccard_local', 'Shared substitutions (own-wild-type frame)',
               'Jaccard of the substitutions each library explored', '%.2f', 'Greens'),
              ('coverage_global', 'Source coverage of the target, cgreGFP frame',
               'share of target substitution observations the source has seen',
               '%.2f', 'Greens')]
    figure, axes = plt.subplots(1, 4, figsize=(23.5, 4.7))
    figure.subplots_adjust(wspace=0.55)
    for ax, (key, title, subtitle, fmt, cmap) in zip(axes, panels):
        grid = np.array([[float(table[(a, b)][key] or 'nan') for b in names]
                         for a in names])
        display = grid.copy()
        if key in ('jaccard_local', 'coverage_global'):
            np.fill_diagonal(display, np.nan)
        image = ax.imshow(display, cmap=cmap, aspect='equal')
        for i in range(len(names)):
            for j in range(len(names)):
                value = grid[i, j]
                if not np.isfinite(value):
                    ax.text(j, i, 'n/a', ha='center', va='center', fontsize=8,
                            color='#9AA4B2')
                    continue
                limit = np.nanmax(display)
                shade = display[i, j]
                ax.text(j, i, fmt % value, ha='center', va='center', fontsize=8.5,
                        color='white' if np.isfinite(shade) and shade > 0.62 * limit
                        else '#17202B')
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha='right', fontsize=9)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.set_title(f'{title}\n{subtitle}', fontsize=10.5, color='#17202B')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors='#344052')
        figure.colorbar(image, ax=ax, fraction=0.046, pad=0.10)
    axes[0].set_ylabel('source', fontsize=10.5)
    figure.text(0.5, -0.10, 'rows are the source library, columns the target; '
                'pooled Minis has eleven wild types, so its wild-type distances are n/a',
                ha='center', fontsize=10, color='#737E8D')
    save(figure, 'distance_and_overlap')


if __name__ == '__main__':
    fragility()
    distances()
    diversity()
    ruggedness()
    overlap()


def fitness_distributions():
    """Fitness distributions, before and after removing the plate gain."""
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.peak_characterization.landscapes import load_all
    landscapes = load_all()
    figure, axes = plt.subplots(1, 3, figsize=(16.5, 4.4))

    bins = np.linspace(1.2, 4.2, 70)
    for name in ORDER:
        values = np.array([r.log_raw for r in landscapes[name].records])
        axes[0].hist(values, bins=bins, histtype='step', density=True,
                     color=COLORS[name], linewidth=1.9, label=name)
    style(axes[0])
    axes[0].set_xlabel('log$_{10}$ brightness, raw', fontsize=10.5)
    axes[0].set_ylabel('density', fontsize=10.5)
    axes[0].set_title('As the frozen experiments see it\n'
                      'the plates disagree by up to 2.74x', fontsize=11, color='#17202B')
    axes[0].legend(frameon=False, fontsize=8.5)

    bins = np.linspace(-2.1, 0.6, 70)
    for name in ORDER:
        values = np.array([r.rel_wt for r in landscapes[name].records])
        axes[1].hist(values, bins=bins, histtype='step', density=True,
                     color=COLORS[name], linewidth=1.9, label=name)
    style(axes[1])
    axes[1].axvline(0, color='#737E8D', linewidth=.8)
    axes[1].axvline(-1.0, color='#C2CAD6', linewidth=.9, linestyle='--')
    axes[1].set_xlabel('log$_{10}$ brightness relative to own wild type', fontsize=10.5)
    axes[1].set_title('After each landscape is anchored to its own\n'
                      'wild-type control on the same plate', fontsize=11, color='#17202B')

    props = {r['landscape']: r for r in read('landscape_properties.csv')}
    x = np.arange(len(ORDER))
    dark = [float(props[n]['dark_fraction']) for n in ORDER]
    middle = [float(props[n]['informative_fraction']) for n in ORDER]
    bright = [1 - d - m for d, m in zip(dark, middle)]
    axes[2].bar(x, dark, 0.62, color='#3A4454', label='dark (>10-fold loss)')
    axes[2].bar(x, middle, 0.62, bottom=dark, color='#E69F00',
                label='measurable middle')
    axes[2].bar(x, bright, 0.62, bottom=np.array(dark) + np.array(middle),
                color='#9ED6BC', label='near wild type')
    style(axes[2])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(ORDER, rotation=20, ha='right', fontsize=9.5)
    axes[2].set_ylabel('fraction of the library', fontsize=10.5)
    axes[2].set_title('How much of each library carries usable signal',
                      fontsize=11, color='#17202B')
    axes[2].legend(frameon=False, fontsize=8.5, loc='lower right')
    save(figure, 'fitness_distributions')


ARM_TITLES = {
    'random': 'Equal size only\n(the published design)',
    'load': 'Equal size and identical\nlibrary-complexity profile',
    'fitness': 'Equal size and identical\nfitness profile',
}


def matched_transfer():
    """Does each source keep its advantage once the training sets are matched?

    Plotted as the within-target advantage, not the raw mean: each source
    faces a different set of targets (a peak can be scored on cgreGFP, which
    is easy; cgreGFP cannot be scored on itself), so raw means across sources
    are not comparable.  Subtracting each target's mean across sources makes
    them so.
    """
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.peak_characterization import analysis as A
    runs = A.read(A.RUNS)
    arms = [('random', 'log_raw'), ('load', 'log_raw'), ('fitness', 'log_raw')]
    budgets = {}
    for arm, scale in arms:
        sizes = [int(r['n_train']) for r in runs
                 if r['arm'] == arm and r['scale'] == scale and r['n_train']]
        budgets[arm] = int(np.median(sizes)) if sizes else 0

    figure, axes = plt.subplots(1, 2, figsize=(14.0, 4.9), sharey=True)
    width = 0.26
    for ax, model in zip(axes, ('ours', 'mlp_small')):
        x = np.arange(len(ORDER))
        for offset, (arm, scale) in zip((-width, 0.0, width), arms):
            values = {k: v for k, v in A.cells(runs, arm, scale, model).items()
                      if k[0] != k[1]}
            centred = A.within_target(values)
            per_source = {s: np.mean([v for (src, _), v in centred.items() if src == s])
                          for s in ORDER}
            ax.bar(x + offset, [per_source.get(s, np.nan) for s in ORDER], width,
                   label=f'{ARM_TITLES[arm]}  (n = {budgets[arm]:,})'.replace('\n', ' '),
                   color={'random': '#C2CAD6', 'load': '#56B4E9',
                          'fitness': '#0072B2'}[arm])
        style(ax, zero=True)
        ax.set_xticks(x)
        ax.set_xticklabels(ORDER, rotation=25, ha='right', fontsize=9.5)
        ax.set_title(MODEL_LABELS[model], fontsize=11.5, color='#17202B')
    axes[0].set_ylabel('transfer Spearman above the average source\n'
                       'for the same target', fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=8.5, loc='upper right')
    figure.suptitle('cgreGFP stays the best source under every matching rule',
                    fontsize=12.5, color='#17202B', y=1.02)
    figure.text(0.5, -0.13, 'Each bar is the mean, over the held-out targets, of how '
                'far that source scores above the average source on the same target. '
                'Budgets differ\nbetween arms because each matching rule has its own '
                'common support, so compare sources within an arm, not arms with each '
                'other.',
                ha='center', fontsize=9, color='#737E8D')
    save(figure, 'matched_transfer')


def model_by_arm():
    """Our model against the MLP, within each matching rule."""
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.peak_characterization import analysis as A
    runs = A.read(A.RUNS)
    arms = [('random', 'log_raw'), ('load', 'log_raw'), ('fitness', 'log_raw'),
            ('distance', 'log_raw')]
    arms = [a for a in arms if any(r['arm'] == a[0] and r['scale'] == a[1]
                                   and r['model'] != 'infeasible' for r in runs)]
    labels = {'random': 'equal size', 'load': 'library complexity',
              'fitness': 'fitness profile', 'distance': 'distance (pairwise)'}
    figure, ax = plt.subplots(figsize=(9.2, 4.6))
    x = np.arange(len(arms))
    for offset, model in zip((-0.26, 0.0, 0.26), ('ours', 'ours_descr', 'mlp_small')):
        means, errors, sizes = [], [], []
        for arm, scale in arms:
            values = [float(r['spearman']) for r in runs
                      if r['arm'] == arm and r['scale'] == scale
                      and r['model'] == model and r['source'] != r['target']
                      and r['spearman']]
            means.append(float(np.mean(values)) if values else np.nan)
            errors.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0)
            sizes.append(len(values))
        ax.bar(x + offset, means, 0.25, yerr=errors, capsize=2.5,
               color=MODEL_COLORS[model], label=MODEL_LABELS[model],
               error_kw=dict(ecolor='#737E8D', lw=1))
    style(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{labels[a]}\n' for a, _ in arms], fontsize=10)
    ax.set_ylabel('transfer Spearman', fontsize=10.5)
    ax.set_title('Matching the training sets costs the MLP much more than it costs us',
                 fontsize=12, color='#17202B')
    ax.legend(frameon=False, fontsize=9)
    figure.text(0.5, -0.10, 'All held-out source-target cells and five seeds pooled; '
                'whiskers are the standard deviation across cells.\nThe arms have '
                'different budgets, so read the gap between models within an arm.',
                ha='center', fontsize=9, color='#737E8D')
    save(figure, 'model_by_arm')


def transfer_vs_distance():
    """Transfer quality against how far the source sits from the target."""
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.peak_characterization import analysis as A
    from scipy import stats as st
    runs = A.read(A.RUNS)
    pairwise = {(r['source'], r['target']): r
                for r in A.read(RESULTS / 'pairwise_distances.csv')}
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), sharey=True)
    for ax, model in zip(axes, ('ours', 'mlp_small')):
        values = {k: v for k, v in A.cells(runs, 'random', 'log_raw', model).items()
                  if k[0] != k[1]}
        x, y, colors = [], [], []
        for (source, target), value in values.items():
            distance = pairwise[(source, target)]['median_nearest_neighbour']
            if distance in ('', 'nan'):
                continue
            x.append(float(distance))
            y.append(value)
            colors.append(COLORS[source])
        ax.scatter(x, y, s=95, c=colors, edgecolor='white', linewidth=1.2, zorder=3)
        if len(x) > 4:
            result = st.spearmanr(x, y)
            ax.text(0.97, 0.95, f'Spearman {result.statistic:+.2f}  '
                                f'(p = {result.pvalue:.1e})',
                    transform=ax.transAxes, ha='right', va='top', fontsize=9.5,
                    color='#344052')
        style(ax)
        ax.set_xlabel('median distance from a target genotype to the\n'
                      'nearest source genotype', fontsize=10.5)
        ax.set_title(MODEL_LABELS[model], fontsize=11.5, color='#17202B')
    axes[0].set_ylabel('transfer Spearman', fontsize=10.5)
    handles = [plt.Line2D([], [], marker='o', linestyle='', color=COLORS[n],
                          markersize=9, label=n) for n in ORDER]
    axes[1].legend(handles=handles, frameon=False, fontsize=8.5, title='source',
                   title_fontsize=8.5, loc='lower left')
    save(figure, 'transfer_vs_distance')


def property_correlations():
    """What explains transfer, once each target's own difficulty is removed."""
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.peak_characterization import analysis as A
    rows, _ = A.build(arm='random', scale='log_raw', model='ours')
    rows = sorted(rows, key=lambda r: abs(r['spearman_within_target']))
    figure, ax = plt.subplots(figsize=(9.6, 6.4))
    y = np.arange(len(rows))
    colors = ['#0072B2' if r['kind'] == 'pair' else '#E69F00' for r in rows]
    ax.barh(y, [r['spearman_within_target'] for r in rows], 0.68, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels([r['label'] for r in rows], fontsize=9.5)
    style(ax)
    ax.xaxis.grid(True, color='#DDE2EA', linestyle=':', linewidth=.9)
    ax.yaxis.grid(False)
    ax.axvline(0, color='#737E8D', linewidth=.8)
    ax.set_xlabel('Spearman correlation with transfer quality,\n'
                  "after removing each target's mean", fontsize=10.5)
    ax.set_title('What makes a source transfer well', fontsize=12.5, color='#17202B')
    handles = [plt.Rectangle((0, 0), 1, 1, color='#0072B2',
                             label='property of the source-target pair'),
               plt.Rectangle((0, 0), 1, 1, color='#E69F00',
                             label='property of the source alone')]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc='lower right')
    save(figure, 'property_correlations')


def fragility_advantage():
    """Distance-matched contrasts: two sources, same distance, different fragility."""
    rows = [r for r in read('matched_distance_contrasts.csv') if r['comparable'] == '1']
    figure, axes = plt.subplots(1, 2, figsize=(14.4, 4.4))
    key = {}
    for row in rows:
        if row['model'] == 'ours':
            key[(row['target'], row['wt_hamming'])] = float(row['advantage_of_fragile'])
    for ax, model in zip(axes, ('ours', 'mlp_small')):
        subset = [r for r in rows if r['model'] == model]
        subset = sorted(subset, key=lambda r: key[(r['target'], r['wt_hamming'])])
        y = np.arange(len(subset))
        for i, row in enumerate(subset):
            flat, fragile = float(row['flat_spearman']), float(row['fragile_spearman'])
            ax.annotate('', xy=(fragile, i), xytext=(flat, i),
                        arrowprops=dict(arrowstyle='-|>', color='#9AA4B2',
                                        linewidth=1.6, shrinkA=3, shrinkB=3))
            ax.scatter([flat], [i], s=90, color='#56B4E9', edgecolor='white',
                       linewidth=1.2, zorder=3)
            ax.scatter([fragile], [i], s=90, color='#D55E00', edgecolor='white',
                       linewidth=1.2, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(
            [f"{r['fragile_source']} vs {r['flat_source']} → {r['target']}"
             f"   (both at {r['wt_hamming']})" for r in subset], fontsize=8.5)
        style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color='#DDE2EA', linestyle=':', linewidth=.9)
        advantage = np.mean([float(r['advantage_of_fragile']) for r in subset])
        wins = sum(float(r['advantage_of_fragile']) > 0 for r in subset)
        ax.set_title(f'{MODEL_LABELS[model]}\nfragile source wins {wins}/{len(subset)}, '
                     f'mean {advantage:+.3f}', fontsize=11, color='#17202B')
        ax.set_xlabel('transfer Spearman', fontsize=10.5)
    handles = [plt.Line2D([], [], marker='o', linestyle='', color='#D55E00',
                          markersize=9, label='the more fragile source'),
               plt.Line2D([], [], marker='o', linestyle='', color='#56B4E9',
                          markersize=9, label='the flatter source')]
    axes[0].legend(handles=handles, frameon=False, fontsize=9, loc='upper left')
    figure.suptitle('Hold the distance exactly, and the fragile source still wins',
                    fontsize=12.5, color='#17202B', y=1.02)
    figure.text(0.5, -0.07, 'Each row is one target and two sources whose wild types '
                'sit the same Hamming distance from it,\nand whose dark fraction at '
                'three substitutions differs by at least 0.20.',
                ha='center', fontsize=9, color='#737E8D')
    save(figure, 'fragility_advantage')
