from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
DATOS = ROOT / 'datos_figuras'
SALIDA = ROOT / 'figuras' / 'anexos'
SALIDA.mkdir(parents=True, exist_ok=True)
BASES = ['Sonar', 'Heart', 'Liver', 'Iono', 'WBC', 'AUS', 'DIA', 'GC',
         'Splice', 'Solar', 'Yeast3', 'Yeast4', 'Titanic', 'Segment0', 'Image', 'Waveform']
MODELOS = ['NPSVM', 'NPSVM_mod']
KERNELS = ['Lineal', 'RBF']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})


def guardar(fig, nombre):
    ruta = SALIDA / nombre
    fig.savefig(ruta, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(ruta)


def diferencias_metricas():
    datos = pd.read_csv(DATOS / 'metricas_cv10.csv')
    assert len(datos) == 64 and datos['Seleccion'].eq('BACCU').all()
    assert datos['folds_validos'].eq(10).all()
    for metrica, nombre in [('ACCU', 'accu_diferencias.png'), ('F1', 'f1_diferencias.png')]:
        fig, ax = plt.subplots(figsize=(7.5, 6.6), layout='constrained')
        y = np.arange(len(BASES))
        for i, kernel in enumerate(KERNELS):
            tabla = datos.loc[datos.Kernel.eq(kernel)].pivot(index='Base', columns='Modelo', values=metrica+'_media').reindex(BASES)
            assert tabla[MODELOS].notna().all().all()
            delta = 100 * (tabla['NPSVM_mod'] - tabla['NPSVM'])
            ax.barh(y + (i-0.5)*0.36, delta, height=0.34, label=kernel)
        ax.set_yticks(y, BASES)
        ax.invert_yaxis()
        ax.axvline(0, color='0.25', linewidth=0.9)
        ax.set_xlabel(f'Diferencia de {metrica} (puntos porcentuales)')
        ax.set_title(f'NPSVM regularizado − NPSVM original: {metrica}')
        ax.legend(loc='lower right')
        ax.grid(axis='x', alpha=0.2)
        ax.set_axisbelow(True)
        guardar(fig, nombre)


def leer_solar(kernel):
    datos = pd.read_csv(DATOS / f'solar_{kernel}.csv')
    datos = datos.loc[datos.Estado.eq('OK') & datos.folds_validos.eq(10)].copy()
    assert len(datos) == 2700 and datos.epsilon.nunique() == 6
    assert datos.BACCU_media.between(0, 1).all()
    return datos


def mapas_solar():
    historias = {k: leer_solar(k) for k in ['lineal', 'rbf']}
    tablas = {}
    for kernel, datos in historias.items():
        x, y = ('C3', 'C1') if kernel == 'lineal' else ('p_kernel', 'C')
        for modelo in MODELOS:
            d = datos.loc[datos.Modelo.eq(modelo)]
            assert d.groupby([y, x]).epsilon.nunique().eq(6).all()
            t = d.pivot_table(index=y, columns=x, values='BACCU_media', aggfunc='max') * 100
            assert t.shape == (15, 15) and t.notna().all().all()
            tablas[kernel, modelo] = t
    vmin = min(t.to_numpy().min() for t in tablas.values())
    vmax = max(t.to_numpy().max() for t in tablas.values())
    for kernel in historias:
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.7), layout='constrained')
        for ax, modelo in zip(axs, MODELOS):
            t = tablas[kernel, modelo]
            im = ax.imshow(t.to_numpy(), origin='lower', aspect='equal', vmin=vmin, vmax=vmax, cmap='viridis')
            ax.set_xticks(range(0, 15, 2), [str(int(round(np.log2(v)))) for v in t.columns[::2]])
            ax.set_yticks(range(0, 15, 2), [str(int(round(np.log2(v)))) for v in t.index[::2]])
            ax.set_xlabel(r'$\log_2(C_{\mathrm{sep}})$' if kernel == 'lineal' else r'$\log_2(\sigma^2)$')
            ax.set_ylabel(r'$\log_2(C_{\mathrm{prox}})$' if kernel == 'lineal' else r'$\log_2(C)$')
            ax.set_title(modelo.replace('_mod', ' regularizado'))
        fig.colorbar(im, ax=axs, shrink=0.85, label='Máxima BACCU media (%)')
        fig.suptitle(f'Solar ({kernel.upper() if kernel == "rbf" else kernel}): máximo sobre los seis valores de ε')
        guardar(fig, f'solar_{kernel}.png')


def pneumonia():
    datos = pd.read_csv(DATOS / 'pneumonia_confusion.csv')
    modelos = ['SVM', 'TWSVM', 'TBSVM', 'NPSVM', 'NPSVM_mod']
    assert len(datos) == 10
    assert (datos.TN + datos.FP).eq(234).all() and (datos.TP + datos.FN).eq(390).all()
    datos['Sensibilidad'] = 100 * datos.TP / (datos.TP + datos.FN)
    datos['Especificidad'] = 100 * datos.TN / (datos.TN + datos.FP)
    fig, axs = plt.subplots(1, 2, figsize=(10.1, 4.7), sharey=True, layout='constrained')
    for ax, kernel in zip(axs, KERNELS):
        d = datos.loc[datos.Kernel.eq(kernel)].set_index('Modelo').reindex(modelos)
        x = np.arange(len(modelos))
        for i, metrica in enumerate(['Sensibilidad', 'Especificidad']):
            barras = ax.bar(x + (i-0.5)*0.36, d[metrica], width=0.34, label=metrica)
            ax.bar_label(barras, fmt='%.1f', fontsize=7, padding=2)
        ax.set_xticks(x, ['SVM', 'TWSVM', 'TBSVM', 'NPSVM', 'NPSVM\nmod'], rotation=25, ha='right')
        ax.set_ylim(0, 109)
        ax.set_title(kernel)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
    axs[0].set_ylabel('Porcentaje (%)')
    axs[0].legend(loc='lower left', fontsize=9)
    fig.suptitle('PneumoniaMNIST: sensibilidad y especificidad en prueba')
    guardar(fig, 'pneumonia_sens_esp.png')


if __name__ == '__main__':
    diferencias_metricas()
    mapas_solar()
    pneumonia()
