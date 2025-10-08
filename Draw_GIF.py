#%% Import libraries

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct  6 09:44:02 2025

@author: dunkan
"""
import re
import math
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import os as os
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.animation import FuncAnimation, PillowWriter

os.chdir('/home/dunkan/Documentos/Articulos/SSH/Transporte/')

#%% Functions


class GIF:
    """
    Clase para cargar datos por bloques desde .dat/.txt y generar GIFs con una retícula
    cuadrada formada por:
      - una columna vertical (sitios 296..306) de rombos (cuadrados rotados 45º)
      - una fila horizontal a la derecha del sitio 301 (sitios 602..621) de círculos.

    Interfaz pública:
      - load_data(path_in) -> pd.DataFrame
      - Make_GIF(path_in, path_out, **overrides)

    Configuración base en __init__ (sobrescribible por llamada a Make_GIF):
      - palette: 'azul' | 'rojo' | 'gris' o nombre de cmap (matplotlib/seaborn)
      - vmin, vmax (escala global)
      - scale: 'linear' | 'log' | 'gamma'
      - gamma_value (solo si scale='gamma')
      - spacing (separación de la retícula)
      - marker_scale (tamaño relativo; radio de círculo y semidiagonal del rombo)
      - transparent (fondo transparente)
      - show_colorbar (False por defecto)
      - sites_vertical, sites_horizontal (por defecto 296..306 y 602..621)
    """

    def __init__(
        self,
        palette: str = "azul",
        vmin: float = 0.0,
        vmax: float = 1.0,
        scale: str = "linear",       # 'linear' | 'log' | 'gamma'
        gamma_value: float = 0.5,    # solo aplica si scale='gamma'
        spacing: float = 1.0,
        marker_scale: float = 0.35,
        transparent: bool = False,
        show_colorbar: bool = False,
        sites_vertical: Iterable[int] = range(296, 307),   # 296..306
        sites_horizontal: Iterable[int] = range(602, 622), # 602..621
    ):
        self.palette = palette
        self.vmin = vmin
        self.vmax = vmax
        self.scale = scale
        self.gamma_value = gamma_value
        self.spacing = spacing
        self.marker_scale = marker_scale
        self.transparent = transparent
        self.show_colorbar = show_colorbar
        self.sites_vertical = list(sites_vertical)
        self.sites_horizontal = list(sites_horizontal)

        self.df: Optional[pd.DataFrame] = None
        self._last_loaded_path: Optional[str] = None

    # ====================== MÉTODOS PÚBLICOS ======================

    def load_data(self, path_in: str) -> pd.DataFrame:
        """
        Carga un .dat/.txt con bloques separados por líneas en blanco.
        Devuelve y guarda un DataFrame donde:
          - Fila 0: índices de sitio (int), orden = [296..306] + [602..621]
          - Filas 1..: frames temporales (float), misma orden de columnas

        Lanza ValueError si faltan sitios requeridos.
        """
        df = self._load_data(path_in)
        self.df = df
        self._last_loaded_path = path_in
        return df

    def Make_GIF(
        self,
        path_in: str,
        path_out: str,
        *,
        # sobrescrituras opcionales respecto a la config base
        palette: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        scale: Optional[str] = None,
        gamma_value: Optional[float] = None,
        spacing: Optional[float] = None,
        marker_scale: Optional[float] = None,
        transparent: Optional[bool] = None,
        show_colorbar: Optional[bool] = None,
        sites_vertical: Optional[Iterable[int]] = None,
        sites_horizontal: Optional[Iterable[int]] = None,
        # parámetros propios de la animación por llamada
        fps: int = 20,
        dpi: int = 300,
    ) -> None:
        """
        Genera el GIF en path_out usando path_in (recarga si no coincide con cache).
        Permite sobrescribir cualquier parámetro base de la instancia.
        """
        # Usar df cacheado si coincide el path; si no, recargar
        if self.df is None or self._last_loaded_path != path_in:
            self.load_data(path_in)

        # Resolver parámetros efectivos (base de instancia, con overrides por llamada)
        palette = self._resolve(palette, self.palette)
        vmin = self._resolve(vmin, self.vmin)
        vmax = self._resolve(vmax, self.vmax)
        scale = self._resolve(scale, self.scale).lower()
        gamma_value = self._resolve(gamma_value, self.gamma_value)
        spacing = self._resolve(spacing, self.spacing)
        marker_scale = self._resolve(marker_scale, self.marker_scale)
        transparent = self._resolve(transparent, self.transparent)
        show_colorbar = self._resolve(show_colorbar, self.show_colorbar)
        sites_vertical = list(self._resolve(sites_vertical, self.sites_vertical))
        sites_horizontal = list(self._resolve(sites_horizontal, self.sites_horizontal))

        # Preparar datos
        sites, frames = self._df_to_frames(self.df)
        site_to_idx = {s: i for i, s in enumerate(sites)}

        # Comprobar que estén todos los sitios requeridos
        self._assert_sites_present(site_to_idx, sites_vertical, sites_horizontal)

        # Layout (coordenadas en retícula)
        coords, order_v, order_h, y_center = self._build_layout(
            sites_vertical=sites_vertical,
            sites_horizontal=sites_horizontal,
            spacing=spacing
        )

        # Figura y ejes
        fig, ax = self._setup_figure_axes(coords, spacing, dpi, transparent)

        # Colormap
        cmap = self._get_cmap_flexible(palette)

        # Crear parches (rombos para vertical; círculos para horizontal)
        patches = self._create_patches(ax, coords, order_v, order_h, spacing, marker_scale)

        # Escala efectiva para normalización (global)
        # Para 'log', necesitamos vmin > 0: buscamos el mínimo positivo en los datos
        eff_vmin = vmin
        if scale == "log":
            # mínimo positivo global en los frames seleccionados
            with np.errstate(invalid="ignore"):
                positives = frames[frames > 0]
            data_min_pos = np.nanmin(positives) if positives.size > 0 else np.inf
            # si no hay positivos, evitamos problemas definiendo algo minúsculo
            if not np.isfinite(data_min_pos):
                data_min_pos = 1e-12
            eff_vmin = max(vmin, data_min_pos, 1e-12)
        eff_vmax = vmax if vmax > eff_vmin else eff_vmin + 1e-12

        # Colorbar opcional
        cbar = None
        if show_colorbar:
            norm = self._make_norm(scale, eff_vmin, eff_vmax, gamma_value)
            sm = cm.ScalarMappable(norm=norm, cmap=cmap)
            cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(r"$|\psi|^2$", rotation=0, labelpad=12)
            cbar.outline.set_visible(False)
            cbar.ax.tick_params(length=0)

        # Animación
        anim = self._build_animation(
            fig=fig,
            frames=frames,
            patches=patches,
            site_to_idx=site_to_idx,
            cmap=cmap,
            vmin=eff_vmin,
            vmax=eff_vmax,
            scale=scale,
            gamma_value=gamma_value,
            fps=fps
        )

        # Guardado
        writer = PillowWriter(fps=fps)
        anim.save(path_out, writer=writer, dpi=dpi,
                  savefig_kwargs={"transparent": transparent})
        plt.close(fig)

    # ====================== MÉTODOS PRIVADOS ======================

    @staticmethod
    def _resolve(override, default):
        return default if override is None else override

    def _load_data(self, path: str) -> pd.DataFrame:
        """
        Lee el archivo por bloques (separados por una o más líneas en blanco),
        filtra a los sitios deseados y construye el DataFrame con:
          - fila 0: sitios (int) en orden [vertical]+[horizontal]
          - filas 1..: valores por tiempo (float)
        """
        with open(path, "r") as f:
            content = f.read().strip()

        blocks = [b for b in re.split(r"\n\s*\n", content) if b.strip()]

        # Orden de columnas: primero vertical (abajo->arriba), luego horizontal (izq->der)
        sites_order = list(self.sites_vertical) + list(self.sites_horizontal)

        rows: List[List[float]] = []
        rows.append(sites_order)  # fila 0 = sitios

        for b in blocks:
            data = {}
            for line in b.splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        s = int(parts[0])
                        v = float(parts[1])
                        data[s] = v
                    except ValueError:
                        continue
            # construir fila en orden de sites_order
            row = [data.get(s, float("nan")) for s in sites_order]
            rows.append(row)

        df = pd.DataFrame(rows)
        return df

    @staticmethod
    def _df_to_frames(df: pd.DataFrame) -> Tuple[List[int], np.ndarray]:
        sites = df.iloc[0].astype(int).tolist()
        frames = df.iloc[1:].to_numpy(dtype=float)
        return sites, frames

    @staticmethod
    def _assert_sites_present(site_to_idx: dict, sites_vertical: List[int], sites_horizontal: List[int]) -> None:
        missing_v = [s for s in sites_vertical if s not in site_to_idx]
        missing_h = [s for s in sites_horizontal if s not in site_to_idx]
        if missing_v or missing_h:
            raise ValueError(
                f"Faltan sitios en los datos: "
                f"vertical ausentes={missing_v}, horizontal ausentes={missing_h}"
            )

    @staticmethod
    def _build_layout(
        sites_vertical: Iterable[int],
        sites_horizontal: Iterable[int],
        spacing: float
    ):
        """
        Devuelve:
          - coords: {site: (x,y)}
          - order_vertical: lista (abajo->arriba)
          - order_horizontal: lista (izq->der)
          - y_center: y del sitio 301
        """
        coords = {}
        order_vertical = list(sites_vertical)
        y0 = min(order_vertical)
        for s in order_vertical:
            y = (s - y0) * spacing
            coords[s] = (0.0, y)

        # y del 301 (centro)
        y_center = (301 - y0) * spacing

        order_horizontal = list(sites_horizontal)
        for i, s in enumerate(order_horizontal, start=1):
            x = i * spacing
            coords[s] = (x, y_center)

        return coords, order_vertical, order_horizontal, y_center

    @staticmethod
    def _setup_figure_axes(coords: dict, spacing: float, dpi: int, transparent: bool):
        width_units = max(x for x, y in coords.values()) + spacing
        height_units = max(y for x, y in coords.values()) + spacing
        fig_w = max(3.0, width_units * 0.6)
        fig_h = max(3.0, height_units * 0.6)

        facecolor = "white" if not transparent else (0, 0, 0, 0)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi, facecolor=facecolor)
        ax.set_facecolor("none" if transparent else "white")

        xs = [xy[0] for xy in coords.values()]
        ys = [xy[1] for xy in coords.values()]
        x_min, x_max = min(xs) - spacing * 0.6, max(xs) + spacing * 0.6
        y_min, y_max = min(ys) - spacing * 0.6, max(ys) + spacing * 0.6
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        return fig, ax

    def _get_cmap_flexible(self, name_or_alias: str):
        """
        Acepta alias 'azul'/'rojo'/'gris' o nombres de cmap.
        Intenta seaborn (si está) y cae a matplotlib con fallbacks razonables.
        """
        alias = name_or_alias.strip().lower()
        if alias in ("azul", "blue", "blues"):
            target = "Blues"
        elif alias in ("rojo", "red", "reds"):
            target = "Reds"
        elif alias in ("gris", "grises", "gray", "grey", "greys"):
            target = "Greys"
        else:
            target = name_or_alias

        cmap = None
        try:
            import seaborn as sns
            try:
                cmap = sns.color_palette(target, as_cmap=True)
            except Exception:
                cmap = None
        except Exception:
            pass

        if cmap is None:
            try:
                cmap = cm.get_cmap(target)
            except Exception:
                fam = target.lower()
                if "red" in fam or "rojo" in fam:
                    cmap = cm.get_cmap("Reds")
                elif "grey" in fam or "gray" in fam or "gris" in fam:
                    cmap = cm.get_cmap("Greys")
                else:
                    cmap = cm.get_cmap("Blues")
        return cmap

    def _make_norm(self, scale: str, vmin: float, vmax: float, gamma_value: float):
        """
        Devuelve un objeto Normalize compatible con colorbar para la escala pedida.
        """
        eps = 1e-12
        if scale == "log":
            # LogNorm requiere vmin>0 y vmin<vmax
            vmin_eff = max(vmin, eps)
            vmax_eff = max(vmax, vmin_eff + eps)
            return colors.LogNorm(vmin=vmin_eff, vmax=vmax_eff, clip=False)
        elif scale == "gamma":
            # PowerNorm con gamma<1 realza valores pequeños
            gamma_eff = float(gamma_value) if gamma_value is not None else 0.5
            return colors.PowerNorm(gamma=gamma_eff, vmin=vmin, vmax=vmax, clip=False)
        else:
            return colors.Normalize(vmin=vmin, vmax=vmax, clip=False)

    def _value_to_rgba(self, v: float, vmin: float, vmax: float, cmap, scale: str, gamma_value: float):
        """
        Normaliza un valor escalar según la escala pedida y lo mapea a RGBA.
        """
        norm = self._make_norm(scale, vmin, vmax, gamma_value)
        return cmap(norm(v))

    def _create_patches(
        self,
        ax,
        coords: dict,
        order_v: List[int],
        order_h: List[int],
        spacing: float,
        marker_scale: float
    ):
        patches = {}
        circle_radius = marker_scale * spacing
        diamond_semidiag = marker_scale * spacing

        # Rombos para vertical
        for s in order_v:
            x, y = coords[s]
            diamond = RegularPolygon(
                (x, y), numVertices=4, radius=diamond_semidiag,
                orientation=math.pi/4, ec="black", fc="white", lw=1.0
            )
            ax.add_patch(diamond)
            patches[s] = diamond

        # Círculos para horizontal
        for s in order_h:
            x, y = coords[s]
            circ = Circle((x, y), radius=circle_radius, ec="black", fc="white", lw=1.0)
            ax.add_patch(circ)
            patches[s] = circ

        return patches

    def _build_animation(
        self,
        *,
        fig,
        frames: np.ndarray,
        patches: dict,
        site_to_idx: dict,
        cmap,
        vmin: float,
        vmax: float,
        scale: str,
        gamma_value: float,
        fps: int
    ):
        def update(i_frame: int):
            vals = frames[i_frame]
            for s, patch in patches.items():
                v = float(vals[site_to_idx[s]])
                patch.set_facecolor(self._value_to_rgba(v, vmin, vmax, cmap, scale, gamma_value))
            return tuple(patches.values())

        anim = FuncAnimation(
            fig, update, frames=frames.shape[0],
            interval=1000.0 / max(1, fps), blit=True
        )
        return anim

#%% Make the GIF

Animation = GIF(scale = 'gamma', gamma_value=0.3)

Animation.Make_GIF(path_in="./Datos/wf_position_ic_delta_ip620_k1.57_N621Nlead601Nssh20w1J1Gamma0.3v0.1_t300.dat", 
                   path_out='./Bulk.gif', fps=10, show_colorbar=True)

Animation.Make_GIF(path_in="./Datos/wf_position_ic_delta_ip602_k1.57_N621Nlead601Nssh20w1J1Gamma0.3v0.1_t300.dat", 
                   path_out='./Near_top.gif', fps=10, palette='red', show_colorbar=True)

Animation.Make_GIF(path_in="./Datos/wf_position_ic_delta_ip621_k1.57_N621Nlead601Nssh20w1J1Gamma0.3v0.1_t300.dat", 
                   path_out='./BIC.gif', fps=10, palette='grey', show_colorbar=True)
