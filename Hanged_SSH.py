#%% Import libraries
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 12 15:06:09 2025

@author: dunkan
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os as os

from scipy.linalg import block_diag
from scipy.integrate import simpson
from matplotlib import gridspec
from typing import List
from matplotlib.ticker import FuncFormatter, ScalarFormatter

os.chdir('/home/dunkan/Documentos/Articulos/SSH/Transporte') 

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "Times New Roman"
    })

#%% Usefull functions

def createletters(axs, Axis3D = [], coord = [0.04, 0.92], ni = 0, SMALL_SIZE = 30, color = 'k'):
    letters = [r'a)', r'b)', r'c)', r'd)', r'e)', r'f)', r'g)', r'h)', r'i)', r'j)', r'k)']
    
    for n, ax in enumerate(axs):
        n += ni
        if n in Axis3D:
            ax.text2D(coord[0], coord[1], letters[n], transform=ax.transAxes, color = color, size = SMALL_SIZE, weight='bold')
        else:
            ax.text(coord[0], coord[1], letters[n], transform=ax.transAxes, color = color, size=SMALL_SIZE, weight='bold')      

        
#%% Classes
class Hanged_Chain:
    
    def __init__(self, N, v, J, tc, w = 1, Gamma = None):
        
        self.N = N
        self.v = v
        self.w = w
        self.tc = tc
        self.J = J
        self.Gamma = Gamma
        
    def k(self, E):
        return np.arccos(-E/(2*self.J))
    
    def SSH_Spectra(self, vs: np.ndarray):
        """
        Computes the spectra of the SSH-Chain against v

        Parameters
        ----------
        vs : np.ndarray
            List of values of v

        Returns
        -------
        np.ndarray
            Spectra.

        """
        
        w, N = self.w, self.N
        def H(v):
            
            c = np.array([[0,v], [v,0]])
            u = np.array([[0,0], [w,0]])
            d = np.array([[0,w], [0,0]])
            
            cc = block_diag(*([c]*N)) 
            shift = c.shape[1]
            uu = block_diag(*([u]*N)) 
            uu = np.hstack((np.zeros((uu.shape[0], shift)), uu[:,:-shift]))
            dd = block_diag(*([d]*N)) 
            dd = np.hstack((dd[:,shift:],np.zeros((uu.shape[0], shift))))
            return cc+uu+dd
        
        return np.array([np.linalg.eigvalsh(H(v)) for v in vs])
    
    
    def Plot_Transmission(self, E: (float, np.ndarray), 
                          Gamma: float = None, 
                          return_val: bool = False):
        """
        Calculates and plots the transmission through the lead.

        Parameters
        ----------
        E : (float, np.ndarray)
            Energy.
        Gamma : float, optional
            Lead-chain coupling parameter in the wide-band limit. 
            The default is None.
        return_val : bool, optional
            If True, it returns the value of the transmission coefficient. 
            The default is False.

        Returns
        -------
        t : TYPE
            DESCRIPTION.

        """
        
        v, w, N, tc, J = self.v, self.w, self.N, self.tc, self.J
        
        k = self.k(E)
        
        Gamma = (Gamma if Gamma else 2*tc**2/(J*w))
        
        q = lambda E: np.arccos((E**2 - v**2 - w**2 + 0j)/(2*v*w))
        ta = lambda E: -1j*np.log(-E / (v + w*np.exp(-1j*q(E))))
        
        tt = 1 - 1j * Gamma * np.sin(q(E) * N) / \
                    (np.sin(k) * np.sin(q(E) * (N+1) - ta(E)))
                    
        t = np.abs(1/tt)**2
        
        plt.figure(dpi=300)
        plt.plot(E,t)
        plt.ylabel(r'Transmission [$e^2/\hbar$]')
        plt.xlabel(r'E [$w$]')
        plt.show()
        
        if return_val:
            return t
        
    def Map_Transmission(self, E: (float, np.ndarray), 
                         var: str, 
                         map_values: np.ndarray,
                         show_imag: bool = True,
                         spectra: bool = False,
                         save_fig: bool = False, 
                         name_fig: str = None,
                         imag_dict: str = None):
        """
        Create and plot a map of the conductance against energy and variable
        'var' in units of e^2/hbar.

        Parameters
        ----------
        E : (float, np.ndarray)
            Energy.
        var : str
            Variable to use as the second variable in the map.
        map_values : np.ndarray
            Values of the variable 'var' to use in the map.
        show_imag : bool, optional
            If True, it plots all the calculated features. 
            The default is True.
        spectra : bool, optional
            If True, it shows the spectra of the SSH-chain. 
            The default is False.
        save_fig : bool, optional
            If True, it saves the figure with the name 'name_fig' in the 
            directory 'imag_dict'. 
            The default is False.
        name_fig : str
            Variable to use as the second variable in the map. The output format
            is PNG.
            The default is None
        imag_dict : str
            Name of the directory where the images are saved.
            The default is None

        Raises
        ------
        ValueError
            If var is not a parameter inside self, an error is raised.

        Returns
        -------
        Plot of the conductance.

        """
        
        if var not in self.__dict__.keys():
            raise ValueError(f"The variable '{var}' is not an allowed parameter"
                             " for the mapping.")
            
        E_grid, var_grid = np.meshgrid(E, map_values, indexing='ij')
        
        params = self.__dict__.copy()
        params[var] = var_grid
        
        v, w, N, tc, J = params['v'], params['w'], params['N'], params['tc'], \
                                                                    params['J']
        
        k = self.k(E_grid)
        
        Gamma = (params['Gamma'] if np.any(params['Gamma']) else 2*tc**2/(J*w))
        
        q = lambda E: np.arccos((E**2 - v**2 - w**2 + 0j)/(2*v*w))
        ta = lambda E: -1j*np.log(-E / (v + w*np.exp(-1j*q(E))))
        
        tt = 1 - 1j * Gamma * np.sin(q(E_grid) * N) / \
                    (np.sin(k) * np.sin(q(E_grid) * (N+1) - ta(E_grid)))
                    
        t = np.abs(1/tt)**2
        
        #Plot   
        if show_imag:
        
            E_edges = np.linspace(E.min(), E.max(), len(E) + 1)
            var_edges = np.linspace(map_values.min(), map_values.max(), 
                                                        len(map_values) + 1)
        
            fig, ax = plt.subplots(dpi=300)
            mesh = ax.pcolormesh(var_edges, E_edges, t, shading='auto', 
                                                             cmap='inferno')
        
            fig.colorbar(mesh, ax=ax, label=r'Transmission [$e^2/\hbar$]')
            ax.set_ylabel(r'E [$w$]')
            
            if (spectra and var=='v'):
                E = self.SSH_Spectra(map_values)
                plt.plot(map_values, E, linewidth = 1, color = 'w', 
                                                         linestyle='dashed')
            
            if var == 'Gamma':
                ax.set_xlabel(r'$\Gamma$')
            else:
                ax.set_xlabel(var+r' [$w$]')
        
            plt.tight_layout()
            
            if save_fig:
                imag_dict = (imag_dict if imag_dict else './')
                name_fig = (name_fig if name_fig else f'transmission_map_{var}')
                plt.savefig(imag_dict + name_fig + '.png')
            plt.show()
        
        return t
        
        
        
    def Density_of_States(self, E: (float, np.ndarray),
                          v: float,
                          norm: bool = False):
        """
        Computes the density of states for a given value of v

        Parameters
        ----------
        E : (float, np.ndarray)
            Energy.
        v : float
            Intracell hopping.

        Returns
        -------
        DOS : TYPE
            DESCRIPTION.

        """

        w, N, J = self.w, self.N, self.J
        
        k = self.k(E)
        
        if self.Gamma:
            Gamma = self.Gamma
            tc = np.sqrt(J * w * Gamma/2)
        else:
            tc = self.tc
            Gamma = 2*tc**2/(J*w)
        
        q = lambda E: np.arccos((E**2 - v**2 - w**2 + 0j)/(2*v*w))
        ta = lambda E: -1j*np.log(-E / (v + w*np.exp(-1j*q(E))))
        
        tt = 1/(1 - 1j * Gamma * np.sin(q(E) * N) /    
                                    (np.sin(k) * np.sin(ta(E) - q(E) * (N+1))))
        
        Psi_A = lambda j: -tc*tt*np.sin(q(E) * (N+1-j)) / \
                                                (w*np.sin(ta(E) - q(E)*(N+1)))
        Psi_B = lambda j: -tc*tt*np.sin(q(E) * (N+1-j) - ta(E)) / \
                                                (w*np.sin(ta(E) - q(E)*(N+1)))
                                                
        fdo = np.array([[Psi_A(j), Psi_B(j)] for j in range(1, N+1)])
        
        DOS = np.nan_to_num(np.sum(np.sum(np.abs(fdo)**2, axis=0), axis=0))

        if norm:
            return DOS/simpson(y=DOS, x=E)
        else:
            return DOS
    
    
    def Plot_DOS_vs_v(self, E: (float, np.ndarray), 
                      v: (float, np.ndarray)):
        """
        Plot the density of states for different values of v

        Parameters
        ----------
        E : (float, np.ndarray)
            Energy.
        v : (flaot, np.ndarray)
            Intracell hopping.

        Returns
        -------
        None.

        """
        
        plt.figure(dpi = 300)
        
        if isinstance(v, (int, float)):
            
            Dos = self.Density_of_States(E, v)
            
            plt.plot(E, Dos)
            
            plt.show()
            
        elif len(v) <= 5:
            
            for vv in v:
                plt.plot(E, np.array(self.Density_of_States(E, vv)).T,
                     label = f'v = {vv}')
            
            plt.legend()
            plt.show()
        
        else:
            
            E_grid, v_grid = np.meshgrid(E, v, indexing='ij')
            
            E_edges = np.linspace(E.min(), E.max(), len(E) + 1)
            var_edges = np.linspace(v.min(), v.max(), len(v) + 1)
            
            Dos = self.Density_of_States(E_grid, v_grid)
            
            plt.pcolormesh(var_edges, E_edges, Dos, shading='auto', 
                                                               cmap='inferno')
            
            plt.show()
            
            
    def Plot_Transmission_and_DOS(self, 
                                  E: (float, np.ndarray), 
                                  vs: np.ndarray, 
                                  E_zoom: np.ndarray,
                                  vs_to_compare: List[float] = [1E-5, 0.1],
                                  save_fig:bool = False,
                                  letter_size: int = 15,
                                  tick_size: int = 12):
        """
        Plots the Density of States and the Transmission of the System.

        Parameters
        ----------
        E : (float, np.ndarray)
            Energy.
        vs : np.ndarray
            Intracell hopping.
        E_zoom : np.ndarray
            Energies to compute the Density of States.
        vs_to_compare : List(float), optional
            Values of vs to compare the DOS.
            The default is [1E-5, 0.1] 
            The default is 1E-2.
        save_fig : bool
            If True, it saves the figure

        Returns
        -------
        None.

        """
        
        colors = ['k', 'r', 'g']
        ls = ['solid', 'dashed', 'dotted']
        coord= [0.04, 0.94]
        
        t = self.Map_Transmission(E, 'v', vs, show_imag=False)
        
        fig = plt.figure(dpi=300, figsize=(8,6))
        gs = gridspec.GridSpec(2, 2, width_ratios=[4, 2], 
                               height_ratios=[0.1, 1], hspace=0.2, wspace=0.25)
        
        E_edges = np.linspace(E.min(), E.max(), len(E) + 1)
        var_edges = np.linspace(vs.min(), vs.max(), len(vs) + 1)
        
        Es = self.SSH_Spectra(vs)
        
        
        ax_main = fig.add_subplot(gs[1, 0])
        mesh = ax_main.pcolormesh(var_edges, E_edges, t, shading='auto', 
                                                              cmap='inferno')
        
        ax_main.plot(vs, Es, linewidth = 1, color = 'w', linestyle='dashed')
        
        ax_main.vlines(x = vs_to_compare, ymin=-2, ymax=2, color=colors)
        
        ax_main.set_xlabel(r'$v$ [$w$]', fontsize=letter_size+5)
        ax_main.set_ylabel(r'$E$ [$w$]', fontsize=letter_size+5)
        ax_main.tick_params(labelsize=tick_size)
        
        ax_main.text(coord[0], coord[1], r'\textbf{(a)}', transform=ax_main.transAxes, 
                     color = 'k', size=letter_size, weight='bold')
        
        cax = fig.add_subplot(gs[0, :])
        cbar = fig.colorbar(mesh, cax = cax, orientation = 'horizontal')
        cbar.ax.xaxis.set_label_position('top')
        cbar.set_label(r'Conductance [$e^2/\hbar$]', fontsize=letter_size)
        cbar.ax.tick_params(labelsize=tick_size)
        
        ax_side = fig.add_subplot(gs[1, 1])
        
        DOS = np.zeros((len(vs_to_compare), len(E_zoom))) 
        
        for i, vv in enumerate(vs_to_compare):
            DOS[i] = self.Density_of_States(E_zoom, vv, norm=True)
            if i == 1:
                offset = 0.2*(np.max(DOS[1])-np.min(DOS[0]))
            
        
        for i, (dos, color, lss) in enumerate(zip(DOS, colors, ls)):
            ax_side.plot(dos-np.min(dos) + i*offset, 
                         E_zoom, 
                         color=color, 
                         linewidth=1, 
                         linestyle=lss,
                         rasterized=True)
            
                    
        ax_side.set_aspect('auto')
        ax_side.set_ylabel(r'')
        ax_side.set_xlabel(r'$\rho^{ch}$ [arb. units]', fontsize=letter_size+5)
        ax_side.tick_params(axis='y', left=True, labelleft=True)
        ax_side.tick_params(axis='x', bottom=False, labelbottom=False)
        ax_side.tick_params(labelsize=tick_size)
        ax_side.set_xlim(-offset/2, 1.5*(np.max(DOS[1])-np.min(DOS[0])))

        # ax_side.tick_params(axis='x', bottom=False, labelbottom=False)
        ax_side.ticklabel_format(axis='x', style='plain')         
        ax_side.yaxis.get_offset_text().set_fontsize(14)           
        ax_side.get_xaxis().get_offset_text().set_visible(False)  
    
        # Eje y en notación científica tipo "1e-4" (como en Trans+DOS)
        sfy = ScalarFormatter(useMathText=True)
        sfy.set_powerlimits((0, 0))  # fuerza factor global
        ax_side.yaxis.set_major_formatter(sfy)
        ax_side.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

        
        ax_side.text(coord[0], coord[1], r'\textbf{(b)}', transform=ax_side.transAxes, 
                     color = 'k', size=letter_size, weight='bold')
        
        
        # If we want the axis to be in scientific notation:
        # ax_side.ticklabel_format(axis='y',style='sci', scilimits=(0, 0))
        
        
        if save_fig == True:
            plt.savefig('./Trans+DOS.png')
        plt.show()
        

#%% Calculations


chain  = Hanged_Chain(N=10, v=0.1, J=1, tc=0.33, Gamma=0.3, w=1)
chain.Plot_Transmission_and_DOS(E=np.linspace(-2,2,1000), 
                                vs=np.linspace(0,1,200), 
                                E_zoom=np.linspace(-1e-4, 1e-4, 1000), 
                                save_fig=True, 
                                vs_to_compare=[1E-5, 0.1, 0.15],)

#%%
chain  = Hanged_Chain(N=10, v=0.2, J=1, tc=0.33, Gamma=0.3, w=1)
chain.Map_Transmission(E=np.linspace(-2,2,1000), 
                       var='Gamma', 
                       map_values=np.linspace(0,2,200),)


chain  = Hanged_Chain(N=10, v=1.1, J=1, tc=0.33, Gamma=0.3, w=1)
chain.Map_Transmission(E=np.linspace(-2,2,1000), 
                       var='Gamma', 
                       map_values=np.linspace(0,2,200),)
# %%
