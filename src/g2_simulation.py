#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
g2_simulation.py -- Base wrapper for 1D powder histogram simulation with GSAS-II.
"""

import numpy as np
import contextlib
from functools import partial
import tempfile
from pathlib import Path 
from tqdm import tqdm
try:
    from multiprocess import Pool,cpu_count
except ImportError:
    from multiprocessing import Pool,cpu_count
from copy import deepcopy
import pandas as pd
import pickle
import os,sys

import paths
if getattr(paths, 'GSAS2_ENV', ''):
    sys.path.insert(0, str(paths.GSAS2_ENV))
try:
    import GSASIIscriptable as G2sc
except ImportError:          # GSAS-II >= 2.0 installs as a package
    from GSASII import GSASIIscriptable as G2sc

with contextlib.redirect_stdout(None):
    G2sc.SetPrintLevel('none')

class g2_simulation():
    """Skeleton class for 1d histogram generation using GSAS-II."""
    def __init__(self,phase_cifs,iparams,T,ibank:int=1,scale:float=1000.):
        self.phase_cifs = phase_cifs
        self.iparams = iparams
        self.T = T
        self.ibank = ibank
        self.scale = scale
        self.nphase=len(phase_cifs)
        self.out = None
        self.df = pd.DataFrame()
    
    def config_gpx_for_simulation(self,gpx_file)->G2sc.G2Project:
        """A one off configuration of a gpx for pattern simulation."""
        gpx = G2sc.G2Project(newgpx=gpx_file)
        for cif in self.phase_cifs:
            gpx.add_phase(cif, phasename=cif[:-4], fmthint='CIF')

        # Add a simulated CW powder histogram over T = (Tmin, Tmax, Tstep) in 2-theta degrees
        # and link it to the crystal phase(s).
        hist = gpx.add_simulated_powder_histogram("Simulation",
                                                iparams=self.iparams, Tmin=self.T[0], Tmax=self.T[1], Tstep=self.T[2], ibank=self.ibank,
                                                phases=gpx.phases(), scale=self.scale)

        params = [{"Size": {'type': 'isotropic', 'refine': False, 'value': 1},
                "Mustrain": {'type': 'isotropic', 'refine': False, 'value': 10000}, } for _ in self.phase_cifs]

        for i, param in enumerate(params):
            gpx.phase(i).set_HAP_refinements(param)

        gpx.set_Controls('cycles', 0)
        return gpx

    def udpate(self,gpx,sample)->G2sc.G2Project:
        """User defined."""
        return gpx

    def sample(self):
        """User defined"""
        pass

    def _main(self,gpx,sample)->np.array:
        """Performs core simulation."""
        gpx = self.update(gpx,sample)

        with contextlib.redirect_stdout(None):
            gpx.do_refinements(makeBack=False)

        x=gpx.histogram(0).getdata('x').data
        ycalc=gpx.histogram(0).getdata('ycalc').data
        return np.column_stack((x,ycalc))

    def simulate(self,samples=None):
        """High level wrapper for simulation."""
        if samples is None:
            samples=deepcopy(self.samples)

        with tempfile.TemporaryDirectory() as tmp:
            gpx = self.config_gpx_for_simulation(gpx_file=Path(tmp) / "tmp.gpx")
            self.hist = list(tqdm(map(partial(self._main,gpx),samples),total=len(samples)))

    def _simulate_parallel(self,samples):
        other = deepcopy(self)
        with tempfile.TemporaryDirectory() as tmp:
            gpx = self.config_gpx_for_simulation(gpx_file=Path(tmp) / "tmp.gpx")
            return list(map(partial(other._main,gpx),samples))

    def simulate_parallel(self,blk_sz:int,nproc:int=cpu_count()):
        """High level parallel wrapper for simulation."""
        # Not normal python parallel. We only want to generate the gpx once (large over head), but there are broad casting issues...
        samples = [self.samples[i * blk_sz:(i + 1) * blk_sz] for i in range((len(self.samples) + blk_sz - 1) // blk_sz )]
        with Pool(nproc) as p:
            tmp_hists = list(tqdm(p.imap(self._simulate_parallel, samples),total=len(samples)))

        self.hist=[hist for block in tmp_hists for hist in block]

    def export(self,pickle_file:str,csv_file:str):
        """Basic export."""
        with open(pickle_file,'wb') as f:
            pickle.dump(self.hist,f)
        self.df.to_csv(csv_file,index=False)
        
