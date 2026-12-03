
# ###   ###   #####  ###
# #  #  #  #  #      #  #
# ###   ###   ###    ###
# #  #  #  #  #      #
# #   # #   # #####  #


##################################################################
## This file is distributed as part of                           #
## "IrRep" code and under terms of GNU General Public license v3 #
## see LICENSE file in the                                       #
##                                                               #
##  Written by Stepan Tsirkin                                    #
##  e-mail: stepan.tsirkin@ehu.eus                               #
##################################################################


import copy
import functools

import numpy as np
from functools import cached_property

from .parsers.gpaw import check_legacy_gpaw
from .parsers import ParserAbinit, ParserEspresso, ParserFleur, ParserGPAW, ParserVasp, ParserW90
from .kpoint import Kpoint
from .spacegroup import SpaceGroup
from .spacegroup_irreps import SpaceGroupIrreps
from .gvectors import sortIG, calc_gvectors
from .utility import get_block_indices, get_mapping_irr, grid_from_kpoints, UniqueListMod1, restore_full_grid, select_irreducible
from .storage import DummyStorage
try:
    from irreptables.ebrs import load_ebr_data
except ImportError:
    from .utility import DummyMethodTables
    load_ebr_data = DummyMethodTables("load_ebr_data")

try:
    from irreptables.symmetry_indicators import load_si_table
except ImportError:
    from .utility import DummyMethodTables
    load_si_table = DummyMethodTables("load_si_table")

import logging
logger = logging.getLogger(__name__)


class BandStructure:
    """
    Parses files and organizes info about the whole band structure in 
    attributes. Contains methods to calculate and write traces (and irreps), 
    for the separation of the band structure in terms of a symmetry operation 
    and for the calculation of the Zak phase and wannier charge centers.

    Parameters
    ----------
    fWAV : str, default=None
        Name of file containing wave-functions in VASP (WAVECAR format).
    fWFK : str, default=None
        Name of file containing wave-functions in ABINIT (WFK format).
    prefix : str, default=None
        Prefix used for Quantum Espresso calculations or seedname of Wannier90 
        files.
    calculator_gpaw : GPAW, default=None
        Instance of GPAW calculator. Mandatory for GPAW.
    fPOS : str, default=None
        Name of file containing the crystal structure in VASP (POSCAR format).
    Ecut : float, default=None
        Plane-wave cutoff in eV to consider in the expansion of wave-functions.
        mandatory for GPAW and Wannier90.
    IBstart : int, default=None
        First band to be considered. Pythonic indexing, i.e., starting from 0 for the lowest band
        If negative, it will be counted from the top, i.e., -1 for the highest band.
    IBend : int, default=None
        Last band to be considered (Not included). Pythonic indexing, i.e., NBin for the highest band, 
        NBin-2 to exclude the two highest bands. If negative, it will be counted from the top, i.e., -3 is equaivalent to NBin-3. (exclude 3 upper bands)
    kplist : array, default=None
        List of indices of k-points to be considered. (counting from 0), if None, all k-points will be considered.
        indices outside the ranfge [0,NK) will be ignored.]
    spinor : bool, default=None
        `True` if wave functions are spinors, `False` if they are scalars. 
        Mandatory for VASP.
    code : str, default='vasp'
        DFT code used. Set to 'vasp', 'abinit', 'espresso' or 'wannier90' or 'gpaw'.
    EF : float, default=None
        Fermi-energy.
    onlysym : bool, default=False
        Exit after printing info about space-group.
    spin_channel : str, default=None
        Selection of the spin-channel. 'up' for spin-up, 'dw' for spin-down. 
    refUC : array, default=None
        3x3 array describing the transformation of vectors defining the 
        unit cell to the standard setting.
    shiftUC : array, default=None
        Translation taking the origin of the unit cell used in the DFT 
        calculation to that of the standard setting.
    search_cell : bool, default=False
        Whether the transformation to the conventional cell should be computed.
        It is `True` if kpnames was specified in CLI.
    trans_thresh : float, default=1e-5
        Threshold to compare translational parts of symmetries.
    degen_thresh : float, default=1e-8
        Threshold to determine the degeneracy of energy levels.
    calculate_traces : bool
        If `True`, traces of symmetries will be calculated. Useful to icreate 
        instances of `BandStructure` faster.
    save_wf : bool
        Whether wave functions should be kept as attribute after calculating 
        traces.
    magmom : array(num_atoms, 3)
        Magnetic moments of atoms in the unit cell. 
    include_TR : bool
        If `True`, the symmetries involving time-reversal will be included in the spacegroup.
        if magmom is None and include_TR is True, the magnetic moments will be set to zero (non-magnetic calculation with TR)
    unk_formatted : bool
        If `True`, the input files are expected to be formatted text files. If False, the input files are expected to be binary files.
    irreps : bool
        If `True`, the irreducible representations of the wave functions will be identified.
    spacegroup : SpaceGroup or SpaceGroupIrreps, default=None
        if provided, the spacegroup will be used to initialize the band structure, and not from the files.
        use on your own risk, no checks are performed to ensure that the spacegroup is consistent with the files.


    Attributes
    ----------
    spacegroup : class
        Instance of `SpaceGroup`.
    spinor : bool
        `True` if wave functions are spinors, `False` if they are scalars. It 
        will be read from DFT files.
    efermi : float
        Fermi-energy. If user set a number as `EF` in CLI, it will be used. If 
        `EF` was set to `auto`, it will try to parse it and set to 0.0 if it 
        could not.
    Ecut0 : float
        Plane-wave cutoff (in eV) used in DFT calulations. Always read from 
        DFT files. Insignificant if `code`='wannier90'.
    Ecut : float
        Plane-wave cutoff (in eV) to consider in the expansion of wave-functions.
        Will be set equal to `Ecut0` if input parameter `Ecut` was not set or 
        the value of this is negative or larger than `Ecut0`.
    Lattice : array, shape=(3,3) 
        Each row contains cartesian coordinates of a basis vector forming the 
        unit-cell in real space.
    RecLattice : array, shape=(3,3)
        Each row contains the cartesian coordinates of a basis vector forming 
        the unit-cell in reciprocal space.
    kpoints : list
        Each element is an instance of `class Kpoint` corresponding to a 
        k-point specified in input parameter `kpoints`. If this input was not 
        set, all k-points found in DFT files will be considered. ACCESSED 
        DIRECTLY BY BANDUPPY>=0.3.4. DO NOT CHANGE UNLESS NECESSARY. NOTIFY 
        THE DEVELOPERS IF ANY CHANGES ARE MADE.
    num_bandinvs : int
        Property that returns the number of inversion odd states in the 
        given TRIM.
    gap_direct : float
        Property that returns the smallest direct gap in the given k points.
    gap_indirect : float
        Property that returns the smallest indirect gap in the given k points.
    num_k : int
        Property that returns the number of k points in the attribute `kpoints`
    num_bands : int
        Property that returns the number of bands. Used to write trace.txt.
    """


    def __init__(self,
                 spacegroup,
                 kpoints=None,
                 kpoint_getter=None,
                 kplist=None,
                 kpoints_paw=None,
                 kpoint_getter_paw=None,
                 overlap_paw=None,
                 mp_grid=None,
                 efermi=0.0,
                 Ecut=None,
                 kwargs_kpoint=None,
                 storage=None,
                 **kwargs_parser):
        if len(kwargs_parser) > 0:
            raise ValueError(f"the following kwargs are not recognized by BandStructure-__init__(): {list(kwargs_parser.keys())}, \n If you meant the old API, please use BandStructure.from_???() class methods to parse files instead of calling BandStructure.__init__() directly.")
        self.kpoints = kpoints
        if kpoints_paw is not None:
            self.kpoints_paw = kpoints_paw
        self.spacegroup = spacegroup
        self.overlap_paw = overlap_paw
        self.mp_grid = mp_grid
        self.efermi = efermi
        self.Ecut = Ecut
        self.kwargs_kpoint = kwargs_kpoint
        if storage is None:
            storage = DummyStorage()
        self.storage = storage
        self.kpoint_getter = kpoint_getter
        self.kpoint_getter_paw = kpoint_getter_paw
        self.kplist = kplist

    def pickle(self, filename):
        import pickle
        self.kpoint_getter = None
        self.kpoint_getter_paw = None
        with open(filename, "wb") as f:
            pickle.dump(self, f)

    def read_all_kpoints(self, shuffle=False):
        iklist = list(range(len(self.kplist)))
        if shuffle:
            from random import shuffle as shuffle_list
            shuffle_list(iklist)
        for ik in iklist:
            self.set_kpoint(ik, getWF=True, getE=True, paw=False)

    def read_all_kpoints_paw(self):
        from random import shuffle
        iklist = list(range(len(self.kplist)))
        shuffle(iklist)
        for ik in iklist:
            self.set_kpoint_paw(ik)


    def set_kpoint(self, ik, getWF=True, getE=True, paw=False):
        if not hasattr(self, 'kpoints') or self.kpoints is None:
            self.kpoints = [None for _ in self.kplist]
        self.kpoints[ik], self.kwargs_kpoint = self.kpoint_getter(self.kplist[ik], getWF=getWF, getE=getE, paw=paw)

    def set_kpoint_paw(self, ik):
        if not hasattr(self, 'kpoints_paw') or self.kpoints_paw is None:
            self.kpoints_paw = [None for _ in self.kplist]
        self.kpoints_paw[ik] = self.kpoint_getter_paw(self.kplist[ik])

    def forget_kpoint(self, ik, all=False, WF=True, E=False, kg=True):
        if all:
            self.kpoints[ik] = None
        else:
            if WF:
                self.kpoints[ik].WF = None
            if E:
                self.kpoints[ik].Energy = None
            if kg:
                self.kpoints[ik].kg = None
                self.kpoints[ik].eKG = None


    @classmethod
    def from_vasp(
        cls,
        fWAV=None,
        fPOS=None,
        Ecut=None,
        IBstart=None,
        IBend=None,
        kplist=None,
        spinor=None,
        onlysym=False,
        spin_channel=None,
        irreps=False,
        spacegroup=None,
        read_kpoints=True,
        **kwargs
    ):


        if spacegroup is None:
            cls_spacegroup, kwargs_spacegroup = cls.get_spacegroup_cls(spin_channel=spin_channel, irreps=irreps, **kwargs)
            spacegroup = cls_spacegroup.from_vasp(fWAV=fWAV, fPOS=fPOS, spinor=spinor, **kwargs_spacegroup)


        if onlysym:
            return cls(kpoints=[], spacegroup=spacegroup, Ecut=Ecut)

        parser = ParserVasp(fPOS, fWAV, onlysym)

        if spinor is None:
            raise RuntimeError(
                "spinor should be specified in the command line for VASP bandstructure"
            )
        Lattice = spacegroup.lattice
        NK, NBin, Ecut0, lattice_wavecar = parser.parse_header()
        if not np.allclose(Lattice, lattice_wavecar):
            raise RuntimeError(f"POSCAR and WAVECAR contain different lattices\n Lattice in WAVECAR:\n{lattice_wavecar} \n Lattice in POSCAR: \n{Lattice}")
        EF_in = None  # not written in WAVECAR



        (kplist_noskip, mp_grid, NBout, NBin, IBstart, IBend, Ecut,
         efermi) = cls.get_check_mpgrid(parser=parser, spacegroup=spacegroup, kplist=kplist, EF_in=EF_in, Ecut=Ecut, Ecut0=Ecut0,
                                        IBstart=IBstart, IBend=IBend, NBin=NBin, NK=NK, **kwargs)

        def get_kpoint(ik, getE=True, getWF=True, paw=False):
            logger.debug("Parsing wave functions at k-point #%3d", ik)
            assert paw is False, "PAW parsing not implemented for VASP"
            WF, Energy, kpt, npw = parser.parse_kpoint(ik, NBin, spinor, getE=getE, getWF=getWF)
            if not getE:
                Energy = None
            if getWF:
                kg, eKG = calc_gvectors(kpt,
                                    spacegroup.reciprocal_lattice,
                                    Ecut0,
                                    npw,
                                    Ecut,
                                    spinor=spinor,
                                    )
                WF = WF[:, kg[:, 3], :]
            else:
                kg = None
                eKG = None
                WF = None
            kp, kwargs_kpoint = cls._set_kpoint(
                spacegroup=spacegroup, efermi=efermi, rec_lattice=spacegroup.reciprocal_lattice, spinor=spinor, irreps=irreps,
                kpt=kpt, WF=WF, Energy=Energy, kg=kg, eKG=eKG, ik=ik, IBstart=IBstart, IBend=IBend, NBout=NBout, NBin=NBin, **kwargs)
            return kp, kwargs_kpoint

        bandstr = cls(kplist=kplist_noskip, spacegroup=spacegroup, Ecut=Ecut, mp_grid=mp_grid, efermi=efermi,
                   kpoint_getter=get_kpoint)
        if read_kpoints:
            bandstr.read_all_kpoints()
        return bandstr

    @classmethod
    def from_abinit(
        cls,
        fWFK=None,
        Ecut=None,
        IBstart=None,
        IBend=None,
        kplist=None,
        onlysym=False,
        spin_channel=None,
        irreps=False,
        spacegroup=None,
        read_kpoints=True,
        **kwargs
    ):

        if spacegroup is None:
            cls_spacegroup, kwargs_spacegroup = cls.get_spacegroup_cls(spin_channel=spin_channel, irreps=irreps, **kwargs)
            spacegroup = cls_spacegroup.from_abinit(fWFK=fWFK, **kwargs_spacegroup)

        if onlysym:
            return cls(kpoints=[], spacegroup=spacegroup, Ecut=Ecut)

        spinor = spacegroup.spinor

        parser = ParserAbinit(fWFK)
        (nband, NK, Lattice, Ecut0, _spinor, typat, positions, EF_in) = parser.parse_header()
        NBin = max(nband)

        (kplist_noskip, mp_grid, NBout, NBin, IBstart, IBend, Ecut,
         efermi) = cls.get_check_mpgrid(parser=parser, spacegroup=spacegroup, kplist=kplist, EF_in=EF_in, Ecut=Ecut, Ecut0=Ecut0,
                                        IBstart=IBstart, IBend=IBend, NBin=NBin, NK=NK, **kwargs)

        def get_kpoint(ik, getE=True, getWF=True, getG=True, paw=False):
            logger.debug("Parsing wave functions at k-point #%3d", ik)
            assert paw is False, "PAW parsing not implemented for ABINIT"
            NBin = parser.nband[ik]
            kpt = parser.kpt[ik]
            logger.debug("Parsing wave functions at k-point #%3d: %s", ik, kpt)
            WF, Energy, kg = parser.parse_kpoint(ik, getE=getE, getWF=getWF)
            if getWF:
                WF, kg, eKG = sortIG(ik, kg, kpt, WF, spacegroup.reciprocal_lattice, Ecut0, Ecut)
            else:
                eKG = None

            kp, kwargs_kpoint = cls._set_kpoint(
                spacegroup=spacegroup, efermi=efermi, rec_lattice=spacegroup.reciprocal_lattice, spinor=spinor, irreps=irreps,
                kpt=kpt, WF=WF, Energy=Energy, kg=kg, eKG=eKG, ik=ik, IBstart=IBstart, IBend=IBend, NBout=NBout, NBin=NBin, **kwargs)
            return kp, kwargs_kpoint

        bandstr = cls(kplist=kplist_noskip, spacegroup=spacegroup, Ecut=Ecut, mp_grid=mp_grid, efermi=efermi,
                   kpoint_getter=get_kpoint)
        if read_kpoints:
            bandstr.read_all_kpoints()
        return bandstr


    @classmethod
    def from_espresso(
        cls,
        prefix=None,
        Ecut=None,
        IBstart=None,
        IBend=None,
        kplist=None,
        onlysym=False,
        spin_channel=None,
        alat=None,
        irreps=False,
        from_sym_file=None,
        spacegroup=None,
        read_kpoints=True,
        **kwargs
    ):

        if spacegroup is None:
            cls_spacegroup, kwargs_spacegroup = cls.get_spacegroup_cls(spin_channel=spin_channel, irreps=irreps, **kwargs)
            spacegroup = cls_spacegroup.from_espresso(prefix=prefix, alat=alat, from_sym_file=from_sym_file, **kwargs_spacegroup)


        if onlysym:
            return cls(kpoints=[], spacegroup=spacegroup, Ecut=Ecut)

        spinor = spacegroup.spinor
        parser = ParserEspresso(prefix)
        # alat is saved to be used to write the prefix.sym file
        Lattice, positions, typat, _alat = parser.parse_lattice()
        if alat is None:
            alat = _alat
        spinpol, Ecut0, EF_in, NK, NBin = parser.parse_header(spin_channel=spin_channel)

        (kplist_noskip, mp_grid, NBout, NBin, IBstart, IBend, Ecut,
         efermi) = cls.get_check_mpgrid(parser=parser, spacegroup=spacegroup, kplist=kplist, EF_in=EF_in, Ecut=Ecut, Ecut0=Ecut0,
                                        IBstart=IBstart, IBend=IBend, NBin=NBin, NK=NK, **kwargs)

        def get_kpoint(ik, getE=True, getWF=True, getG=True, paw=False):
            logger.debug("Parsing wave functions at k-point #%3d", ik)
            WF, Energy, kg, kpt = parser.parse_kpoint(ik, getE=getE, getWF=getWF)
            if getWF:
                WF, kg, eKG = sortIG(ik + 1, kg, kpt, WF, spacegroup.reciprocal_lattice, Ecut0, Ecut)
            else:
                eKG = None

            kp, kwargs_kpoint = cls._set_kpoint(
                spacegroup=spacegroup, efermi=efermi, rec_lattice=spacegroup.reciprocal_lattice, spinor=spinor, irreps=irreps,
                kpt=kpt, WF=WF, Energy=Energy, kg=kg, eKG=eKG, ik=ik, IBstart=IBstart, IBend=IBend, NBout=NBout, NBin=NBin, **kwargs)
            return kp, kwargs_kpoint

        bandstr = cls(kplist=kplist_noskip, spacegroup=spacegroup, Ecut=Ecut, mp_grid=mp_grid, efermi=efermi,
                   kpoint_getter=get_kpoint)
        if read_kpoints:
            bandstr.read_all_kpoints()
        return bandstr




    @classmethod
    def from_wannier90(
        cls,
        prefix=None,
        Ecut=None,
        IBstart=None,
        IBend=None,
        kplist=None,
        spinor=None,
        onlysym=False,
        spin_channel=None,
        irreps=False,
        unk_formatted=False,
        spacegroup=None,
        read_kpoints=True,
        **kwargs
    ):
        if spacegroup is None:
            cls_spacegroup, kwargs_spacegroup = cls.get_spacegroup_cls(spin_channel=spin_channel, irreps=irreps, **kwargs)
            spacegroup = cls_spacegroup.from_wannier90(prefix=prefix, **kwargs_spacegroup)

        if onlysym:
            return cls(kpoints=[], spacegroup=spacegroup, Ecut=Ecut, read_all_kpoints=False)

        spinor = spacegroup.spinor

        if Ecut is None:
            raise RuntimeError("Ecut mandatory for Wannier90")

        Ecut0 = Ecut
        parser = ParserW90(prefix, unk_formatted=unk_formatted, spin_channel=spin_channel)
        NK, NBin, _spinor, EF_in = parser.parse_header()
        Lattice, positions, typat, kpred = parser.parse_lattice()
        Energies = parser.parse_energies()


        (kplist_noskip, mp_grid, NBout, NBin, IBstart, IBend, Ecut,
         efermi) = cls.get_check_mpgrid(parser=parser, spacegroup=spacegroup, kplist=kplist, EF_in=EF_in, Ecut=Ecut, Ecut0=Ecut0,
                                        IBstart=IBstart, IBend=IBend, NBin=NBin, NK=NK, **kwargs)

        def get_kpoint(ik, getE=True, getWF=True, paw=False):
            logger.debug("Parsing wave functions at k-point #%3d", ik)
            kpt = kpred[ik]
            Energy = Energies[ik]
            ngx, ngy, ngz = parser.parse_grid(ik + 1)
            kg, eKG = calc_gvectors(K=kpred[ik],
                                RecLattice=spacegroup.reciprocal_lattice,
                                Ecut=Ecut,
                                spinor=spinor,
                                nplanemax=np.max([ngx, ngy, ngz]) // 2,
                                )
            selectG = tuple(kg[:, 0:3].T)
            logger.debug("Parsing wave functions at k-point #%3d: %s", ik, kpt)
            WF = parser.parse_kpoint(ik + 1, selectG)

            kp, kwargs_kpoint = cls._set_kpoint(
                spacegroup=spacegroup, efermi=efermi, rec_lattice=spacegroup.reciprocal_lattice, spinor=spinor, irreps=irreps,
                kpt=kpt, WF=WF, Energy=Energy, kg=kg, eKG=eKG, ik=ik, IBstart=IBstart, IBend=IBend, NBout=NBout, NBin=NBin, **kwargs)
            return kp, kwargs_kpoint


        bandstr = cls(kplist=kplist_noskip, spacegroup=spacegroup, Ecut=Ecut, mp_grid=mp_grid, efermi=efermi,
                   kpoint_getter=get_kpoint)
        if read_kpoints:
            bandstr.read_all_kpoints()
        return bandstr


    @classmethod
    def from_gpaw(
        cls,
        calculator_gpaw=None,
        Ecut=None,
        IBstart=None,
        IBend=None,
        kplist=None,
        spinor=None,
        onlysym=False,
        spin_channel=None,
        irreps=False,
        spacegroup=None,
        read_kpoints=True,
        read_paw=False,
        store_paw=True,
        storage="tmp_irrep_storage",
        legacy_gpaw=None,
        **kwargs
    ):
        legacy_gpaw = check_legacy_gpaw(legacy_gpaw, calculator_gpaw)

        if spacegroup is None:
            cls_spacegroup, kwargs_spacegroup = cls.get_spacegroup_cls(spin_channel=spin_channel, irreps=irreps, **kwargs)
            spacegroup = cls_spacegroup.from_gpaw(calculator=calculator_gpaw, spinor=spinor, **kwargs_spacegroup)

        if onlysym:
            return cls(kpoints=[], spacegroup=spacegroup, Ecut=Ecut, read_all_kpoints=False)
        spinor = spacegroup.spinor

        parser = ParserGPAW(calculator=calculator_gpaw,
                            spinor=bool(spinor),
                            spin_channel=spin_channel,
                            )
        if read_paw:
            if isinstance(storage, str):
                if store_paw:
                    from .storage import Storage
                    storage = Storage(storage)
                else:
                    from .storage import DummyStorage
                    storage = DummyStorage()
            spacegroup.set_gpaw(calculator=parser.calculator)
            from irrep.kpoint_gpaw import OverlapPAW
            overlap_paw = OverlapPAW(calc=parser.calculator)

        NBin, kpred, Lattice, _spinor, typat, positions, EF_in = parser.parse_header()
        if Ecut is None:
            raise RuntimeError("Ecut mandatory for GPAW")
        Ecut0 = Ecut
        NK = kpred.shape[0]

        (kplist_noskip, mp_grid, NBout, NBin, IBstart, IBend, Ecut,
         efermi) = cls.get_check_mpgrid(parser=parser, spacegroup=spacegroup, kplist=kplist, EF_in=EF_in, Ecut=Ecut, Ecut0=Ecut0,
                                        IBstart=IBstart, IBend=IBend, NBin=NBin, NK=NK, **kwargs)

        def get_kpoint(ik, getE=True, getWF=True, paw=False):
            logger.debug("Parsing wave functions at k-point #%3d", ik)
            kpt = kpred[ik]
            Energy, WF, kg, kpt, eKG = parser.parse_kpoint(ik,
                                                RecLattice=spacegroup.reciprocal_lattice,
                                                Ecut=Ecut)

            kp, kwargs_kpoint = cls._set_kpoint(
                spacegroup=spacegroup, efermi=efermi, rec_lattice=spacegroup.reciprocal_lattice, spinor=spinor, irreps=irreps,
                kpt=kpt, WF=WF, Energy=Energy, kg=kg, eKG=eKG, ik=ik, IBstart=IBstart, IBend=IBend, NBout=NBout, NBin=NBin, **kwargs)
            return kp, kwargs_kpoint

        if read_paw:
            def get_kpoint_paw(ik):
                # read projections and reconstruct pseudo wavefunctions on a grid
                from irrep.kpoint_gpaw import KpointGPAW
                kp_gpaw = KpointGPAW.from_gpaw(calc=calculator_gpaw, ibz_index=ik, ispin=spin_channel,
                                               RecLattice=spacegroup.reciprocal_lattice,
                                               IBstart=IBstart, IBend=IBend,
                                               storage=storage)
                return kp_gpaw
        else:
            get_kpoint_paw = None

        bandstr = cls(kplist=kplist_noskip, spacegroup=spacegroup, Ecut=Ecut, mp_grid=mp_grid, efermi=efermi,
                   overlap_paw=overlap_paw if read_paw else None,
                   kpoint_getter_paw=get_kpoint_paw,
                   kpoint_getter=get_kpoint,
                   storage=storage)
        if read_kpoints:
            bandstr.read_all_kpoints()
            if read_paw:
                bandstr.read_all_kpoints_paw()
        return bandstr



    @classmethod
    def from_fleur(
        cls,
        prefix=None,
        Ecut=None,
        IBstart=None,
        IBend=None,
        kplist=None,
        onlysym=False,
        spin_channel=None,
        irreps=False,
        from_sym_file=None,
        spacegroup=None,
        magmom=None,
        read_kpoints=True,
        **kwargs
    ):
        """Parse the interstitial wave functions written by FLEUR. See ParserFleur."""

        parser = ParserFleur(prefix)
        Lattice, positions, typat, alat = parser.parse_lattice()

        if spacegroup is None:
            cls_spacegroup, kwargs_spacegroup = cls.get_spacegroup_cls(
                spin_channel=spin_channel, irreps=irreps, **kwargs)
            # What the caller asks for wins, then what the file says. Falling back to the
            # file matters: without magnetic moments the space group comes back
            # paramagnetic, and symmetry is then imposed that the states do not have.
            # `None` is the right value for a non-magnetic run -- it selects the
            # non-magnetic branch rather than a grey group.
            if magmom is None:
                magmom = kwargs_spacegroup.pop("magmom", None)
            else:
                kwargs_spacegroup.pop("magmom", None)
            if magmom is None:
                magmom = parser.parse_magmom()
            spacegroup = cls_spacegroup.from_cell(
                real_lattice=Lattice, positions=positions, typat=typat,
                spinor=parser.spinor, alat=alat, from_sym_file=from_sym_file,
                magmom=magmom, **kwargs_spacegroup)

        if onlysym:
            return cls(kpoints=[], spacegroup=spacegroup, Ecut=Ecut)

        spinor = spacegroup.spinor
        spinpol, Ecut0, EF_in, NK, NBin = parser.parse_header(spin_channel=spin_channel)

        (kplist_noskip, mp_grid, NBout, NBin, IBstart, IBend, Ecut,
         efermi) = cls.get_check_mpgrid(parser=parser, spacegroup=spacegroup, kplist=kplist,
                                        EF_in=EF_in, Ecut=Ecut, Ecut0=Ecut0, IBstart=IBstart,
                                        IBend=IBend, NBin=NBin, NK=NK, **kwargs)

        def get_kpoint(ik, getE=True, getWF=True, getG=True, paw=False):
            assert paw is False, "PAW parsing not implemented for FLEUR"
            assert getG is True, "getG must be True for FLEUR"
            logger.debug("Parsing wave functions at k-point #%3d", ik)
            WF, Energy, kg, kpt = parser.parse_kpoint(ik, getE=getE, getWF=getWF)
            if getWF:
                WF, kg, eKG = sortIG(ik + 1, kg, kpt, WF, spacegroup.reciprocal_lattice,
                                     Ecut0, Ecut)
            else:
                eKG = None
            kp, kwargs_kpoint = cls._set_kpoint(
                spacegroup=spacegroup, efermi=efermi, rec_lattice=spacegroup.reciprocal_lattice,
                spinor=spinor, irreps=irreps, kpt=kpt, WF=WF, Energy=Energy, kg=kg, eKG=eKG,
                ik=ik, IBstart=IBstart, IBend=IBend, NBout=NBout, NBin=NBin, **kwargs)
            return kp, kwargs_kpoint

        bandstr = cls(kplist=kplist_noskip, spacegroup=spacegroup, Ecut=Ecut, mp_grid=mp_grid,
                      efermi=efermi, kpoint_getter=get_kpoint)
        if read_kpoints:
            bandstr.read_all_kpoints()
        return bandstr

    @classmethod
    def get_spacegroup_cls(cls,
                  spin_channel,
                  magmom=None,
                  include_TR=False,
                           symprec=1e-5,
                  angle_tolerance=-1,
                  mag_symprec=-1,
                  refUC=None,
                  shiftUC=None,
                  search_cell=False,
                  trans_thresh=1e-5,
                  irreps=False,
                  **kwargs
                  ):
        if spin_channel is not None:
            assert spin_channel in ['up', 'dw', 0, 1, 2], "spin_channel must be 'up', 'dw', 0, 1 or 2"

        if irreps:
            cls_spacegroup = SpaceGroupIrreps
        else:
            cls_spacegroup = SpaceGroup

        kwargs_spacegroup = dict(
            magmom=magmom,
            include_TR=include_TR,
            symprec=symprec,
            angle_tolerance=angle_tolerance,
            mag_symprec=mag_symprec,
            ######## Parameters for irreps ########
            refUC=refUC,
            shiftUC=shiftUC,
            search_cell=search_cell,
            trans_thresh=trans_thresh,
        )
        return cls_spacegroup, kwargs_spacegroup


    @classmethod
    def get_check_mpgrid(cls,
                  parser,
                  spacegroup,
                  kplist, EF_in, Ecut, Ecut0, IBstart, IBend, NBin, NK, EF="0.0",
                  select_grid=None,
                  irreducible=False,
                  **kwargs):


        if kplist is None:
            kplist = range(NK)
        else:
            kplist = np.array([k for k in kplist if k >= 0 and k < NK])


        if select_grid is not None:
            mp_grid = tuple(select_grid)

            def is_on_grid(kpt):
                a = np.array(kpt) * np.array(select_grid)
                return np.allclose(a, np.round(a))
        else:
            mp_grid = None

            def is_on_grid(kpt):
                return True

        if irreducible:
            irreducible_list = UniqueListMod1()

            def is_reducible(kpt):
                for symop in spacegroup.symmetries:
                    if symop.transform_k(kpt) in irreducible_list:
                        return True
                else:
                    irreducible_list.append(kpt)
                    return False
        else:
            def is_reducible(kpt):
                return False

        def check_skip(kpt):
            if not is_on_grid(kpt):
                logger.info("k-point %s is not on the grid %s, skipping", kpt, select_grid)
                return True
            if is_reducible(kpt):
                logger.info("k-point %s is reducible, skipping", kpt)
                return True
            return False

        kpt_coords = [parser.get_kpt_coord(ik) for ik in kplist]
        kplist_noskip = [ik for ik in kplist if not check_skip(parser.get_kpt_coord(ik))]


        # Set Fermi energy
        if isinstance(EF, str) and EF.lower() == "auto" or EF is None:
            if EF_in is None:
                efermi = 0.0
                logger.info("WARNING : fermi-energy not found. Setting it as 0 eV")
            else:
                efermi = EF_in
        else:
            try:
                efermi = float(EF)
            except ValueError:
                raise ValueError("Invalid value for keyword EF. It must be a number or 'auto'")

        logger.info("Efermi: %.4f eV", efermi)

        # Fix indices of bands to be considered
        if IBstart is None:
            IBstart = 0
        elif IBstart < 0:
            IBstart = NBin + IBstart
        if IBend is None:
            IBend = NBin
        elif IBend <= 0:
            IBend = NBin + IBend
        NBout = IBend - IBstart
        if NBout <= 0:
            raise RuntimeError("No bands to calculate")

        # Set cutoff to calculate traces
        if Ecut is None or Ecut > Ecut0 or Ecut <= 0:
            Ecut = Ecut0
        else:
            Ecut = Ecut


        # To do: create writer of description for this class
        logger.info("Wave function file contains total %s k-points and %s bands.", NK, NBin)
        logger.info("Saving %s k-points and %s bands in the output.", len(kpt_coords), NBout)
        logger.debug("Saving k-points with coordinates: \n %s", kpt_coords)
        logger.debug("Saving bands with band indices: %s to %s", IBstart + 1, IBend + 1)
        logger.info("Energy cutoff in WAVECAR : %s", Ecut0)
        logger.info("Energy cutoff reduced to : %s", Ecut)

        # Create list of indices for k-points

        # Parse wave functions at each k-point
        return kplist_noskip, mp_grid, NBout, NBin, IBstart, IBend, Ecut, efermi

    @classmethod
    def _set_kpoint(cls, spacegroup, efermi, rec_lattice, spinor,
                    IBstart, IBend, NBout, ik, kpt, WF, Energy, kg, eKG, irreps,
                    calculate_traces=False,
                    degen_thresh=1e-8,
                    save_wf=True,
                    normalize=True,
                    **kwargs):
        # Pick energy of IBend+1 band to calculate gaps
        try:
            upper = Energy[IBend] - efermi
        except BaseException:
            upper = np.nan

        # Preserve only bands in between IBstart and IBend
        if WF is not None:
            WF = WF[IBstart:IBend]
        if Energy is not None:
            Energy = Energy[IBstart:IBend] - efermi


        kp = Kpoint(
            ik=ik,
            kpt=kpt,
            WF=WF,
            Energy=Energy,
            ig=kg,
            upper=upper,
            num_bands=NBout,
            RecLattice=rec_lattice,
            spinor=spinor,
            normalize=normalize,
            eKG=eKG,
        )
        kp.set_little_group(symmetries=spacegroup.u_symmetries)

        if irreps:
            # saved to further use in Separate()
            kwargs_kpoint = dict(
                degen_thresh=degen_thresh,
                refUC=spacegroup.refUC,
                shiftUC=spacegroup.shiftUC,
                symmetries_tables=spacegroup.u_symmetries_tables,
                save_wf=save_wf,
                calculate_traces=calculate_traces,
            )
            kp.init_traces(**kwargs_kpoint)
        else:
            kwargs_kpoint = None
        return kp, kwargs_kpoint

    @property
    def lattice(self):
        return self.spacegroup.real_lattice

    @property
    def Lattice(self):
        return self.spacegroup.real_lattice

    @property
    def RecLattice(self):
        return self.spacegroup.reciprocal_lattice

    @property
    def spinor(self):
        return self.spacegroup.spinor

    @property
    def magnetic(self):
        return self.spacegroup.magnetic

    @property
    def num_k(self):
        '''Getter for the number of k points'''
        return len(self.kpoints)

    def identify_irreps(self, kpnames):
        '''
        Identifies the irreducible representations of wave functions based on 
        the traces of symmetries of the little co-group. Each element of 
        `kpoints`  will be assigned the attribute `irreps` with the labels of 
        irreps.

        Parameters
        ----------
        kpnames : list
            List of labels of the maximal k points.
        '''

        for ik, KP in enumerate(self.kpoints):

            if kpnames is not None:
                irreps = self.spacegroup.get_irreps_from_table(kpnames[ik], KP.k)
            else:
                irreps = None
            KP.identify_irreps(irreptable=irreps)

    def write_characters(self, dftcell=True, refcell=True):
        '''
        For each k point, write the energy levels, their degeneracies, traces 
        of the little cogroup's symmetries, and the direct and indirect gaps. 
        Also the irreps, if they have been identified. If the crystal is 
        inversion symmetries, the number of total inversion odd states, the 
        Z2 and Z4 numbers will be written.
        '''

        for KP in self.kpoints:

            # Print block of irreps and their characters
            KP.write_characters(dftcell=dftcell, refcell=refcell)

            # Print number of inversion odd Kramers pairs
            if KP.num_bandinvs is None:
                logger.output("\nInvariant under inversion: No")
            else:
                logger.output("\nInvariant under inversion: Yes")
                if self.spinor and not self.magnetic:
                    logger.output("Number of inversions-odd Kramers pairs : %s", int(KP.num_bandinvs / 2))
                else:
                    logger.output("Number of inversions-odd states : %s", KP.num_bandinvs)

            # Print gap with respect to next band
            if not np.isnan(KP.upper):
                logger.output("Gap with upper bands: %s", KP.upper - KP.Energy_mean[-1])

        # Print total number of band inversions
        if self.spinor and not self.magnetic:
            logger.output("\nTOTAL number of inversions-odd Kramers pairs : %s", int(self.num_bandinvs / 2))
        else:
            logger.output("TOTAL number of inversions-odd states : %s", self.num_bandinvs)
        if not self.magnetic:
            logger.output('Z2 invariant: %s', int(self.num_bandinvs / 2 % 2))
            logger.output('Z4 invariant: %s', int(self.num_bandinvs / 2 % 4))

        # Print indirect gap and smallest direct gap
        logger.output('Indirect gap: %s', self.gap_indirect)
        logger.output('Smallest direct gap in the given set of k-points: %s', self.gap_direct)


    def json(self, kpnames=None):
        '''
        Prepare a dictionary to save the data in JSON format.

        Parameters
        ----------
        kpnames : list
            List of labels of the maximal k points.

        Returns
        -------
        json_data : dict
            Dictionary with the data.
        '''

        kpline = self.KPOINTSline()
        json_data = {}
        json_data['kpoints line'] = kpline
        json_data['k points'] = []

        for ik, KP in enumerate(self.kpoints):
            json_kpoint = KP.json()
            json_kpoint['kp in line'] = kpline[ik]
            if kpnames is None:
                json_kpoint['kpname'] = None
            else:
                json_kpoint['kpname'] = kpnames[ik]
            json_data['k points'].append(json_kpoint)

        json_data['indirect gap (eV)'] = self.gap_indirect
        json_data['Minimal direct gap (eV)'] = self.gap_direct

        if self.spinor and not self.magnetic:
            json_data["number of inversion-odd Kramers pairs"] = int(self.num_bandinvs / 2)
            json_data["Z4"] = int(self.num_bandinvs / 2) % 4,
        else:
            json_data["number of inversion-odd states"] = self.num_bandinvs

        try:
            json_data['symmetry indicators'] = self.symmetry_indicators
        except RuntimeError:  # irreps not identified beforehand
            pass

        if hasattr(self, 'classification'):  # compute_ebr_decomposition was run
            json_data['classification'] = self.classification
            json_data['ebr decomposition'] = {}
            json_data['ebr decomposition']['y'] = self.y
            json_data['ebr decomposition']['y_prime'] = self.y_prime
            json_data['ebr decomposition']['solutions'] = self.ebr_decompositions

        return json_data

    @property
    def gap_direct(self):
        '''
        Getter for the direct gap

        Returns
        -------
        gap : float
            Smallest direct gap
        '''

        gap = np.inf
        for KP in self.kpoints:
            gap = min(gap, KP.upper - KP.Energy_mean[-1])
        return gap

    @property
    def gap_indirect(self):
        '''
        Getter for the indirect gap

        Returns
        -------
        gap : float
            Smallest indirect gap
        '''

        min_upper = np.inf  # smallest energy of bands above set
        max_lower = -np.inf  # largest energy of bands in the set
        for KP in self.kpoints:
            min_upper = min(min_upper, KP.upper)
            max_lower = max(max_lower, KP.Energy_mean[-1])
        return min_upper - max_lower

    @property
    def num_bandinvs(self):
        '''
        Getter for the total number of inversion odd states

        Returns
        -------
        num_bandinvs : int
            Total number of inversion odd states. 0 if the crystal is not 
            inversion symmetric.
        '''

        num_bandinvs = 0
        for KP in self.kpoints:
            if KP.num_bandinvs is not None:
                num_bandinvs += KP.num_bandinvs
        return num_bandinvs

    def write_irrepsfile(self):
        '''
        Write the file `irreps.dat` with the identified irreps.
        '''

        file = open('irreps.dat', 'w')
        for KP in self.kpoints:
            KP.write_irrepsfile(file)
        file.close()


    @property
    def num_bands(self):
        """
        Return number of bands. Raise RuntimeError if the number of bands 
        varies from on k-point to the other.

        Returns
        -------
        int
            Number of bands in every k-point.
        """
        nbarray = [k.num_bands for k in self.kpoints]
        if len(set(nbarray)) > 1:
            raise RuntimeError(f"the numbers of bands differs over k-points: {nbarray} \n cannot write trace.txt \n")
        if len(nbarray) == 0:
            raise RuntimeError(f"do we have any k-points??? NB={nbarray} \n cannot write trace.txt \n")
        return nbarray[0]

    def write_trace(self,):
        """
        Generate `trace.txt` file to upload to the program `CheckTopologicalMat` 
        in `BCS <https://www.cryst.ehu.es/cgi-bin/cryst/programs/topological.pl>`_ .
        """

        f = open("trace.txt", "w")
        f.write(f"{self.num_bands}  \n{1 if self.spinor else 0}  \n")

        f.write(self.spacegroup.write_trace())
        # Number of maximal k-vectors in the space group. In the next files
        # introduce the components of the maximal k-vectors
        f.write(f"  {len(self.kpoints)}  \n")
        for KP in self.kpoints:
            f.write("   ".join(f"{x:10.6f}" for x in KP.k) + "\n")
        for KP in self.kpoints:
            f.write(KP.write_trace())

    def Separate(self, isymop, groupKramers=True):
        """
        Separate band structure according to the eigenvalues of a symmetry 
        operation.

        Parameters
        ----------
        isymop : int
            Index of symmetry used for the separation. (counting from 0)
        groupKramers : bool, default=True
            If `True`, states will be coupled by Kramers' pairs.

        Returns
        -------
        subspaces : dict
            Each key is an eigenvalue of the symmetry operation and the
            corresponding value is an instance of `class` `BandStructure` for 
            the subspace of that eigenvalue.
        """

        if isymop == self.spacegroup.get_identity_index():
            return {isymop: self}

        # Print description of symmetry used for separation
        symop = self.spacegroup.symmetries[isymop]
        symop.show()

        # to do: allow for separation in terms of antiunitary symmetries
        if isymop > len(self.spacegroup.u_symmetries):
            raise RuntimeError("Separation in terms of antiunitary symmetries "
                               "not implemented for now.")

        # Separate each k-point
        kpseparated = [
            kp.Separate(symop, groupKramers=groupKramers, kwargs_kpoint=self.kwargs_kpoint)
            for kp in self.kpoints
        ]  # each element is a dict with separated bandstructure of a k-point

        allvalues = np.array(sum((list(kps.keys()) for kps in kpseparated), []))
        if groupKramers:
            allvalues = allvalues[np.argsort(np.real(allvalues))].real
            block_indices = get_block_indices(allvalues, thresh=0.01, cyclic=False)
            if len(block_indices) > 1:
                allvalues = set(
                    [allvalues[b1:b2].mean() for b1, b2 in block_indices]
                )  # unrepeated Re parts of all eigenvalues
                subspaces = {}
                for vv in allvalues:
                    other = copy.copy(self)
                    other.kpoints = []
                    for K in kpseparated:
                        vk = list(K.keys())
                        vk0 = vk[np.argmin(np.abs(vv - vk))]
                        if abs(vk0 - vv) < 0.05:
                            other.kpoints.append(K[vk0])
                    subspaces[vv] = other  # unnecessary indent ?
                return subspaces
            else:
                return dict({allvalues.mean(): self})
        else:
            allvalues = allvalues[np.argsort(np.angle(allvalues))]
            logger.debug("allvalues: %s", allvalues)
            block_indices = get_block_indices(allvalues, thresh=0.01, cyclic=True)
            nv = len(allvalues)
            if len(block_indices) > 1:
                allvalues = set([np.roll(allvalues, -b1)[: (b2 - b1) % nv].mean()
                                 for b1, b2 in block_indices])
                logger.debug("Distinct values: %s", allvalues)
                subspaces = {}
                for vv in allvalues:
                    other = copy.copy(self)
                    other.kpoints = []
                    for K in kpseparated:
                        vk = list(K.keys())
                        vk0 = vk[np.argmin(np.abs(vv - vk))]
                        if abs(vk0 - vv) < 0.05:
                            other.kpoints.append(K[vk0])
                        subspaces[vv] = other
                return subspaces
            else:
                return dict({allvalues.mean(): self})

    def zakphase(self):
        r"""
        Calculate Zak phases along a path for a set of states.

        Returns
        -------
        z : array
            `z[i]` contains the total  (trace) zak phase (divided by 
            :math:`2\pi`) for the subspace of the first i-bands.
        array
            The :math:`i^{th}` element is the gap between :math:`i^{th}` and
            :math:`(i+1)^{th}` bands in the considered set of bands. 
        array
            The :math:`i^{th}` element is the mean energy between :math:`i^{th}` 
            and :math:`(i+1)^{th}` bands in the considered set of bands. 
        array
            Each line contains the local gaps between pairs of bands in a 
            k-point of the path. The :math:`i^{th}` column is the local gap 
            between :math:`i^{th}` and :math:`(i+1)^{th}` bands.
        """
        overlaps = [
            x.overlap(y)
            for x, y in zip(self.kpoints, self.kpoints[1:] + [self.kpoints[0]])
        ]
        logger.output("overlaps")
        for O in overlaps:
            logger.output("%s %s", np.abs(O[0, 0]), np.angle(O[0, 0]))
        logger.output("   sum   %s", np.sum(np.angle(O[0, 0]) for O in overlaps) / np.pi)
        nmax = np.min([o.shape for o in overlaps])
        # calculate zak phase in incresing dimension of the subspace (1 band,
        # 2 bands, 3 bands,...)
        z = np.angle(
            [[np.linalg.det(O[:n, :n]) for n in range(1, nmax + 1)] for O in overlaps]
        ).sum(axis=0) % (2 * np.pi)
        emin = np.hstack((np.min([k.Energy[1:nmax] for k in self.kpoints], axis=0),
                          [np.inf]))
        emax = np.max([k.Energy[:nmax] for k in self.kpoints], axis=0)
        locgap = np.hstack((np.min([k.Energy[1:nmax] - k.Energy[0: nmax - 1] for k in self.kpoints], axis=0,),
                            [np.inf],))
        return z, emin - emax, (emin + emax) / 2, locgap

    def wcc(self):
        r"""
        Calculate Wilson loops.

        Returns
        -------
        array
            Eigenvalues of the Wilson loop operator, divided by :math:`2\pi`.

        """
        overlaps = [
            x.overlap(y)
            for x, y in zip(self.kpoints, self.kpoints[1:] + [self.kpoints[0]])
        ]
        wilson = functools.reduce(
            np.dot,
            [functools.reduce(np.dot, np.linalg.svd(O)[0:3:2]) for O in overlaps],
        )
        return np.sort((np.angle(np.linalg.eig(wilson)) / (2 * np.pi)) % 1)

    def write_plotfile(self, filename='bands-tognuplot.dat'):
        """
        Generate lines for a band structure plot, with cummulative length of the
        k-path as values for the x-axis and energy-levels for the y-axis.

        Returns
        -------
        str
            Lines to write into a file that will be parsed to plot the band 
            structure.
        """

        kpline = self.KPOINTSline()

        # Prepare energies at each k point
        energies_expanded = np.full((self.num_bands, len(kpline)), np.inf)
        for ik, kp in enumerate(self.kpoints):
            count = 0
            for iset, deg in enumerate(kp.degeneracies):
                for _ in range(deg):
                    energies_expanded[count, ik] = kp.Energy_mean[iset]
                    count += 1

        # Write energies of each band
        file = open(filename, 'w')
        file.write('column 1: k, column 2: energy in eV (w.r.t. Fermi level)')
        for iband in range(self.num_bands):
            file.write('\n')  # blank line separating blocks of k points
            for k, energy in zip(kpline, energies_expanded[iband]):
                file.write(f"{k:8.4f}    {energy:8.4f}\n")
        file.close()

    def KPOINTSline(self, kpred=None, supercell=None, breakTHRESH=0.1):
        """
        Calculate cumulative length along a k-path in cartesian coordinates.
        ACCESSED DIRECTLY BY BANDUPPY>=0.3.4. DO NOT CHANGE UNLESS NECESSARY. 
        NOTIFY THE DEVELOPERS IF ANY CHANGE IS MADE.

        Parameters
        ----------
        kpred : list, default=None
            Each element contains the direct coordinates of a k-point in the
            attribute `kpoints`.
        supercell : array, shape=(3,3), default=None
                Describes how the lattice vectors of the (super)cell used in the 
                calculation are expressed in the basis vectors of the primitive 
                cell. USED IN BANDUPPY. DO NOT CHANGE UNLESS NECESSARY.
        breakTHRESH : float, default=0.1
            If the distance between two neighboring k-points in the path is 
            larger than `breakTHRESH`, it is taken to be 0. Set `breakTHRESH` 
            to a large value if the unforlded kpoints line is continuous.

        Returns
        -------
        K : array
            Each element is the cumulative distance along the path up to a 
            k-point. The first element is 0, so that the number of elements
            matches the number of k-points in the path.
        """
        if kpred is None:
            kpred = [k.k for k in self.kpoints]
        if supercell is None:
            reciprocal_lattice = self.RecLattice
        else:
            reciprocal_lattice = supercell.T @ self.RecLattice
        KPcart = np.dot(kpred, reciprocal_lattice)
        K = np.zeros(KPcart.shape[0])
        k = np.linalg.norm(KPcart[1:, :] - KPcart[:-1, :], axis=1)
        k[k > breakTHRESH] = 0.0
        K[1:] = np.cumsum(k)
        return K


    def get_dmn(self, grid=None, degen_thresh=1e-2, unitary=True, unitary_params={},
                irreducible=False, Ecut=None):
        """
        grid : tuple(int), optional
            the grid of kpoints (3 integers), if None, the grid is taken from the object if is not None), 
            else determined from the kpoints
            may be used to reduce the grid (by an integer factor) for the symmetry analysis
        degen_thresh : float, optional
            the threshold for the degeneracy of the bands. Only transformations between bands
             with energy difference smaller than this value are considered
        unitary : bool, optional
            if True, the transformation matrices are made unitary explicitly
        unitary_params : dict, optional
            parameters to be passed to :func:`~irrep.utility.orthogonalize`

        Returns
        -------
        dict with the following keys:
            grid : tuple(int)
                the grid of kpoints (3 integers - number of kpoints in each direction)
            kpoints : np.array((NK,3))
                the list of kpoints
            kptirr : list of int
                kptirr[i] is the index of the i-th irreducible kpoint in the list of kpoints
            kptirr2kpt : array of int
                kptirr2kpt[i,isym]=j means that the i-th irreducible kpoint
            kpt2kptirr : array of int
                kpt2kptirr[j]=i means that the j-th kpoint is the i-th irreducible kpoint
            d_band_blocks : list of list of list of array
                d_band_blocks[i][isym] is a list of transformation matrices 
                between (almost degenerate) bands at the i-th irreducible kpoint
                under the isym-th symmetry operation
            d_band_block_indices : list of list of int
                d_band_block_indices[i] is a list of indices of the bands that are almost degenerate
                at the i-th irreducible kpoint        
        """

        kpt_latt_grid = np.array([KP.K  for KP in self.kpoints])
        if grid is None:
            grid = self.mp_grid
        grid, selected_kpoints = grid_from_kpoints(kpt_latt_grid, grid=grid, allow_missing=irreducible)
        # print(f"grid: {grid}, selected_kpoints: {selected_kpoints}")
        kptirr = select_irreducible(kpt_latt_grid[selected_kpoints], spacegroup=self.spacegroup)
        if irreducible:
            # print(f"kptirr: {kptirr}")
            selected_kpoints = selected_kpoints[kptirr]
            kptirr = np.arange(len(kptirr), dtype=int)
        kpt_latt_grid = kpt_latt_grid[selected_kpoints]
        Nsym = self.spacegroup.size
        if irreducible:
            kpt_latt_grid, kptirr2kpt, kpt2kptirr, kpt_from_kptirr_isym = restore_full_grid(kpt_latt_grid, grid=grid, spacegroup=self.spacegroup)
            # debug
            # print(f"restored kpt_latt_grid: {kpt_latt_grid}")
            # print(f"restored kptirr2kpt: {kptirr2kpt}")
            # print(f"restored kpt2kptirr: {kpt2kptirr}")
            # print(f"restored kpt_from_kptirr_isym: {kpt_from_kptirr_isym}")
        else:
            assert len(kpt_latt_grid) == np.prod(grid), \
                f"the number of kpoints {len(kpt_latt_grid)} does not match the grid {grid}.\n" \
                f"Use the `grid` argument to specify the grid of kpoints."
            kptirr2kpt, kpt2kptirr, kpt_from_kptirr_isym = get_mapping_irr(kpt_latt_grid, kptirr, self.spacegroup)


        def get_K(ik):
            return self.kpoints[selected_kpoints[ik]]


        d_band_blocks = [[[] for _ in range(Nsym)] for _ in range(len(kptirr))]
        d_band_block_indices = []



        for i, ikirr in enumerate(kptirr):
            K1 = get_K(ikirr)
            block_indices = get_block_indices(K1.Energy_raw, thresh=degen_thresh, cyclic=False)
            d_band_block_indices.append(block_indices)
            extra_kpoints = {}
            for isym, symop in enumerate(self.spacegroup.symmetries):
                ik2 = kptirr2kpt[i, isym]
                if not irreducible or ik2 in kptirr:
                    K2 = get_K(kptirr2kpt[i, isym])
                else:
                    if ik2 not in extra_kpoints:
                        isym_loc = kpt_from_kptirr_isym[ik2]
                        # print(f"transforming k-point {ikirr}={K1.k} with symmetry {isym_loc} to k-point {ik2} = {kpt_latt_grid[ik2]}")
                        symop = self.spacegroup.symmetries[isym_loc]
                        # symop.show()
                        # TODO: in principle, here it is not needed to transform the k-point,
                        # For the first symmetry the transformation is the identity
                        # For the rest the transformations can be obtained from the
                        # little group of the irreducible k-point. But we do it
                        # here explicitly, further it will be checked, and recoded
                        K2 = K1.get_transformed_copy(symmetry_operation=symop,
                                                     k_new=kpt_latt_grid[ik2])
                        extra_kpoints[ik2] = K2
                    K2 = extra_kpoints[ik2]
                block_list = K1.symm_matrix(K2, symop, block_indices=block_indices,
                                            unitary=unitary, unitary_params=unitary_params,
                                            Ecut=Ecut)
                d_band_blocks[i][isym] = [np.ascontiguousarray(b) for b in block_list]
                if irreducible and ik2 not in kptirr:
                    # check if the transformation is correct
                    if isym == kpt_from_kptirr_isym[ik2]:
                        for ind, block in zip(block_indices, d_band_blocks[i][isym]):
                            assert np.allclose(block, np.eye(ind[1] - ind[0])), \
                                f"Transformation matrix for k-point {ik2} under symmetry {isym} is not identity for bands {ind[0]}-{ind[1] - 1}.\n" \
                                f"Transformation matrix:\n{block}\nExpected identity matrix.\n"

        return dict(grid=grid,
                    kpoints=kpt_latt_grid,
                    kptirr=kptirr,
                    kptirr2kpt=kptirr2kpt,
                    kpt2kptirr=kpt2kptirr,
                    kpt_from_kptirr_isym=kpt_from_kptirr_isym,
                    d_band_blocks=d_band_blocks,
                    d_band_block_indices=d_band_block_indices,
                    selected_kpoints=selected_kpoints,)

    def get_irrep_counts(self, filter_valid=True):
        """
        Returns a dictionary with irrep labels as keys and multiplicity 
        as values.

        Parameters
        ----------
        filter_valid : bool, optional
            count only integer multiplicities, by default True
        """

        irrep_data = []
        for kpoint in self.kpoints:
            if 'None' in kpoint.irreps:
                raise RuntimeError(
                    "Could not get the irrep counts because irreps must be identified."
                )
            else:
                irrep_data.append(kpoint.irreps)

        # dictionary: {label of irrep: total multiplicity}
        irrep_dict = {}
        for point in irrep_data:
            for irrep in point:
                for label, multi in irrep.items():
                    # only add valid multiplicities (filter out uncoverged bands)
                    valid_multi = check_multiplicity(multi)
                    if valid_multi or (filter_valid is False):
                        multi = np.real(multi).round(0)
                        # If the irrep's label doesn't exist yet, create it
                        irrep_dict.setdefault(label, 0)
                        irrep_dict[label] += multi

        return irrep_dict

    @cached_property
    def symmetry_indicators(self):
        '''
        Lazy getter to return the symmetry indicators. 

        Returns
        -------
        indicators_dict : dict
            Keys and values are labels of indicators and their values, 
            respectively. If the space group doesn't have nontrivial 
            indicators, `None` is returned

        Raises
        ------
        RuntimeError
            If the irreps have not been identified beforehand via 
            `identify_irreps`
        '''

        # Identify_irreps must be used beforehand
        try:
            irrep_dict = self.get_irrep_counts()
        except RuntimeError:
            raise RuntimeError(
                "Could not compute the symmetry indicators "
                "because irreps must be identified. Try specifying -kpnames "
                "in the CLI (or run BandStructure.identify_irreps if you are "
                "using IrRep as a package"
            )

        # Load symmetry indicators file
        si_table = self.load_si_table()
        if self.spacegroup.number_str not in si_table:
            logger.output("There are no non-trivial symmetry indicators for this space "
                          "group")
            indicators_dict = None

        else:
            si_table = si_table[self.spacegroup.number_str]["indicators"]

            indicators_dict = {}
            for indicator in si_table:
                si_factors = si_table[indicator]["factors"]
                total = 0
                for label, value in si_factors.items():
                    total += value * irrep_dict.get(label, 0)
                indicators_dict[indicator] = total % si_table[indicator]['mod']

        return indicators_dict

    def print_symmetry_indicators(self):
        """
        Computes and prints the symmetry-indicator information.

        Notes
        -----
        Method identify_irreps must have been called beforehand
        """

        logger.output("\n---------- SYMMETRY INDICATORS ----------\n")

        if self.symmetry_indicators is None:
            logger.output("Space group %s has no nontrivial indicators", self.spacegroup.name)

        else:
            si_table = self.load_si_table()
            si_table = si_table[self.spacegroup.number_str]["indicators"]

            for indicator in si_table:

                # String for the formula to calculate the indicator
                si_factors = si_table[indicator]["factors"]
                terms = [
                    f"{factor} x {label}" for label, factor in
                    si_factors.items() if factor != 0
                ]
                definition_str = " + ".join(terms)

                logger.output("%s = %s", indicator, self.symmetry_indicators[indicator])
                logger.output("\tDefinition: (%s) mod %s", definition_str, si_table[indicator]['mod'])

    def compute_ebr_decomposition(self):
        '''
        Compute EBR decomposition. Sets values for attributes `classification`, 
        `ebr_decompositions`, `y` and `y_prime`

        Raises
        ------
        RuntimeError
            Irreps were not identified beforehand by running `identify_irreps`
        '''

        from .ebrs import (
            compute_topological_classification_vector,
            ORTOOLS_AVAILABLE,
            compute_ebr_decomposition,
        )

        # Load data from EBR files
        ebr_data = load_ebr_data(self.spacegroup.number_str, self.spinor)

        try:
            irrep_counts = self.get_irrep_counts()
        except RuntimeError:
            logger.output(
                "Could not compute the EBR decomposition because counting of "
                "irreps failed."
            )

        (self.y,
         self.y_prime,
         nontrivial
        ) = compute_topological_classification_vector(irrep_counts, ebr_data)


        # Stable topological, don't compute EBR decompositions
        if nontrivial:
            self.classification = 'STABLE TOPOLOGICAL'
            self.ebr_decompositions = None
            return

        # Fragile or trivial, but cannot ortools not installed
        elif not ORTOOLS_AVAILABLE:
            self.ebr_decomposition = None
            logger.output(
                "There exists integer-valued solutions to the EBR decomposition "
                "problem, so the set of bands is TRIVIAL or displays FRAGILE TOPOLOGY. "
                "Install OR-Tools to compute decompositions."
            )

        else:
            logger.output('Calculating decomposition in terms of EBRs. '
                          'This can take some time...')
            self.ebr_decompositions, is_positive = compute_ebr_decomposition(ebr_data, self.y)
            if is_positive:
                self.classification = 'ATOMIC LIMIT'
            else:
                self.classification = 'FRAGILE TOPOLOGICAL'


    def print_ebr_decomposition(self):
        r"""
        Computes and prints the EBR decomposition information. If the bands are
        trivial or fragile-topological, it tries to find EBR decompositions using
        ORtools if installed.

        Notes
        -----
        The Smith decomposition follows this notation:

        .. math::

            EBR \cdot x = y, \\
            EBR = U^{-1} \cdot R \cdot R^{-1},\\
            R \cdot Y = C, \\
            x' = V^{-1} \cdot x,\\
            y' = U \cdot y.

        Raises
        ------
        RuntimeError
            Irreps were not identified beforehand by running `identify_irreps`
        """

        from .ebrs import (
            compose_irrep_string,
            get_ebr_names_and_positions,
            compose_ebr_string,
            get_smith_form,
        )
        from .utility import vector_pprint

        # General block printed always
        logger.output("\n---------- EBR DECOMPOSITION ----------\n")
        logger.output('Classification: %s', self.classification)

        try:
            irrep_counts = self.get_irrep_counts()
        except RuntimeError:
            logger.output(
                "Could not compute the EBR decomposition because counting of "
                "irreps failed."
            )
        ebr_data = load_ebr_data(self.spacegroup.number_str, self.spinor)
        basis_labels = ebr_data["basis"]["irrep_labels"]
        _, d, _ = get_smith_form(ebr_data)
        smith_diagonal = d.diagonal()
        logger.output(
            f"Irrep decomposition at high-symmetry points:\n\n{compose_irrep_string(irrep_counts)}"
            f"\n\nIrrep basis:\n{vector_pprint(basis_labels, fmt='s')}"
            f"\n\nSymmetry vector (y):\n{vector_pprint(self.y, fmt='d')}"
            f"\n\nTransformed symmetry vector (y'):\n{vector_pprint(self.y_prime, fmt='d')}"
            f"\n\nSmith singular values:\n{vector_pprint(smith_diagonal, fmt='d')}"
            f"\n\nNotation: EBR.x=y,  U.EBR.V=R,  y'=U.y"
        )

        # If EBR decomposition wasn't computed because ortools isn't installed
        if (self.classification != 'STABLE TOPOLOGICAL' and
                self.ebr_decompositions is None):
            logger.output(
                "There exists integer-valued solutions to the EBR decomposition "
                "problem, so the set of bands is TRIVIAL or displays FRAGILE TOPOLOGY. "
                "Install OR-Tools and compute decompositions again"
            )

        # If EBR decomposition was computed
        elif self.classification in ['ATOMIC LIMIT', 'FRAGILE TOPOLOGIVAL']:
            logger.output('Printing EBR decompositions:')
            ebr_list = get_ebr_names_and_positions(ebr_data)
            for i, sol in enumerate(self.ebr_decompositions):
                logger.output("Solution %s \n", i + 1)
                logger.output("%s \n", compose_ebr_string(sol, ebr_list))


    def load_si_table(self):
        '''
        Load table of symmetry indicators

        Returns
        -------
        dict
            Data loaded from the file of symmetry indicators
        '''
        return load_si_table(magnetic=self.magnetic, spinor=self.spinor)


def check_multiplicity(multi):
    """Checks if an irrep multiplicity is correct, i.e. integer.

    Parameters
    ----------
    multi : float
        irrep multiplicity

    Returns
    -------
    bool
        True if correct, else False
    """

    # is real
    if not np.isclose(np.imag(multi), 0, rtol=0, atol=1e-3):
        return False
    # is integer
    if not np.isclose(multi, np.round(multi), rtol=0, atol=1e-3):
        return False

    return True
