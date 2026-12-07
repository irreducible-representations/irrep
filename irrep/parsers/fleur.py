"""Parser for FLEUR outputs.

FLEUR is an all-electron FLAPW code, so a band is not a single plane-wave expansion: it is
one inside each muffin-tin sphere and another in the interstitial region between them. Only
the interstitial part is used here, and that is enough to identify the irreps.

The reason is that the interstitial region is *invariant* under the space group -- a symmetry
operation maps spheres onto spheres, hence the region between them onto itself. So the map
from a state to its plane-wave coefficients commutes with the symmetry action, and within an
irreducible multiplet Schur's lemma makes the resulting overlap proportional to the identity.
The representation matrices come out exact; only an overall norm is lost, and irrep
normalises the coefficients anyway. (The one thing this does not give is a matrix that is
unitary across a block which is *not* an irreducible multiplet -- an accidental near
degeneracy, or a band window that cuts a multiplet in half.)

WHAT FLEUR WRITES, AND WHAT IS READ FROM ITS ORDINARY OUTPUT

FLEUR emits only the two things that none of its other files carry, and interprets nothing:

    <seed>_basis.hdf   per k-point: the plane-wave index list, the eigenvector rows exactly
                       as they were read (local orbitals included), and the integers that
                       say where each block of rows begins

Everything else is taken from the files any FLEUR run already produces:

    inp.xml    lattice, atom positions, atomic numbers, rkmax, spin quantisation angles
    kpts.xml   the k-point list
    out.xml    eigenvalues and the Fermi energy

The two exceptions are not a design choice. The plane-wave list is rebuilt by FLEUR on every
call -- a box scan filtered by |k+G| < rkmax and then sorted -- and never stored, and the
eigenvector rows are indexed by that ordering, so regenerating the list here would mean
reproducing the sort exactly or pairing every coefficient with the wrong G. And the
eigenvectors themselves are deleted when the run ends.

Slicing the interstitial out of those rows, converting units, deriving the energy cutoff and
turning two angles into a moment direction are all done below, from the integers the file
declares. They are declared rather than assumed: the row layout of a spinor has three
different shapes depending on how the calculation was set up, and choosing the wrong one
produces wrong symmetry characters and no error.
"""

import os
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from ..gvectors import Hartree_eV
from ..utility import BOHR
from .common import ParserCommon


class ParserFleur(ParserCommon):
    """Parser for FLEUR outputs.

    Parameters
    ----------
    prefix : str
        Path to the HDF5 file FLEUR wrote, with or without the `.hdf` extension. The
        `inp.xml`, `kpts.xml` and `out.xml` of the same run are looked for beside it.
    """

    def __init__(self, prefix):
        super().__init__()
        self.filename = prefix if prefix.endswith(".hdf") else prefix + ".hdf"
        self.file = h5py.File(self.filename, "r")
        d = os.path.dirname(os.path.abspath(self.filename))
        self.inp = ET.parse(os.path.join(d, "inp.xml")).getroot()
        self.out = ET.parse(os.path.join(d, "out.xml")).getroot()
        # parse_header sets this; only a collinear spin-polarised run ever changes it.
        self.spin_channel = None
        self._read_inp()
        self._read_out()

    # ------------------------------------------------------------------ inp.xml
    def _read_inp(self):
        c = self.inp.find(".//bravaisMatrix")
        self.lattice = np.array([c.find(f"row-{i}").text.split() for i in (1, 2, 3)],
                                dtype=float)                      # Bohr, rows a1 a2 a3
        self.rkmax = float(self.inp.find(".//cutoffs").get("Kmax"))
        soc, mag = self.inp.find(".//soc"), self.inp.find(".//magnetism")
        self.l_soc = _bool(soc.get("l_soc")) if soc is not None else False
        self.l_noco = _bool(mag.get("l_noco")) if mag is not None else False
        self.jspins = int(mag.get("jspins")) if mag is not None else 1
        # Either route to a spinor: a non-collinear Hamiltonian, or spin-orbit added in a
        # second variation. Derived rather than stored -- the file does not need to repeat
        # what the input already says.
        self.spinor = self.l_soc or self.l_noco
        # Species carry the atomic number; groups carry the positions and, for a
        # non-collinear run, the local spin axis. The atomic NUMBER is what identifies an
        # atom for the symmetry analysis, never FLEUR's species index: one element may be
        # split into several species -- to give them different projections, say -- and that
        # split must not reach the space group, which would then see inequivalent atoms
        # where there is one element and return a smaller group.
        z_of = {s.get("name"): int(s.get("atomicNumber"))
                for s in self.inp.findall(".//species")}
        pos, typ, ang = [], [], []
        for g in self.inp.findall(".//atomGroup"):
            nc = g.find("nocoParams")
            a = float(nc.get("alpha")) if nc is not None else 0.0
            b = float(nc.get("beta")) if nc is not None else 0.0
            for r in g.findall("relPos"):
                pos.append([_frac(x) for x in r.text.split()])
                typ.append(z_of[g.get("species")])
                ang.append((a, b))
        self.positions = np.array(pos)
        self.typat = typ
        # Only the angles are stored, never the moment magnitudes -- FLEUR does not have
        # them at the point where the file is written. Two sites with parallel moments of
        # different size, a ferrimagnet, therefore look equivalent here; pass `magmom`
        # explicitly to override this.
        if self.l_noco or self.jspins == 2:
            a, b = np.array(ang).T
            self.magmom = np.stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)],
                                   axis=1)
        else:
            self.magmom = None

    # ------------------------------------------------------------------ out.xml
    def _read_out(self):
        self.efermi = float(self.out.find(".//FermiEnergy").get("value")) * Hartree_eV
        # One block per (k-point, spin), and both are kept. A spin-orbit or non-collinear
        # run puts the spinor eigenvalues in the spin=1 blocks and has nothing to choose;
        # a collinear spin-polarised run has a genuine second channel, and choosing it is
        # what spin_channel is for.
        self.eig = {}
        for e in self.out.iter("eigenvaluesAt"):
            key = (int(e.get("spin")), int(e.get("ikpt")))
            self.eig[key] = np.array(e.text.split(), dtype=float)
        b = self.inp.find(".//bands")
        self.min_band = int(b.get("minBand")) if b is not None else 1
        self.max_band = int(b.get("maxBand")) if b is not None else None

    # ------------------------------------------------------------------ interface
    def parse_header(self, spin_channel=None):
        spinpol = self.jspins == 2 and not (self.l_soc or self.l_noco)
        if spinpol and spin_channel is None:
            raise ValueError("need a spin channel ('up' or 'dw') for a spin-polarised run")
        if not spinpol and spin_channel is not None:
            raise ValueError(f"not a spin-polarised run, but spin channel is {spin_channel}")
        self.spin_channel = spin_channel
        # rkmax is the cutoff the basis was SELECTED with, so it bounds every |k+G| in the
        # file by construction. Recovering the bound from the plane waves that ended up
        # there instead rounds it down, and the consistency check downstream then fails.
        return (spinpol,
                0.5 * self.rkmax**2 * Hartree_eV,
                self.efermi,
                int(np.ravel(self.file.attrs["nkpt"])[0]),
                int(np.ravel(self.file["kpt_1"].attrs["nband"])[0]))

    @property
    def _ispin(self):
        """Which of the two collinear records to read: one for 'dw', zero otherwise.

        A spinor run reads both records and never comes through here with a channel set,
        so the default of zero is also what every non-polarised run gets.
        """
        return 1 if self.spin_channel == "dw" else 0

    def parse_lattice(self):
        lattice = self.lattice * BOHR
        # alat is a Quantum ESPRESSO notion that irrep only uses when writing a .sym file,
        # so it is derived rather than stored: |a1| is defined for any lattice.
        return lattice, self.positions, self.typat, float(np.linalg.norm(self.lattice[0]))

    def parse_magmom(self):
        """Magnetic moment directions, or None for a non-magnetic run.

        Passing these matters. Without them the space group comes back paramagnetic and
        symmetry is imposed that the states do not have: for bcc Fe it is the difference
        between 48 operations and 8, with nothing to warn you.
        """
        return self.magmom

    def get_kpt_coord(self, ik):
        return np.array(self.file["kpts"][ik]) if "kpts" in self.file \
            else self._kpts()[ik]

    def _kpts(self):
        if not hasattr(self, "_kl"):
            d = os.path.dirname(os.path.abspath(self.filename))
            root = ET.parse(os.path.join(d, "kpts.xml")).getroot()
            sel = self.inp.find(".//kPointListSelection")
            name = sel.get("listName") if sel is not None else None
            lst = [l for l in root.iter("kPointList") if name is None or l.get("name") == name]
            self._kl = np.array([[_frac(x) for x in k.text.split()]
                                 for k in lst[0].iter("kPoint")])
        return self._kl

    def parse_kpoint(self, ik, getE=True, getWF=True):
        g = self.file[f"kpt_{ik + 1}"]
        a = g.attrs
        nv = np.ravel(a["nv"]).astype(int)
        # nlotot = int(np.ravel(a["nlotot"])[0]) # this is not used
        nrec = int(np.ravel(a["nrec"])[0])
        row_dn = int(np.ravel(a["row_dn"])[0])
        nb = int(np.ravel(a["nband"])[0])
        kpt = self._kpts()[ik]

        if getE:
            e = self.eig[(self._ispin + 1, ik + 1)]
            Energy = e[self.min_band - 1:(self.max_band or len(e))] * Hartree_eV
        else:
            Energy = None
        if not getWF:
            return None, Energy, None, kpt

        # Which rows hold which spin component. A non-collinear spinor arrives STACKED in
        # one record and is reached by an offset; after a second variation the two halves
        # are separate records over the same scalar-relativistic basis, where the second nv
        # means nothing. The file states which of the two it is; it is not inferred.
        stacked = nrec == 1 and row_dn > 0
        if row_dn > 0:                                   # spinor, either shape
            if stacked:
                rec, off, nvc = (0, 0), (0, row_dn), (nv[0], nv[1])
            else:
                rec, off, nvc = (0, 1), (0, 0), (nv[0], nv[0])
            if nvc[0] != nvc[1]:
                raise RuntimeError(
                    "the two spinor components have different plane-wave sets and cannot "
                    "share one G list (this happens for a spin spiral)")
        else:
            # Not a spinor. A collinear spin-polarised run still writes one record per
            # channel, and spin_channel says which; everything else has only record zero.
            s = self._ispin
            rec, off, nvc = (s,), (0,), (nv[s],)

        # FLEUR writes (2, nrow, nband, nrec) and the Fortran HDF5 interface does not
        # transpose, so it arrives here as (nrec, nband, nrow, 2). Likewise gvec, written
        # as (3, ng, jspins), arrives as (jspins, ng, 3).
        z = np.array(g["z"])
        z = z[..., 0] + 1j * z[..., 1]                     # (nrec, nband, nrow)
        nG = nvc[0]
        WF = np.stack([z[rec[s], :nb, off[s]:off[s] + nG] for s in range(len(rec))],
                      axis=-1)                           # (nband, nG, nspinor)
        gv = np.array(g["gvec"], dtype=int)
        if len(rec) == 2 and stacked and gv.shape[0] > 1:
            # only a stacked spinor has two genuinely different lists; irrep takes one
            if not np.array_equal(gv[0, :nG], gv[1, :nG]):
                raise RuntimeError("the two spinor components list the same number of "
                                   "plane waves in a different order")
        # A collinear run writes one G list per channel, so the record index picks the
        # list too; a spinor shares one list between its two components.
        igv = rec[0] if gv.shape[0] > rec[0] else 0
        kg = gv[igv, :nG, :]
        return WF, Energy, kg, kpt

    def local_orbital_share(self, ik=0):
        """How much of each state is being left behind, per band.

        The local orbitals live only inside the spheres and form a separate invariant block
        of the basis, so dropping them does not change a normalised character. What it can
        do is leave a small plane-wave vector for a state that is almost entirely
        local-orbital, and then the character is computed from a small number.
        """
        g = self.file[f"kpt_{ik + 1}"]
        nv = int(np.ravel(g.attrs["nv"])[0])
        nlotot = int(np.ravel(g.attrs["nlotot"])[0])
        if nlotot == 0:
            return np.zeros(int(np.ravel(g.attrs["nband"])[0]))
        w = (np.array(g["z"])**2).sum(axis=-1)           # |z|^2, shape (nrec, nband, nrow)
        pw = w[:, :, :nv].sum(axis=(0, 2))
        lo = w[:, :, nv:nv + nlotot].sum(axis=(0, 2))
        return lo / (pw + lo)


def _bool(x):
    return str(x).strip().upper() in ("T", "TRUE", ".TRUE.")


def _frac(x):
    """FLEUR writes positions and k-points as fractions like 1.000/8.000."""
    return eval(x, {"__builtins__": {}}) if "/" in x else float(x)
