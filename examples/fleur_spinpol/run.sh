#!/bin/bash
# One run per spin channel; the two give different bands, which is the point.
irrep -code=fleur -prefix=WF1_basis.hdf -kpoints=1 -IBend=6 -kpnames=GM -spin_channel=up
irrep -code=fleur -prefix=WF1_basis.hdf -kpoints=1 -IBend=6 -kpnames=GM -spin_channel=dw
