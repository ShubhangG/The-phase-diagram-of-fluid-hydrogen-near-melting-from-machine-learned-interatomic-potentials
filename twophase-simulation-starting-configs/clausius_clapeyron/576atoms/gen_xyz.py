from ase import io
import sys
sys.path.append("/work/nvme/bcqo/shubhanggoswami/paul_ricky_codes/mysharelib")
sys.path.append("/work/nvme/bcqo/shubhanggoswami/paul_ricky_codes/solid_hydrogen")
sys.path.append("/work/nvme/bcqo/shubhanggoswami/paul_ricky_codes/harvest_qmcpack")
from qharv_db.ase_md import mhcpc_supercell
from mytool import myio
from mytool import myfun

def gen_solid_xyz(pgpa,natom):
    atoms=mhcpc_supercell(pgpa,natom)
    myfun.mkdir("p{}".format(pgpa))
    myio.atoms2data(atoms,"p{}/data_solid.txt".format(pgpa),["H"])
    myio.atoms2ipixyz(atoms,"p{}/init_solid.xyz".format(pgpa))

# def gen_liquid_molecular_xyz(pgpa,natom):
#     liq_molecular_initial_data_file = f"/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29/{natom}atoms/p{prange_dict[temp][0]}/liquid/NPT_mliap/{temp}/analysis/dump.merged.atom"

# def gen_liquid_atomic_xyz(pgpa,natom):

def main():
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--pgpa', type=int, default=50,required=True)
    parser.add_argument('--natom', type=int, default=360, required=True)
    parser.add_argument('--phase', type=str, default="solid", required=True)
    args= parser.parse_args()
    pgpa = args.pgpa
    natom= args.natom
    phase = args.phase

    if phase == "solid":
        gen_solid_xyz(pgpa,natom)





if __name__ == '__main__':
    main()
