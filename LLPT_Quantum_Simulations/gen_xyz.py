import sys
import os
sys.path.append("/projects/bcqo/shubhanggoswami/paul_ricky_codes/mysharelib")
sys.path.append("/projects/bcqo/shubhanggoswami/paul_ricky_codes/solid_hydrogen")
sys.path.append("/projects/bcqo/shubhanggoswami/paul_ricky_codes/harvest_qmcpack")
from ase.io import read, write
from qharv_db.ase_md import mhcpc_supercell
from mytool import myio
import glob
from collections import defaultdict

def find_closest_temperature_path_for_intial_config(temp,natom,case="atomic"):
  data_folder = f"/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29/{natom}atoms/"
  temperature_paths = glob.glob(os.path.join(data_folder,f"p*/liquid/NPT_mliap/{temp}/analysis"))
  #get t from the temperature_paths 
  tlist = [float(path.split("/")[-1]) for path in temperature_paths]
  #find temperature closest to the given temp
  closest_t = min(tlist, key=lambda x: abs(x-temp))
  return f"/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29/{natom}atoms/p*/liquid/NPT_mliap/{closest_t}/analysis/dump.merged.atom"

def main():
  natom=576
  # elements_to_masses = {1:["H"],2:["D"],3:["T"]}
  prange_dict = {1700:(186,198), 1800:(179,189)}
  temps_dic={1800:list(range(172,180,3)), 1700:[172,175,177,180,185]}

  for temp in temps_dic.keys():
  #for temp in [1800,1700]:
    atomic_initial_data_file = f"/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29/{natom}atoms/p{prange_dict[temp][1]}/liquid/NPT_mliap/{temp}/analysis/dump.merged.atom"
    molecular_initial_data_file = f"/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29/{natom}atoms/p{prange_dict[temp][0]}/liquid/NPT_mliap/{temp}/analysis/dump.merged.atom"
    for p in temps_dic[temp]:
    #for p in range(142,171,5): 
      atomic_atoms=read(atomic_initial_data_file,format='lammps-dump-text')
      molecular_atoms=read(molecular_initial_data_file,format='lammps-dump-text')
      au = atomic_atoms.get_masses()
      md = molecular_atoms.get_masses()
      for mass_factor in [1,2,3]:
        atomic_heavy_atoms = atomic_atoms.copy()
        atomic_heavy_atoms.set_masses(au*mass_factor)
        molecular_heavy_atoms = molecular_atoms.copy()
        molecular_heavy_atoms.set_masses(md*mass_factor)
        os.makedirs(f"T{temp}/p{p}/mass{mass_factor}", exist_ok=True)
        #myio.atoms2data(atomic_heavy_atoms,f"T{temp}/p{p}/mass{mass_factor}/data_atomic.txt",["H"])
        myio.atoms2ipixyz(atomic_heavy_atoms, f"T{temp}/p{p}/mass{mass_factor}/init_atomic.xyz")
        write(f"T{temp}/p{p}/mass{mass_factor}/data_atomic.txt", atomic_heavy_atoms, format='lammps-data', masses=True)
        #write(f"T{temp}/NPT_{p}GPa/mass{mass_factor}/init_atomic.xyz", atomic_heavy_atoms, format='xyz')
        #myio.atoms2data(molecular_heavy_atoms,f"T{temp}/p{p}/mass{mass_factor}/data_molecular.txt",["H"])
        myio.atoms2ipixyz(molecular_heavy_atoms, f"T{temp}/p{p}/mass{mass_factor}/init_molecular.xyz")
        write(f"T{temp}/p{p}/mass{mass_factor}/data_molecular.txt", molecular_heavy_atoms, format='lammps-data', masses=True)
        #write(f"T{temp}/NPT_{p}GPa/mass{mass_factor}/init_molecular.xyz", molecular_heavy_atoms, format='xyz')         
if __name__ == '__main__':
  main()