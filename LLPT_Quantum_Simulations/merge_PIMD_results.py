from ase import io 
import numpy as np 
from natsort import natsorted
import argparse
import os
import shutil


def data_path(P,T,mass,phase,case): 
    return f"/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/576atoms/T{T}/p{P}/mass{mass}/{phase}/{case}/"

def merge_simulation_results(press,temp,mass,phase,case):
    fpath=data_path(press,temp,mass,phase,case)
    all_data = natsorted(os.listdir(fpath))
    filtering_substring = ["simulation.out"]
    simout_filelist = list(filter(lambda x: any(substring in x for substring in filtering_substring), all_data))
    FO = open(fpath+f"analysis/P{press}T{temp}isotope{mass}merged_simulation.csv",'w')
    sim_out_array = []
    for file_name in simout_filelist:
        with open(fpath+file_name) as fin:
            all_rows = fin.read().split('\n')
            for idx,row in enumerate(all_rows):
                columns = row.split()
                if len(columns)!=19:
                    continue
                if columns[0]=="#":
                    continue
                FO.write(','.join(columns))
                FO.write('\n')
                sim_out_array.append(list(map(float,columns)))

    FO.close()
    sim_out_array = np.array(sim_out_array)
    np.save(fpath+f"analysis/P{press}T{temp}isotope{mass}merged_simulation.npy",sim_out_array)

    #return sim_out_array

def merge_forces(P,temp,num_beads,mass,phase,case):
    fpath=data_path(P,temp,mass,phase,case)
    all_data = natsorted(os.listdir(fpath))
    fl=0
    if num_beads>=10:
        fl=1
    for bead_num in range(num_beads):
        if fl:
            if bead_num<10:
                bead_n = "0"+str(bead_num)
            else:
                bead_n=str(bead_num)
        else:
            bead_n=str(bead_num)
        filtering_forces_substring = ["simulation.force_"+bead_n]
        forces_filelist = list(filter(lambda x: any(substring in x for substring in filtering_forces_substring), all_data))
        forces_filelist = natsorted(forces_filelist)
        with open(fpath+f"analysis/P{P}T{temp}isotope{mass}merged_forces_{bead_n}.xyz",'wb') as wfd:
            for file_name in forces_filelist:
                with open(fpath+file_name,"rb") as fin:
                    shutil.copyfileobj(fin, wfd)
                    



def merge_positions(P,temp,num_beads,mass,phase,case):
    fpath=data_path(P,temp,mass,phase,case)
    all_data = natsorted(os.listdir(fpath))
    fl=0
    if num_beads>=10:
        fl=1
    for bead_num in range(num_beads):
        if fl:
            if bead_num<10:
                bead_n = "0"+str(bead_num)
            else:
                bead_n=str(bead_num)
        else:
            bead_n=str(bead_num)
        filtering_pos_substring = ["simulation.pos_"+bead_n]
        pos_filelist = list(filter(lambda x: any(substring in x for substring in filtering_pos_substring), all_data))
        pos_filelist = natsorted(pos_filelist)
        with open(fpath+f"analysis/P{P}T{temp}isotope{mass}merged_pos_{bead_n}.xyz",'wb') as wfd:
            for file_name in pos_filelist:
                with open(fpath+file_name,"rb") as fin:
                    shutil.copyfileobj(fin, wfd)

def main():
    parser = argparse.ArgumentParser(description='enter pressure temperature to merge')
    parser.add_argument('-n', '--nbeads', dest='nbeads', type=int, help='number of beads')
    parser.add_argument('-t', '--temp', dest='temp', type=int, help='temperature',required=True)
    parser.add_argument('-p', '--pres', dest='pressure', type=int, help='pressure',required=True)
    parser.add_argument('-f','--phase',dest='phase',help="phase",required=True)
    parser.add_argument('-c','--case',dest='case',help="case-- NPT, NVT or something else default NPT",default="NPT")
    parser.add_argument('-m','--mass',dest='mass',help="which isotope pick from 1 to 4",required=True)

    args = parser.parse_args()
    press = args.pressure
    temp = args.temp
    nbeads = args.nbeads
    phase = args.phase
    case = args.case
    mass = args.mass

    merge_simulation_results(press,temp,mass,phase,case)
    #merge_forces(press,temp,nbeads,mass,phase,case)
    merge_positions(press,temp,nbeads,mass,phase,case)

    

if __name__ == '__main__':
    main()
