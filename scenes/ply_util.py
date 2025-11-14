from plyfile import *
import numpy as np
import os
from scenes.scene_import import *

def format_size_suffix(part_size, tolerance=1e-6):
    exponent = 0

    while abs(part_size - round(part_size)) > tolerance:
        part_size *= 10
        exponent -= 1

    part_size = int(round(part_size))
    return f"p{part_size}e{exponent}"

def load_particle_data(part_size, file_prefix,offset: list = [0.0, 0.0, 0.0]):

    size_str = format_size_suffix(part_size)

    ply_data = tsph.Ply_data(f"input_ply/{file_prefix}_{size_str}.ply",offset)
    return ply_data

def ply_file(part_size, file_prefix):

    size_str = format_size_suffix(part_size)

    ply_file_name = f"input_ply/{file_prefix}_{size_str}.ply"
    return ply_file_name

def find_matching_particles(ply_file_path, elastic_pos, atol=1e-5):

    ply_data = PlyData.read(ply_file_path)
    particle_positions = np.vstack([ply_data['vertex'][axis] for axis in ['x', 'y', 'z']]).T
    print("Loaded positions (first 5):", particle_positions[:5]) 

    particle_positions = np.round(particle_positions, decimals=5)
    elastic_pos = np.round(elastic_pos, decimals=5)

    elastic_pos_set = set(map(tuple, elastic_pos))

    matching_indices = []
    for i, pos in enumerate(particle_positions):
        pos_tuple = tuple(pos)
        if pos_tuple in elastic_pos_set:

            elastic_index = np.where((elastic_pos == pos).all(axis=1))[0]
            if elastic_index.size > 0:
                matching_indices.append(elastic_index[0])

    return matching_indices

def create_output_directory(file_path, identifier=None):

    file_name = os.path.splitext(os.path.basename(file_path))[0]

    output_dir = os.path.join(os.getcwd(), file_name + "_output")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if identifier:
        output_dir = os.path.join(output_dir, identifier)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    return output_dir

def write_ply(path, frame_num, type,dim, num, pos, phase_num=1, volume_frac=None,saturated=None,w_text=False):
    if dim == 3:
        list_pos = []
        for i in range(num):
            pos_tmp = [pos[i, 0], pos[i, 1], pos[i, 2]]
            for j in range(phase_num):
                if type=="fluid":
                    if phase_num==1:
                        pass
                    else:
                        pos_tmp.append(volume_frac[i, j])
                if type=="solid":
                    pos_tmp.append(saturated[i][j])
            list_pos.append(tuple(pos_tmp))
    elif dim == 2:
        list_pos = [(pos[i, 0], pos[i, 1], 0) for i in range(num)]
    else:
        print('write_ply(): dim exceeds default values')
        return
    data_type = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
    for k in range(phase_num):
        if type=="fluid":
            if phase_num==1:
                pass
            else:
                data_type.append(('f'+str(k+1),'f4'))
        if type=="solid":
            data_type.append(('saturated'+str(k+1),'i4'))
    np_pos = np.array(list_pos, dtype=data_type)
    el_pos = PlyElement.describe(np_pos, 'vertex')
    PlyData([el_pos],text=w_text).write(str(path) + '_' + str(frame_num) + '.ply')

def write_ply_test_fluid(path, frame_num, type,dim, num, pos,alpha_sum,fluid_alpha,fluid_beta, phase_num=1,volume_frac=None,saturated=None,w_text=False):
    if dim == 3:
        list_pos = []
        for i in range(num):
            pos_tmp = [pos[i, 0], pos[i, 1], pos[i, 2]]
            pos_tmp.append(alpha_sum[i])
            for j in range(phase_num):
                if type=="fluid":
                    if phase_num==1:
                        pass
                    else:
                        pos_tmp.append(volume_frac[i, j])
                        pos_tmp.append(fluid_alpha[i][j])
                        pos_tmp.append(fluid_beta[i][j])
                if type=="solid":
                    pos_tmp.append(saturated[i][j])
            list_pos.append(tuple(pos_tmp))
    elif dim == 2:
        list_pos = [(pos[i, 0], pos[i, 1], 0) for i in range(num)]
    else:
        print('write_ply(): dim exceeds default values')
        return
    data_type = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),('a', 'f4')]
    for k in range(phase_num):
        if type=="fluid":
            if phase_num==1:
                pass
            else:
                data_type.append(('f'+str(k+1),'f4'))
                data_type.append(('fluid_alpha'+str(k+1),'f4'))
                data_type.append(('fluid_beta'+str(k+1),'f4'))
        if type=="solid":
            data_type.append(('saturated'+str(k+1),'i4'))
    np_pos = np.array(list_pos, dtype=data_type)
    el_pos = PlyElement.describe(np_pos, 'vertex')
    PlyData([el_pos],text=w_text).write(str(path) + '_' + str(frame_num) + '.ply')

def write_ply_test_solid(path, frame_num, type,dim, num, pos, solid_beta,phase_num=1, volume_frac=None,saturated=None,w_text=False):
    if dim == 3:
        list_pos = []
        for i in range(num):
            pos_tmp = [pos[i, 0], pos[i, 1], pos[i, 2]]
            for j in range(phase_num):
                if type=="fluid":
                    if phase_num==1:
                        pass
                    else:
                        pos_tmp.append(volume_frac[i, j])                        
                if type=="solid":
                    pos_tmp.append(saturated[i][j])
                    pos_tmp.append(solid_beta[i][j])
            list_pos.append(tuple(pos_tmp))
    elif dim == 2:
        list_pos = [(pos[i, 0], pos[i, 1], 0) for i in range(num)]
    else:
        print('write_ply(): dim exceeds default values')
        return
    data_type = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
    for k in range(phase_num):
        if type=="fluid":
            if phase_num==1:
                pass
            else:
                data_type.append(('f'+str(k+1),'f4'))
        if type=="solid":
            data_type.append(('saturated'+str(k+1),'i4'))
            data_type.append(('solid_beta'+str(k+1),'i4'))
    np_pos = np.array(list_pos, dtype=data_type)
    el_pos = PlyElement.describe(np_pos, 'vertex')
    PlyData([el_pos],text=w_text).write(str(path) + '_' + str(frame_num) + '.ply')

def write_ply_fracture(path, frame_num, dim, num, pos, phase_num,link_num, solid_beta=None):
    if dim == 3:
        list_pos = []
        for i in range(num):
            pos_tmp = [pos[i, 0], pos[i, 1], pos[i, 2]]            
            for j in range(phase_num):                
                pos_tmp.append(solid_beta[i][j])        
            pos_tmp.append(link_num[i])
            list_pos.append(tuple(pos_tmp))
    elif dim == 2:
        list_pos = [(pos[i, 0], pos[i, 1], 0) for i in range(num)]
    else:
        print('write_ply(): dim exceeds default values')
        return
    data_type = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]     
    for k in range(phase_num):        
        data_type.append(('solid_beta'+str(k+1),'f4'))
    data_type.append(('link_num','i4'))
    np_pos = np.array(list_pos, dtype=data_type)
    el_pos = PlyElement.describe(np_pos, 'vertex')
    PlyData([el_pos]).write(str(path) + '_' + str(frame_num) + '.ply')

def read_ply_colors_to_normalized_array(ply_path):

    colors = []
    
    with open(ply_path, 'r') as f:

        line = f.readline()
        while not line.startswith('end_header'):
            line = f.readline()

        for line in f:
            if line.strip() == '':
                continue

            parts = line.split()
            if len(parts) < 6:
                continue

            r, g, b = map(int, parts[3:6])

            colors.append(r / 255.0)
    
    return np.array(colors)

def log_frame_time(log_path, frame_id, frame_time):

    with open(log_path, 'a') as f:
        f.write(f"Frame {frame_id:04d}: FrameTime={frame_time:.6f} s\n")

def save_string_to_notice(directory, content):

    try:

        file_path = os.path.join(directory, "notice.txt")

        with open(file_path, 'w', encoding='utf-8') as file:
            file.write(content)
        
        return file_path
    
    except Exception as e:
        print(f"fail to save file: {e}")
        return None