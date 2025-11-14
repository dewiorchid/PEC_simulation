import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from scenes.scene_import import *
from ply_util import *

''' TAICHI SETTINGS '''
ti.init(arch=ti.cuda,device_memory_fraction=0.9)

# --- set for running ---
run_ply=False
run_time_count=False
show_gui=True

if run_ply or run_time_count:
    file_path = __file__ 
    identifier = None
    output_dir = create_output_directory(file_path, identifier)

''' GLOBAL SETTINGS SIMULATION '''
part_size                   = 0.08            # Unit: m
max_time_step               = part_size/50    # Unit: s
sim_time_limit              = 20.0            # Unit: s
kinematic_viscosity_fluid   = 1e-3           # Unit: Pa s^-1
gravity_acc                 = -9.8            # Unit: m s^-2
phase_num                   = 3
fps                         = 60
sim_dimension               = 3
Cf                          = 0.5 
Cd                          = 0 
dpi                         = 200

# --- poro parm ---
absorption_constant         = tsph.vec3f(0, 0.5,0)
porosity                    = 0.5
rest_pore_pressure          = 1000
permeability                = tsph.vec3f(0,0.5,0)
capillary                   = 0.5
pore_parm                   = 1e-1
fluid_hide                  = tsph.vec3f(1,1,1)
stay_ratio                  = tsph.vec3f(2e-2,2e-2,2e-2)
change_time= 2
change_flag=0

run_time                    = 0.0


''' INIT SIMULATION WORLD '''
world = tsph.World(dim=sim_dimension, lb=-8, rt=8)
world.setPartSize(part_size) 
world.setDt(max_time_step) 
world.set_multiphase(phase_num,[tsph.vec3f(102/255,149/255,250/255),tsph.vec3f(211/255,142/255,141/255),tsph.vec3f(151/255,208/255,144/255)],[500,1000,2000]) 
world.setGravityMagnitude(gravity_acc)


''' DATA SETTINGS FOR FLUID PARTICLE '''
fluid_cube_data = load_particle_data(part_size, "float_single_water",tsph.vec3f(0,0,0))
elastic_cube_data=load_particle_data(part_size, "float_single_duck")
boundary_box_data=load_particle_data(part_size, "float_single_bound")

bound_part_num = boundary_box_data.num
elastic_part_num=elastic_cube_data.num


fluid_part_num = fluid_cube_data.num

print("elastic_part_num",elastic_part_num)
print("bound_part_num",bound_part_num)
print("fluid_part_num",fluid_part_num)
print("sum particle num:",elastic_part_num+bound_part_num+fluid_part_num)


fluid_part = tsph.Particle(part_num=fluid_part_num, part_size=world.g_part_size, is_dynamic=True)
world.attachPartObj(fluid_part)
fluid_part.instantiate_from_template(part_template,type=1)
fluid_part.open_stack(fluid_cube_data.num) # open the stack to feed data
fluid_part.fill_open_stack_with_nparr(fluid_part.pos, fluid_cube_data.pos)  # feed the position data
fluid_part.fill_open_stack_with_val(fluid_part.size, fluid_part.getPartSize()) # feed the particle size
fluid_part.fill_open_stack_with_val(fluid_part.volume, fluid_part.getPartSize()**world.g_dim[None]) # feed the particle volume
val_frac = ti.field(dtype=ti.f32, shape=phase_num) # create a field to store the volume fraction
val_frac[0], val_frac[1], val_frac[2] = 0.0,0.0,1.0 # set up the volume fraction
fluid_part.fill_open_stack_with_vals(fluid_part.phase.val_frac, val_frac) # feed the volume fraction
fluid_part.close_stack() # close the stack

elastic_part = tsph.Particle(part_num=elastic_part_num,part_size=world.g_part_size, is_dynamic=True)
world.attachPartObj(elastic_part)
elastic_part.instantiate_from_template(part_template,type=2)
elastic_part.open_stack(elastic_part_num) # open the stack to feed data
elastic_part.fill_open_stack_with_nparr(elastic_part.pos, elastic_cube_data.pos) # feed the position data
elastic_part.fill_open_stack_with_val(elastic_part.size, elastic_part.getPartSize()) # feed the particle size
elastic_part.fill_open_stack_with_val(elastic_part.volume, elastic_part.getPartSize()**world.getDim()) # feed the particle volume
elastic_part.fill_open_stack_with_val(elastic_part.mass, 700*elastic_part.getPartSize()**world.getDim())
elastic_part.fill_open_stack_with_val(elastic_part.rest_density,700)
elastic_part.fill_open_stack_with_val(elastic_part.k_vis,1e-1)

absorption_constant_init = ti.field(dtype=ti.f32, shape=phase_num)
permeability_init = ti.field(dtype=ti.f32, shape=phase_num)
stay_ratio_init = ti.field(dtype=ti.f32, shape=phase_num)

for i in range(phase_num):
    absorption_constant_init[i] = absorption_constant[i]
    permeability_init[i] = permeability[i]
    stay_ratio_init[i] = stay_ratio[i]

elastic_part.fill_open_stack_with_vals_vec(elastic_part.porous_multi_solid.absorption_constant, absorption_constant_init)
elastic_part.fill_open_stack_with_vals_vec(elastic_part.porous_multi_solid.permeability, permeability_init)
elastic_part.fill_open_stack_with_vals_vec(elastic_part.porous_multi_solid.stay_ratio, stay_ratio_init)
elastic_part.close_stack()

bound_part = tsph.Particle(part_num=bound_part_num, part_size=world.g_part_size, is_dynamic=False)
world.attachPartObj(bound_part)
bound_part.instantiate_from_template(part_template)
bound_part.open_stack(bound_part_num)
bound_part.fill_open_stack_with_nparr(bound_part.pos, boundary_box_data.pos)
bound_part.fill_open_stack_with_val(bound_part.size, bound_part.getPartSize())
bound_part.fill_open_stack_with_val(bound_part.volume, bound_part.getPartSize()**world.getDim())
bound_part.fill_open_stack_with_val(bound_part.mass, 1000*bound_part.getPartSize()**world.getDim())
bound_part.fill_open_stack_with_val(bound_part.rest_density, 1000)
bound_part.fill_open_stack_with_val(bound_part.k_vis,1e-3)
bound_part.close_stack()

'''INIT NEIGHBOR SEARCH OBJECTS'''
neighb_list=[fluid_part, elastic_part, bound_part]
fluid_part.add_module_neighb_search(neighb_list)
bound_part.add_module_neighb_search(neighb_list)
elastic_part.add_module_neighb_search(neighb_list)

'''INIT SOLVER OBJECTS'''
fluid_part.add_solver_adv()
fluid_part.add_solver_sph()
fluid_part.add_solver_df(div_free_threshold=1e-4, incomp_warm_start=False, div_warm_start=True, incompressible_threshold=1e-3)
fluid_part.add_solver_ism(Cd=Cd, Cf=Cf, k_vis_inter=kinematic_viscosity_fluid, k_vis_inner=kinematic_viscosity_fluid)
fluid_part.add_solver_porous(elastic_part, absorption_constant, porosity, rest_pore_pressure, permeability, capillary, pore_parm,kinematic_viscosity_fluid,fluid_hide,stay_ratio)

bound_part.add_solver_sph()
bound_part.add_solver_df(div_free_threshold=2e-4)

elastic_part.add_solver_adv()
elastic_part.add_solver_sph()
elastic_part.add_solver_df(div_free_threshold=1e-4, incomp_warm_start=False, div_warm_start=True, incompressible_threshold=1e-3)
elastic_part.add_solver_plastic(isFracture=False,psi=1e17,lame_lambda=2e5,lame_mu=2e5,s_max=0.12,alpha=0)


world.init_modules()

''' DATA PREPERATIONs '''
def prep():
    world.neighb_search() # perform the neighbor search
    fluid_part.m_solver_ism.update_rest_density_and_mass()
    fluid_part.m_solver_ism.update_color() # update the color
    fluid_part.m_solver_ism.recover_phase_vel_from_mixture() # recover the phase velocity from the mixture 
    elastic_part.m_solver_plastic.init()
    fluid_part.m_solver_porous.init()

''' SIMULATION LOOPS '''
def loop():
    global run_time
    run_time += world.g_dt[None]

    global change_time
    global change_flag


    ''' update color based on the volume fraction '''
    
    fluid_part.m_solver_ism.update_color()

    world.neighb_search()

    world.clear_acc()

    fluid_part.m_solver_ism.clear_phase_acc()
    fluid_part.m_solver_ism.add_phase_acc_gravity()
    fluid_part.get_module_neighbSearch().loop_neighb(fluid_part, fluid_part.m_solver_ism.inloop_add_phase_acc_vis)
    fluid_part.get_module_neighbSearch().loop_neighb(bound_part, fluid_part.getSolverAdv().inloop_accumulate_vis_acc)
    fluid_part.m_solver_ism.acc_2_phase_acc()

    if run_time>=change_time and change_flag==0:
        elastic_part.getSolverAdv().set_array_all(elastic_part.porous_multi_solid.absorption_constant, tsph.vec3f(0, 0.5,3))
        elastic_part.getSolverAdv().set_array_all(elastic_part.porous_multi_solid.permeability, tsph.vec3f(0, 0.5,3))
        fluid_part.m_solver_porous.compute_outer_pore_pressure()
        change_flag=1

    fluid_part.m_solver_porous.step()


    fluid_part.m_solver_ism.phase_acc_2_phase_vel() 
    fluid_part.m_solver_ism.update_vel_from_phase_vel()

    elastic_part.m_solver_plastic.step()
    elastic_part.m_solver_plastic.update_acc_from_force()  

    elastic_part.get_module_neighbSearch().loop_neighb(elastic_part, elastic_part.getSolverAdv().inloop_accumulate_vis_acc)
    elastic_part.get_module_neighbSearch().loop_neighb(bound_part, elastic_part.getSolverAdv().inloop_accumulate_vis_acc)
    
    elastic_part.getSolverAdv().add_acc_gravity()      
    elastic_part.getSolverAdv().acc2vel()


    fluid_part.m_solver_porous.change_fluid_volume()
    world.step_sph_compute_compression_ratio_exclude()
    world.step_df_compute_beta_exclude()
    world.step_vfsph_incomp_volume0(update_vel=False)
    fluid_part.m_solver_porous.recover_fluid_volume()

    fluid_part.m_solver_df.get_acc_pressure()
    fluid_part.m_solver_ism.clear_phase_acc()
    fluid_part.m_solver_ism.ditribute_acc_pressure_2_phase()
    fluid_part.m_solver_ism.phase_acc_2_phase_vel()
    fluid_part.m_solver_ism.update_vel_from_phase_vel()

    elastic_part.m_solver_df.update_vel(elastic_part.vel)

    world.enhance_fluid_boundary_coupling_start(obj_exclude=elastic_part)
    world.step_sph_compute_compression_ratio_exclude()
    world.step_df_compute_beta_exclude()    
    world.step_vfsph_incomp_volume0(update_vel=False)
    world.enhance_fluid_boundary_coupling_end(obj_exclude=elastic_part)  

    fluid_part.m_solver_df.get_acc_pressure()
    fluid_part.m_solver_ism.clear_phase_acc()
    fluid_part.m_solver_ism.ditribute_acc_pressure_2_phase()
    fluid_part.m_solver_ism.phase_acc_2_phase_vel()
    fluid_part.m_solver_ism.update_vel_from_phase_vel()

    elastic_part.m_solver_adv.air_drag(1e-2)

    world.update_pos_from_vel()
    
    fluid_part.m_solver_ism.update_val_frac()
    fluid_part.m_solver_ism.update_vel_from_phase_vel()

def run_simulation(loop, run_ply=False, run_time_count=False, show_gui=True):
    # Simulation parameters
    inv_fps = 1 / fps  # Time interval per frame
    sim_time = 0       # Current simulation time
    next_output_time = 0  # Next output target time
    loop_count = 0
    timer = 0
    frame_time=0
    log_path = output_dir + "/timing_log.txt" if run_time_count else None

    # Initialize GUI if enabled
    gui = None
    if show_gui:
        gui = tsph.Gui3d()
        gui.op_system_run = True

    # Main simulation loop
    while (show_gui and gui.window.running) or (not show_gui and sim_time < sim_time_limit):
        # Measure loop() time only
        loop_start_time = time.perf_counter()
        loop()
        loop_end_time = time.perf_counter()
        frame_time += loop_end_time - loop_start_time  # Only loop() execution time

        loop_count += 1
        sim_time += world.g_dt[None]  # Accumulate time step

        # Handle frame output (writing files and/or timing)
        if sim_time >= next_output_time:
            timer += 1

            # Write PLY files if enabled (outside of loop time measurement)
            if run_ply:
                write_ply(path=output_dir+'/fluid', 
                          frame_num=timer, 
                          type="fluid",
                          dim=world.g_dim[None], 
                          num=fluid_part.m_part_num[None], 
                          pos=fluid_part.pos.to_numpy())
                write_ply(path=output_dir+'/solid', 
                          frame_num=timer, 
                          type="solid",
                          dim=world.g_dim[None], 
                          num=elastic_part.m_part_num[None], 
                          pos=elastic_part.pos.to_numpy(), 
                          phase_num=phase_num, 
                          saturated=elastic_part.porous_multi_solid.saturated.to_numpy())

            # Log loop time if enabled
            if run_time_count:
                log_frame_time(log_path, timer, frame_time)
                frame_time*=0

            # Update next output time
            next_output_time += inv_fps

        # Handle GUI rendering if enabled
        if show_gui and gui.op_system_run:
            gui.monitor_listen()
            if gui.op_refresh_window:
                gui.scene_setup()
                if gui.show_fluid:
                    gui.scene_add_parts_colorful(obj_pos=fluid_part.pos, obj_color=fluid_part.rgb, index_count=fluid_part.getStackTop(), size=world.getPartSize()/2)
                if gui.show_solid:    
                    gui.scene_add_parts_colorful(obj_pos=elastic_part.pos, obj_color=elastic_part.rgb, index_count=elastic_part.getStackTop(), size=world.getPartSize()/2)
                if gui.show_bound:    
                    gui.scene_add_parts(obj_pos=bound_part.pos, obj_color=(0.86,0.86,0.86), index_count=bound_part.getStackTop(), size=world.getPartSize()/12)
                gui.canvas.scene(gui.scene)  # Render the scene
                if gui.op_sim_time:
                    print("sim_time: ", sim_time)
                    print("loop_count: ", loop_count)
                    gui.op_sim_time = False
                gui.window.show()

        # Check termination condition for non-GUI mode
        if not show_gui and sim_time > sim_time_limit:
            break

''' RUN THE SIMULATION '''
prep()
run_simulation(loop, run_ply, run_time_count, show_gui)

