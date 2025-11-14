import taichi as ti
from taichi.lang.matrix import Vector
from .sph_funcs import *
from .Solver_sph import SPH_solver
from ..basic_op.type import *
from ..basic_obj.Obj_Particle import Particle


@ti.data_oriented
class Porous_multi_solver(SPH_solver):
    def __init__(self, fluid_part: Particle, elastic_part, absorption_constant, porosity, rest_pore_pressure, permeability, capillary, pore_parm,kinematic_viscosity_fluid,fluid_hide,is_elastic,stay_ratio,is_ren,world):        
        super().__init__(fluid_part)
        self.world = world
        self.solid = elastic_part
        self.fluid = fluid_part
        self.is_elastic=is_elastic
        self.absorption_constant = vecx_f(world.g_phase_num[None])
        self.absorption_constant[None] = absorption_constant
        self.porosity = porosity
        self.rest_pore_pressure = rest_pore_pressure
        self.permeability = vecx_f(world.g_phase_num[None])
        self.permeability[None] = permeability
        self.capillary = capillary
        self.pore_parm = pore_parm
        self.kinematic_viscosity_fluid=kinematic_viscosity_fluid    
        self.capillary_ratio = 2e-2
        self.stay_ratio=vecx_f(world.g_phase_num[None])
        self.stay_ratio[None] = stay_ratio
        self.fluid_hide=ti.Vector.field(world.g_phase_num[None], ti.f32, ())
        self.fluid_hide[None]=fluid_hide
        self.is_ren=is_ren
    

    def init(self):
        self.set_alpha_and_beta()
        self.clear_attr(self.fluid.porous_multi_fluid.outer_pore_pressure,self.fluid)
        self.compute_outer_pore_pressure()


    def step(self):
        if self.is_ren==False:
            self.reset_alpha_and_beta()    
        else:
            self.reset_alpha_and_beta_compare()            
        self.clear_attrs()
        self.compute_outer_pore_pressure()
        self.fluid.get_module_neighbSearch().loop_neighb(self.solid, self.inloop_compute_Nf)
        self.loop_neighb_solid_attr_to_fluid(self.solid)
        self.solid.get_module_neighbSearch().loop_neighb(self.fluid, self.inloop_compute_solid_beta)
        self.solid.get_module_neighbSearch().loop_neighb(self.fluid, self.inloop_compute_Nf_solid)
        self.sign_saturated_solid()
        self.compute_solid_pore_pressure()
        self.fluid.get_module_neighbSearch().loop_neighb(self.solid, self.inloop_compute_Darcy_flux)
        self.fluid.get_module_neighbSearch().loop_neighb(self.solid, self.inloop_compute_grad_Darcy_flux)
        self.compute_virtual_fraction_change()
        self.fluid.get_module_neighbSearch().loop_neighb(self.solid, self.inloop_compute_capillary_force)
        self.fluid.get_module_neighbSearch().loop_neighb(self.solid, self.inloop_compute_solid_vel_to_fluid)
        self.compute_acc_pore()
        


    @ti.kernel
    def clear_attr(self,attr:ti.template(),obj:ti.template()):
        for part_id in range(obj.tiGetStackTop()):            
            attr[part_id] *= 0  


    def clear_attrs(self):        
        self.clear_attr(self.fluid.porous_multi_fluid.Nf,self.fluid)
        self.clear_attr(self.solid.porous_multi_solid.Nf_multi,self.solid)
        self.clear_attr(self.solid.porous_multi_solid.solid_beta,self.solid)  
        self.clear_attr(self.solid.porous_multi_solid.solid_pore_pressure,self.solid)  
        self.clear_attr(self.fluid.porous_multi_fluid.Darcy_flux,self.fluid)
        self.clear_attr(self.fluid.porous_multi_fluid.grad_Darcy_flux,self.fluid)
        self.clear_attr(self.fluid.porous_multi_fluid.solid_vel,self.fluid)   
                
                
    @ti.kernel
    def compute_outer_pore_pressure(self):
        for part_id in range(self.fluid.tiGetStackTop()):
            for k in range(self.world.g_phase_num[None]):
                self.fluid.porous_multi_fluid.outer_pore_pressure[part_id][k] = self.rest_pore_pressure * \
                    self.porosity * self.fluid.porous_multi_fluid.absorption_constant[part_id][k]
                

    @ti.func
    def inloop_compute_Nf(self, part_id: ti.i32, neighb_part_id: ti.i32, neighb_part_shift: ti.i32, neighb_pool:ti.template(),neighb_obj:ti.template()):
        cached_dist = neighb_pool.tiGet_cachedDist(neighb_part_shift)
        cached_W = neighb_pool.tiGet_cachedW(neighb_part_shift)
        if bigger_than_zero(cached_dist): 
            self.fluid.porous_multi_fluid.Nf[part_id] += cached_W            


    @ti.func
    def inloop_compute_Nf_solid(self, part_id: ti.i32, neighb_part_id: ti.i32, neighb_part_shift: ti.i32, neighb_pool:ti.template(),neighb_obj:ti.template()):
        cached_dist = neighb_pool.tiGet_cachedDist(neighb_part_shift)
        cached_W = neighb_pool.tiGet_cachedW(neighb_part_shift)
        if bigger_than_zero(cached_dist): 
            for k in range(self.world.g_phase_num[None]):    
                self.solid.porous_multi_solid.Nf_multi[part_id][k]+=cached_W*self.fluid.phase.val_frac[neighb_part_id, k]
       
    @ti.func
    def inloop_compute_solid_beta(self, part_id: ti.i32, neighb_part_id: ti.i32, neighb_part_shift: ti.i32, neighb_pool:ti.template(),neighb_obj:ti.template()):
        cached_dist = neighb_pool.tiGet_cachedDist(neighb_part_shift)
        cached_W = neighb_pool.tiGet_cachedW(neighb_part_shift)
        if bigger_than_zero(cached_dist): 
            if bigger_than_zero(self.fluid.porous_multi_fluid.Nf[neighb_part_id]):       
                for k in range(self.world.g_phase_num[None]):                             
                    tmp1 = self.fluid.porous_multi_fluid.fluid_beta[neighb_part_id][k] * \
                                        self.fluid.mass[neighb_part_id]                    
                    tmp2 = cached_W
                    tmp3 = self.world.g_phase_rest_density[None][k] / (
                        self.fluid.rest_density[neighb_part_id] * self.fluid.porous_multi_fluid.Nf[neighb_part_id])
                    self.solid.porous_multi_solid.solid_beta[part_id][k] += tmp1 * tmp2 * tmp3/(self.solid.volume[part_id]*self.world.g_phase_rest_density[None][k])
                    

    @ti.kernel
    def sign_saturated_solid(self):
        for part_id in range(self.solid.tiGetStackTop()):                             
            for k in range(self.world.g_phase_num[None]):    
                if self.solid.porous_multi_solid.saturated[part_id][k]==0:
                    if self.solid.porous_multi_solid.Nf_multi[part_id][k]>1:
                        self.solid.porous_multi_solid.saturated[part_id][k]=1   

                               

    @ti.kernel
    def compute_solid_pore_pressure(self):
        for part_id in range(self.solid.tiGetStackTop()):
            volumetriStrain=0.0
            parm=0.0
            if self.is_elastic==True:
                # volumetriStrain = self.solid.sph_elastic.eps[part_id].trace()
                parm=1e5
            else:
                # volumetriStrain = self.solid.peridynamics.dilatation[part_id]
                parm=1e4
            sum_solid_beta = 0.0
            for k in range(self.world.g_phase_num[None]):
                sum_solid_beta += self.solid.porous_multi_solid.solid_beta[part_id][k]

            self.solid.porous_multi_solid.solid_pore_pressure[part_id] = self.rest_pore_pressure * \
            sum_solid_beta - parm * volumetriStrain
                       

    @ti.func
    def inloop_compute_Darcy_flux(self, part_id: ti.i32, neighb_part_id: ti.i32, neighb_part_shift: ti.i32, neighb_pool:ti.template(),neighb_obj:ti.template()):
        cached_dist = neighb_pool.tiGet_cachedDist(neighb_part_shift)
        cached_grad_W = neighb_pool.tiGet_cachedGradW(neighb_part_shift)
        if bigger_than_zero(cached_dist):
            grad_W_vec = cached_grad_W
            tmp21 = self.solid.mass[neighb_part_id] /  self.solid.rest_density[neighb_part_id]
            for k in range(self.world.g_phase_num[None]):
                tmp1 = self.capillary * self.fluid.porous_multi_fluid.permeability[part_id][k]
                tmp22 = self.fluid.porous_multi_fluid.fluid_alpha[part_id][k] +  self.solid.porous_multi_solid.solid_beta[neighb_part_id][k]
                tmp3 = (self.fluid.porous_multi_fluid.outer_pore_pressure[part_id][k] - self.solid.porous_multi_solid.solid_pore_pressure[
                    neighb_part_id]) * grad_W_vec / self.kinematic_viscosity_fluid   
                tmp_res=   tmp1 * tmp21 * tmp22 * tmp3
                for dim_num in range(self.world.g_dim[None]):
                    self.fluid.porous_multi_fluid.Darcy_flux[part_id][k,dim_num] += tmp_res[dim_num]


    @ti.func
    def inloop_compute_grad_Darcy_flux(self, part_id: ti.i32, neighb_part_id: ti.i32, neighb_part_shift: ti.i32, neighb_pool:ti.template(),neighb_obj:ti.template()):
        cached_dist = neighb_pool.tiGet_cachedDist(neighb_part_shift)
        cached_grad_W = neighb_pool.tiGet_cachedGradW(neighb_part_shift)
        if bigger_than_zero(cached_dist):
            grad_W_vec = cached_grad_W
            tmp1 = self.solid.mass[neighb_part_id] /self.solid.rest_density[neighb_part_id]            
            for k in range(self.world.g_phase_num[None]):
                tmp2 =0.0
                for dim_num in range(self.world.g_dim[None]):
                    tmp2 += self.fluid.porous_multi_fluid.Darcy_flux[part_id][k,dim_num]*grad_W_vec[dim_num]
                self.fluid.porous_multi_fluid.grad_Darcy_flux[part_id][k] += tmp1 * tmp2 

    @ti.func
    def inloop_compute_capillary_force(self, part_id: ti.i32, neighb_part_id: ti.i32, neighb_part_shift: ti.i32, neighb_pool:ti.template(),neighb_obj:ti.template()):
        cached_dist = neighb_pool.tiGet_cachedDist(neighb_part_shift)
        cached_grad_W = neighb_pool.tiGet_cachedGradW(neighb_part_shift)
        if bigger_than_zero(cached_dist):
            grad_W_vec = cached_grad_W
            for k in range(self.world.g_phase_num[None]):
                self.fluid.phase.acc[part_id, k]+=self.capillary_ratio * self.fluid.porous_multi_fluid.fluid_beta[part_id][k] * self.solid.mass[neighb_part_id] * grad_W_vec                

             
    @ti.kernel
    def compute_virtual_fraction_change(self):
        for part_id in range(self.fluid.tiGetStackTop()):
            sum = 0.0  
            for k in range(self.world.g_phase_num[None]):
                self.fluid.porous_multi_fluid.grad_Darcy_flux[part_id][k] *= self.dt[None]*1e-5* self.fluid.tiGetPartSize()
                
                if self.fluid.porous_multi_fluid.grad_Darcy_flux[part_id][k] > 0:
                    if self.fluid.porous_multi_fluid.fluid_alpha[part_id][k] - self.fluid.porous_multi_fluid.grad_Darcy_flux[part_id][k] < 0.001:
                        self.fluid.porous_multi_fluid.grad_Darcy_flux[part_id][k] = self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]
                else:                              
                    if self.fluid.porous_multi_fluid.fluid_beta[part_id][k] + self.fluid.porous_multi_fluid.grad_Darcy_flux[part_id][k] < 0.001:
                        self.fluid.porous_multi_fluid.grad_Darcy_flux[part_id][k] = -self.fluid.porous_multi_fluid.fluid_beta[part_id][k]
                self.fluid.porous_multi_fluid.fluid_alpha[part_id][k] -= self.fluid.porous_multi_fluid.grad_Darcy_flux[part_id][k]
                self.fluid.porous_multi_fluid.fluid_beta[part_id][k] += self.fluid.porous_multi_fluid.grad_Darcy_flux[part_id][k]
                sum += self.fluid.porous_multi_fluid.fluid_alpha[part_id][k] + self.fluid.porous_multi_fluid.fluid_beta[part_id][k]
            # print('sum==============',sum)
            self.fluid.porous_multi_fluid.fluid_alpha[part_id] /= sum
            self.fluid.porous_multi_fluid.fluid_beta[part_id] /= sum
            for k in range(self.world.g_phase_num[None]):
                self.fluid.porous_multi_fluid.volume_frac_temp[part_id][k]= self.fluid.phase.val_frac[part_id, k]

    @ti.kernel
    def reset_alpha_and_beta(self):
        for part_id in range(self.fluid.tiGetStackTop()):
            self.fluid.porous_multi_fluid.alpha_last[part_id] =self.fluid.porous_multi_fluid.alpha_sum[part_id]
            self.fluid.porous_multi_fluid.alpha_sum[part_id] *= 0
            if self.fluid.porous_multi_fluid.Nf[part_id] < 1e-6:
                for k in range(self.world.g_phase_num[None]):
                    self.fluid.porous_multi_fluid.fluid_alpha[part_id][k] = self.fluid.phase.val_frac[part_id,k]
                self.fluid.porous_multi_fluid.fluid_beta[part_id] *= 0
            else:                    
                for k in range(self.world.g_phase_num[None]):
                    if self.fluid.porous_multi_fluid.volume_frac_temp[part_id][k]<1e-6:
                        self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]*=0
                        self.fluid.porous_multi_fluid.fluid_beta[part_id][k]*=0
                    else:
                        self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]/=self.fluid.porous_multi_fluid.volume_frac_temp[part_id][k]
                        self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]*=self.fluid.phase.val_frac[part_id, k]
                        self.fluid.porous_multi_fluid.fluid_beta[part_id][k]=self.fluid.phase.val_frac[part_id, k]-self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]                        
            for k in range(self.world.g_phase_num[None]):
                self.fluid.porous_multi_fluid.alpha_sum[part_id] += self.fluid_hide[None][k]*self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]/(self.fluid.porous_multi_fluid.permeability[part_id][k]+1)

    @ti.kernel
    def reset_alpha_and_beta_compare(self):
        for part_id in range(self.fluid.tiGetStackTop()):
            self.fluid.porous_multi_fluid.alpha_sum[part_id] *= 0              
            for k in range(self.world.g_phase_num[None]):
                if self.fluid.porous_multi_fluid.volume_frac_temp[part_id][k]==0:
                    self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]*=0
                    self.fluid.porous_multi_fluid.fluid_beta[part_id][k]*=0
                else:
                    self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]/=self.fluid.porous_multi_fluid.volume_frac_temp[part_id][k]
                    self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]*=self.fluid.phase.val_frac[part_id, k]
                    self.fluid.porous_multi_fluid.fluid_beta[part_id][k]=self.fluid.phase.val_frac[part_id, k]-self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]                        
            for k in range(self.world.g_phase_num[None]):
                self.fluid.porous_multi_fluid.alpha_sum[part_id] += self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]

    @ti.kernel      
    def set_alpha_and_beta(self):
        for part_id in range(self.fluid.tiGetStackTop()):
                for k in range(self.world.g_phase_num[None]):
                    self.fluid.porous_multi_fluid.fluid_alpha[part_id][k] = self.fluid.phase.val_frac[part_id, k]*self.fluid_hide[None][k]
                    self.fluid.porous_multi_fluid.fluid_beta[part_id][k] = self.fluid.phase.val_frac[part_id, k]-self.fluid.porous_multi_fluid.fluid_alpha[part_id][k]
                    self.fluid.porous_multi_fluid.volume_frac_temp[part_id][k]= self.fluid.phase.val_frac[part_id, k]
    
    @ti.kernel   
    def change_fluid_volume(self):
        for pid in range(self.fluid.tiGetStackTop()):
            self.fluid.volume[pid] *= self.fluid.porous_multi_fluid.alpha_sum[pid]


    @ti.kernel   
    def delete_internal_particle(self):
        for pid in range(self.fluid.tiGetStackTop()):
            if self.fluid.porous_multi_fluid.alpha_sum[pid]<0.5 and self.fluid.phase.val_frac[pid, 2]>0.9:
                self.fluid.phase.val_frac[pid, 0]=1.0
                self.fluid.phase.val_frac[pid, 2]*=0


    @ti.kernel   
    def recover_fluid_volume(self):
        for pid in range(self.fluid.tiGetStackTop()):
            self.fluid.volume[pid] =  self.fluid.m_part_size[None]**self.world.g_dim[None]
            
            
    @ti.kernel   
    def compute_acc_pore(self):
        for pid in range(self.fluid.tiGetStackTop()):
            ρ_βm = 0.0
            sum_beta = 0.0
            for k in range(self.world.g_phase_num[None]):
                sum_beta += self.fluid.porous_multi_fluid.fluid_beta[pid][k]
            if sum_beta > 0:
                for k in range(self.world.g_phase_num[None]):
                    ρ_βm += self.fluid.porous_multi_fluid.fluid_beta[pid][k] * \
                        self.world.g_phase_rest_density[None][k] / sum_beta
            for k in range(self.world.g_phase_num[None]):
                tmp1 =self.fluid.porous_multi_fluid.fluid_beta[pid][k] / \
                    (self.fluid.rest_density[pid] * self.dt[None])
                tmp22=vec3f(0,0,0)
                if self.fluid.porous_multi_fluid.stay_ratio[pid][k]<0:
                    tmp22 = ρ_βm *self.world.g_gravity[None]
                else:
                    tmp22 = ρ_βm *(self.fluid.vel[pid]-self.fluid.porous_multi_fluid.solid_vel[pid])
                tmp2 = - tmp22
                self.fluid.phase.acc[pid, k]+=tmp1 * tmp2*self.fluid.porous_multi_fluid.stay_ratio[pid][k]

    @ti.func
    def inloop_compute_solid_vel_to_fluid(self, part_id: ti.i32, neighb_part_id: ti.i32, neighb_part_shift: ti.i32, neighb_pool:ti.template(),neighb_obj:ti.template()):
        cached_dist = neighb_pool.tiGet_cachedDist(neighb_part_shift)
        cached_W = neighb_pool.tiGet_cachedW(neighb_part_shift)
        if bigger_than_zero(cached_dist):
            self.fluid.porous_multi_fluid.solid_vel[part_id]+=neighb_obj.vel[neighb_part_id]*(cached_W/self.fluid.porous_multi_fluid.Nf[part_id])   


    @ti.kernel
    def statistics_linear_momentum_and_kinetic_energy(self):
        self.fluid.statistics_linear_momentum[None] *= 0
        self.fluid.statistics_kinetic_energy[None] *= 0
        for part_id in range(self.fluid.tiGetStackTop()):            
            self.fluid.statistics_linear_momentum[None] += self.fluid.vel[part_id] * self.fluid.mass[part_id]
            self.fluid.statistics_kinetic_energy[None] += 0.5 * self.fluid.vel[part_id].dot(self.fluid.vel[part_id]) * self.fluid.mass[part_id]
        self.solid.statistics_linear_momentum[None] *= 0
        self.solid.statistics_kinetic_energy[None] *= 0
        sum=0.0
        for part_id in range(self.solid.tiGetStackTop()):
            sum += self.solid.porous_multi_solid.saturated[part_id][2]
        self.solid.statistics_linear_momentum[None] += sum            
        self.solid.statistics_linear_momentum[None]/=self.solid.tiGetStackTop()
        

    @ti.func
    def temp_alpha_change(self,part_id:ti.template(),volume_fraction_temp:ti.template()):
        fluid_alpha=self.fluid.porous_multi_fluid.fluid_alpha[part_id]
        fluid_beta=self.fluid.porous_multi_fluid.fluid_beta[part_id]
        alpha_last =self.fluid.porous_multi_fluid.alpha_sum[part_id]
        alpha_sum=0.0
        for k in range(self.world.g_phase_num[None]):
            if volume_fraction_temp[k]<1e-6:
                fluid_alpha[k]*=0
                fluid_beta[k]*=0
            else:
                fluid_alpha[k]/=self.fluid.porous_multi_fluid.volume_frac_temp[part_id][k]
                fluid_alpha[k]*=volume_fraction_temp[k]
                fluid_beta[k]=volume_fraction_temp[k]-fluid_alpha[k]                        
        for k in range(self.world.g_phase_num[None]):
            alpha_sum += self.fluid_hide[None][k]*fluid_alpha[k]/(self.fluid.porous_multi_fluid.permeability[part_id][k]+1)
        return alpha_sum-alpha_last
        


    @ti.kernel
    def check_mutation(self) -> ti.i32:
        all_peace = 1        
        for part_id in range(self.tiGetObj().tiGetStackTop()):
            volume_fraction_temp=vec4f(0,0,0,0)
            if self.obj.porous_multi_fluid[part_id].flag_sudden_alpha == 0:
                for phase_id in range(self.world.g_phase_num[None]):
                    volume_fraction_temp[phase_id] = self.obj.phase.val_frac[part_id, phase_id] + self.obj.phase.val_frac_out[part_id, phase_id] + self.obj.phase.val_frac_in[part_id, phase_id]
                change=self.temp_alpha_change(part_id,volume_fraction_temp)                
                if change>0.5 and change<0.5:
                    self.obj.porous_multi_fluid[part_id].flag_sudden_alpha = 1
                    all_peace = 0
        return all_peace
    
    @ti.kernel
    def release_mutation(self):
        for part_id in range(self.tiGetObj().tiGetStackTop()):
            self.obj.porous_multi_fluid[part_id].flag_sudden_alpha = 0

    @ti.kernel
    def release_mutated_drift_vel(self):
        for part_id in range(self.tiGetObj().tiGetStackTop()):
            if not self.obj.porous_multi_fluid[part_id].flag_sudden_alpha == 0:
                for phase_id in range(self.world.g_phase_num[None]):
                    self.obj.phase.vel[part_id, phase_id] = self.obj.vel[part_id]

    @ti.kernel
    def change_permeability_and_absorb_parm(self,absorption_constant:ti.template(),permeability:ti.template(),fluid_hide:ti.template()):
        self.absorption_constant[None]=absorption_constant
        self.permeability[None] = permeability
        self.fluid_hide[None]=fluid_hide
        
    @ti.kernel
    def loop_neighb_solid_attr_to_fluid(self, neighb_obj:ti.template()):
        for part_id in range(self.tiGetObj().tiGetStackTop()):
            if bigger_than_zero(self.fluid.porous_multi_fluid.Nf[part_id]):
                self.fluid.porous_multi_fluid.absorption_constant[part_id]*=0
                self.fluid.porous_multi_fluid.permeability[part_id]*=0
                self.fluid.porous_multi_fluid.stay_ratio[part_id]*=0
                neighbPart_num              = self.tiGetObj().tiGet_module_neighbSearch().tiGet_partNeighbObjSize           (part_id, neighb_obj.tiGetId())
                neighbPool_begining_pointer = self.tiGetObj().tiGet_module_neighbSearch().tiGet_partNeighbObjBeginingPointer(part_id, neighb_obj.tiGetId())
                for shift in range(neighbPart_num):
                    neighbPool_pointer = neighbPool_begining_pointer + shift
                    ''' Code for Computation'''
                    neighbPart_id = self.tiGetObj().tiGet_module_neighbSearch().tiGet_neighbPartId(neighbPool_pointer)
                    cached_W = self.tiGetObj().tiGet_module_neighbSearch().tiGet_cachedW(neighbPool_pointer)
                    self.fluid.porous_multi_fluid.absorption_constant[part_id]+=self.solid.porous_multi_solid.absorption_constant[neighbPart_id]*(cached_W/self.fluid.porous_multi_fluid.Nf[part_id])    
                    self.fluid.porous_multi_fluid.permeability[part_id]+=self.solid.porous_multi_solid.permeability[neighbPart_id]*(cached_W/self.fluid.porous_multi_fluid.Nf[part_id])    
                    self.fluid.porous_multi_fluid.stay_ratio[part_id]+=self.solid.porous_multi_solid.stay_ratio[neighbPart_id]*(cached_W/self.fluid.porous_multi_fluid.Nf[part_id])  
                    ''' End of Code for Computation'''

