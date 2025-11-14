import taichi as ti
import math
from .sph_funcs import *
from .Solver_sph import SPH_solver
from ..basic_op.type import *
from ..basic_obj.Obj_Particle import Particle


@ti.data_oriented
class plastic_solver(SPH_solver):
    def __init__(self, obj: Particle, world,isFracture,isPlastic,psi,gamma,alpha,s_max,lame_mu,lame_lambda,water_effect,expansion_effect,isAniso,effect_phase_index):
        super().__init__(obj)       
        self.world= world
        self.psi=psi
        self.gamma=gamma
        self.alpha=alpha
        self.s_max=s_max
        self.isFracture=isFracture    
        self.effect_phase_index=val_i(effect_phase_index)
        self.isPlastic=isPlastic
        self.isAniso=isAniso
        self.water_effect=val_f(water_effect)
        self.expansion_effect=val_f(expansion_effect)
        self.lame_mu=lame_mu
        self.lame_lambda=lame_lambda

        self.pos0               = ti.Vector.field(self.getObj().getWorld().getDim(), dtype=ti.f32, shape=self.getObj().getPartNum())
        self.pos0neighb_module  = self.getObj().add_unit_neighb_search([self.getObj()])



    def init(self):
        self.init_pos()
        self.init_neighb_search()
        self.initial_set()
        self.pos0neighb_module.loop_self(self.inloop_init_bond)    
        self.init_bond_count()


    def step(self):
        '''plastic compute'''
        self.clear_acc()
        self.clear_dilatation()    
        self.clear_force()   
        self.compute_dilatation()
        self.compute_plasticity()


    @ti.kernel
    def init_pos(self):
        pos = ti.static(self.tiGetObj().tiGetPosArr())
        for i in range(self.tiGetObj().tiGetStackTop()):
            self.pos0[i] = pos[i]
            self.obj.rgb[i] = vec3f(0.9,0.9,0.05) 

    

    def init_neighb_search(self):
        self.pos0neighb_module.init_module()
        self.pos0neighb_module.update()
        self.pos0neighb_module.pool()        


    @ti.func
    def inloop_init_bond(self, part_id: ti.i32, neighb_part_id: ti.i32, neighb_part_shift: ti.i32, neighb_search_module:ti.template(),neighb_obj:ti.template()):
        cached_dist_0   = neighb_search_module.tiGet_cachedDist(neighb_part_shift)   
        if bigger_than_zero(cached_dist_0):     
            self.obj.bond[part_id, self.obj.peridynamics.bond_count_0[part_id]].nid = neighb_part_id
            self.obj.bond[part_id, self.obj.peridynamics.bond_count_0[part_id]].enabled = 1
            self.obj.bond[part_id, self.obj.peridynamics.bond_count_0[part_id]].ep_ij = 0
            self.obj.bond[part_id, self.obj.peridynamics.bond_count_0[part_id]].ep_ji = 0
            ti.atomic_add(self.obj.peridynamics.bond_count_0[part_id], 1)


    @ti.kernel
    def init_bond_count(self):
        for part_id in range(self.tiGetObj().tiGetStackTop()): 

            self.obj.peridynamics.bond_count[part_id]= self.obj.peridynamics.bond_count_0[part_id]


    @ti.kernel
    def clear_force(self):
        for part_id in range(self.tiGetObj().tiGetStackTop()):       
            self.obj.peridynamics.force[part_id] *= 0

    @ti.kernel
    def clear_acc(self):
        for part_id in range(self.tiGetObj().tiGetStackTop()):       
            self.obj.acc[part_id] *= 0        

    @ti.kernel
    def clear_dilatation(self):
        for part_id in range(self.tiGetObj().tiGetStackTop()):            
            self.obj.peridynamics.dilatation[part_id] *= 0
    

    def initial_set(self):
        self.obj.bond.fill(-1)
        self.obj.peridynamics.enabled.fill(1)
        self.obj.peridynamics.to_delete.fill(0)
        self.obj.peridynamics.bond_count_0.fill(0)


    
    @ti.kernel
    def compute_dilatation(self):
        for part_id in range(self.tiGetObj().tiGetStackTop()): 

                if self.obj.peridynamics[part_id].enabled != 0:
                    for j in range(self.obj.bond.shape[1]):
                            neighb_part_id = self.obj.bond[part_id, j].nid



                            if neighb_part_id != -1 and self.obj.bond[part_id, j].enabled == 1:
                                    x_ij_0 = self.pos0[part_id] - self.pos0[neighb_part_id]
                                    dis_0 = x_ij_0.norm()    
                                    x_ij = self.obj.pos[part_id] - self.obj.pos[neighb_part_id]
                                    w=0
                                    if self.isAniso==True:
                                        aniso_dis_0=self.pos0[part_id]*self.obj.peridynamics.G_aniso[part_id] - self.pos0[neighb_part_id]*self.obj.peridynamics.G_aniso[neighb_part_id]
                                        w =self.obj.sph.h[part_id] /aniso_dis_0.norm()
                                    else:
                                        w =self.obj.sph.h[part_id] /dis_0
                                    dis = x_ij.norm()
                                    s = dis /dis_0- 1                
                                    self.obj.peridynamics[part_id].dilatation += w * s * self.obj.volume[neighb_part_id] *  (-x_ij).normalized().dot(-x_ij_0)
                    self.obj.peridynamics[part_id].dilatation *= 9 / (4 * math.pi * self.obj.sph.h[part_id] ** 4)
                    

                    self.obj.peridynamics[part_id].dilatation+=self.obj.peridynamics.expansion_effect[part_id]*(self.obj.porous_multi_solid.saturated[part_id][self.obj.peridynamics.expansion_index[part_id]])
                      
  
    @ti.kernel
    def compute_elastic(self):
        for part_id in range(self.tiGetObj().tiGetStackTop()):  
            if self.obj.peridynamics[part_id].enabled != 0:
                for j in range(self.obj.bond.shape[1]):
                    neighb_part_id = self.obj.bond[part_id, j].nid 

                    x_ij_0 = self.pos0[part_id] - self.pos0[neighb_part_id]                   
                    dis_0 = x_ij_0.norm()
                    dir_ji_0 = -x_ij_0.normalized()
                    if dis_0 > 1e-6:          
                        w=0
                        if self.isAniso==True:
                            aniso_dis_0=self.pos0[part_id]*self.obj.peridynamics.G_aniso[part_id] - self.pos0[neighb_part_id]*self.obj.peridynamics.G_aniso[neighb_part_id]
                            w =self.obj.sph.h[part_id] /aniso_dis_0.norm()
                        else:
                            w =self.obj.sph.h[part_id] /dis_0                    

                        a_i = 9 * (self.lame_lambda*(1+(self.water_effect[None]-1)*self.obj.porous_multi_fluid.saturated[part_id][self.effect_phase_index[None]])) / (8 * math.pi *self.obj.sph.h[part_id] ** 4)
                        b_i = 15 * (self.lame_mu*(1+(self.water_effect[None]-1)*self.obj.porous_multi_fluid.saturated[part_id][self.effect_phase_index[None]])) / (2 * math.pi *self.obj.sph.h[part_id] ** 5)
                        x_ji_now = -(self.obj.pos[part_id] - self.obj.pos[neighb_part_id] )
                        dir_ji_now = x_ji_now.normalized()
                        A_ji_dil = 4 * w * a_i * dir_ji_now.dot(dir_ji_0) * self.obj.peridynamics.dilatation[part_id]
                        
                        e_ij = x_ji_now.norm() - dis_0
                        ed_ij = e_ij - (self.obj.sph.h[part_id]/4) * dir_ji_now.dot(dir_ji_0) * self.obj.peridynamics.dilatation[part_id]    
                        A_ji_dev = 4 * w * b_i * ed_ij
                        T_ji = 0.5 * (A_ji_dil + A_ji_dev) * dir_ji_now                             
                        
                        self.obj.peridynamics.force[part_id] += self.obj.volume[part_id] * self.obj.volume[neighb_part_id] * T_ji 
    

    @ti.kernel
    def compute_plasticity(self):
        for part_id in range(self.tiGetObj().tiGetStackTop()):  
            if self.obj.peridynamics[part_id].enabled != 0:
                for j in range(self.obj.bond.shape[1]):
                    neighb_part_id = self.obj.bond[part_id, j].nid  
                    if neighb_part_id != -1 and self.obj.bond[part_id, j].enabled == 1:

                        if self.obj.peridynamics[neighb_part_id].enabled == 0:
                            self.obj.bond[part_id, j].enabled = 0
                            self.obj.peridynamics.bond_count[part_id] -= 1                            
                            if self.obj.peridynamics.bond_count[part_id] <= 1:
                                self.obj.peridynamics.to_delete[part_id] = 1

                                print("particle delete")

                            continue  

                        

                        x_ij_0 = self.pos0[part_id] - self.pos0[neighb_part_id]                   
                        dis_0 = x_ij_0.norm()
                        dir_ji_0 = -x_ij_0.normalized()
                        if dis_0 > 1e-6:                            
                            w=0
                            if self.isAniso==True:
                                aniso_dis_0=self.pos0[part_id]*self.obj.peridynamics.G_aniso[part_id] - self.pos0[neighb_part_id]*self.obj.peridynamics.G_aniso[neighb_part_id]
                                w =self.obj.sph.h[part_id] /aniso_dis_0.norm()
                            else:
                                w =self.obj.sph.h[part_id] /dis_0        

                            a_i = 9 * (self.lame_lambda*(1+(self.water_effect[None]-1)*self.obj.porous_multi_solid.saturated[part_id][self.effect_phase_index[None]])) / (8 * math.pi *self.obj.sph.h[part_id] ** 4)             

                            b_i = 15 * (self.lame_mu*(1+(self.water_effect[None]-1)*self.obj.porous_multi_solid.saturated[part_id][self.effect_phase_index[None]])) / (2 * math.pi *self.obj.sph.h[part_id] ** 5)

                            x_ji_now = -(self.obj.pos[part_id] - self.obj.pos[neighb_part_id] )
                            dir_ji_now = x_ji_now.normalized()
                            gamma = self.gamma * x_ji_now.norm()
                            A_ji_dil = 4 * w * a_i * dir_ji_now.dot(dir_ji_0) * self.obj.peridynamics.dilatation[part_id]
                            
                            e_ji = x_ji_now.norm() - dis_0
                            ed_ji = e_ji - (self.obj.sph.h[part_id]/4) * dir_ji_now.dot(dir_ji_0) * self.obj.peridynamics.dilatation[part_id]
                            

                            if self.isFracture:

                                s_ji_e = (e_ji - self.obj.bond[part_id, j].ep_ji) / dis_0
                                

                                if self.obj.peridynamics.bond_count_0[part_id]<1e-9:
                                    print("self.obj.peridynamics.bond_count_0 == 0")
                                self.obj.peridynamics.damage[part_id] = 1.0 - (self.obj.peridynamics.bond_count[part_id] / self.obj.peridynamics.bond_count_0[part_id] ) 


                                s_ji_w = (1 - self.alpha * self.obj.peridynamics.damage[part_id]) * s_ji_e / w 
                                
                                if s_ji_w > self.s_max:
                                    self.obj.bond[part_id, j].enabled = 0
                                    self.obj.peridynamics.bond_count[part_id] -= 1 

                                    if self.obj.peridynamics.bond_count[part_id] <= 1:  
                                        self.obj.peridynamics.to_delete[part_id] = 1


                                    continue

                            
                            A_ji_dev = 4 * w * b_i * (ed_ji - self.obj.bond[part_id, j].ep_ji)
                            
    
                            f = A_ji_dev ** 2 / 2 - self.psi
                            if not self.isPlastic:
                                f = -1
                            if f > 0:
                                
                                A_ji_c = ti.sqrt(2 * self.psi) * ti.math.sign(A_ji_dev)
                                
                                delta_ep = 1 / (2 * b_i) * (A_ji_dev - A_ji_c)
                                
                                factor = gamma / abs(self.obj.bond[part_id, j].ep_ji + delta_ep)
                                
                                self.obj.bond[part_id, j].ep_ji = (self.obj.bond[part_id, j].ep_ji + delta_ep) * min(1, factor)
                                
                                A_ji_dev = A_ji_c

                            
                            T_ji = 0.5 * (A_ji_dil + A_ji_dev) * dir_ji_now  
                                

                            
                            a_j = 9 * (self.lame_lambda*(1+(self.water_effect[None]-1)*self.obj.porous_multi_solid.saturated[neighb_part_id][self.effect_phase_index[None]])) / (8 * math.pi * self.obj.sph.h[neighb_part_id] ** 4)

                            b_j = 15 * (self.lame_mu*(1+(self.water_effect[None]-1)*self.obj.porous_multi_solid.saturated[neighb_part_id][self.effect_phase_index[None]])) / (2 * math.pi *self.obj.sph.h[neighb_part_id] ** 5)

                            x_ij_now = -x_ji_now                            
                            dir_ij_now = x_ij_now.normalized()
                            dir_ij_0 = x_ij_0.normalized()
                            
                            A_ij_dil = 4 * w * a_j * dir_ij_now.dot(dir_ij_0) * self.obj.peridynamics.dilatation[neighb_part_id]
                                                        
                            e_ij = x_ij_now.norm() - dis_0
                            ed_ij = e_ij - (self.obj.sph.h[neighb_part_id]/4) * dir_ij_now.dot(dir_ij_0) * self.obj.peridynamics.dilatation[neighb_part_id]
                            
                            A_ij_dev = 4 * w * b_j * (ed_ij - self.obj.bond[part_id, j].ep_ij)
                            
                            f = A_ij_dev ** 2 / 2 - self.psi
                            if not self.isPlastic:
                                f = -1
                            if f > 0:
                                A_ij_c = ti.sqrt(2 * self.psi) * ti.math.sign(A_ij_dev)
                                
                                delta_e = 1 / (2 * b_j) * (A_ij_dev - A_ij_c)
                                                               
                                factor = gamma / abs(self.obj.bond[part_id, j].ep_ij + delta_e)
                                
                                self.obj.bond[part_id, j].ep_ij = (self.obj.bond[part_id, j].ep_ij + delta_e) * min(1, factor)
                                
                                A_ji_dev = A_ij_c

                                
                                
                            T_ij = 0.5 * (A_ij_dil + A_ij_dev) * dir_ij_now

                            self.obj.peridynamics.force[part_id] += self.obj.volume[part_id] * self.obj.volume[neighb_part_id] * (T_ji - T_ij)

                                                        


    @ti.kernel
    def delete_particle(
        self,
    ):
        for part_id in range(self.tiGetObj().tiGetStackTop()):
            if self.obj.peridynamics.to_delete[part_id] == 1:
                self.obj.peridynamics[part_id].enabled = 0
                for dim_num in range(self.world.g_dim[None]):
                    self.obj.pos[part_id][dim_num]  -=7
                self.obj.vel[part_id] *= 0
                self.obj.peridynamics.force[part_id] *= 0
                self.obj.acc[part_id] *= 0
                self.obj.volume[part_id] *= 0



    @ti.kernel
    def clear_array(
        self,
        obj_attr: ti.template(),
        list: ti.types.ndarray(),  
    ):
        for i in range(list.shape[0]):
            obj_attr[list[i]] *= 0
        
    @ti.kernel
    def update_acc_from_force(self):
        for part_id in range(self.tiGetObj().tiGetStackTop()): 
            self.obj.acc[part_id] += self.obj.peridynamics[part_id].force / self.obj.mass[part_id]      
        
    @ti.kernel
    def change_water_effect(self,water_effect: ti.template()):
        self.water_effect[None]=water_effect


 