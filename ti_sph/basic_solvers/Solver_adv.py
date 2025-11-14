import taichi as ti
from.sph_funcs import *
from .Solver_sph import Solver
from ..basic_op.type import *
from ..basic_obj.Obj_Particle import Particle

@ti.data_oriented
class Adv_slover(Solver):
    def __init__(self, obj: Particle):

        Solver.__init__(self, obj)
        self.chche_1 = vecxf(self.getObj().getWorld().getDim())(0)

    def clear_acc(self):
        self.getObj().getAccArr().fill(0)

    @ti.kernel
    def add_gravity_acc(self):
        for i in range(self.tiGetObj().tiGetStackTop()):
            self.tiGetObj().tiAddAcc(i, self.tiGetObj().tiGetWorld().tiGetGravity())
    
    @ti.func
    def inloop_accumulate_vis_acc(self, part_id: ti.i32, neighb_part_id: ti.i32, neighb_part_shift: ti.i32, neighb_pool:ti.template(), neighb_obj:ti.template()):

        if not (self.tiGetObj().tiGetKVis(part_id) < 0 or neighb_obj.tiGetKVis(neighb_part_id) < 0):
            cached_dist = neighb_pool.tiGet_cachedDist(neighb_part_shift)
            cached_grad_W = neighb_pool.tiGet_cachedGradW(neighb_part_shift)

            k_vis = (self.tiGetObj().tiGetKVis(part_id) + neighb_obj.tiGetKVis(neighb_part_id)) / 2
            A_ij = self.tiGetObj().tiGetVel(part_id) - neighb_obj.tiGetVel(neighb_part_id)
            x_ij = self.tiGetObj().tiGetPos(part_id) - neighb_obj.tiGetPos(neighb_part_id)
            self.tiGetObj().tiAddAcc(part_id, k_vis*2*(2+self.tiGetObj().tiGetWorld().tiGetDim()) * neighb_obj.tiGetVolume(neighb_part_id) * cached_grad_W * A_ij.dot(x_ij) / (cached_dist**2+1e-8))
     
    @ti.kernel
    def loop_neighb_accumulate_vis_acc(self, neighb_obj:ti.template()):

        for part_id in range(self.tiGetObj().tiGetStackTop()):
            neighbPart_num              = self.tiGetObj().tiGet_module_neighbSearch().tiGet_partNeighbObjSize           (part_id, neighb_obj.tiGetId())
            neighbPool_begining_pointer = self.tiGetObj().tiGet_module_neighbSearch().tiGet_partNeighbObjBeginingPointer(part_id, neighb_obj.tiGetId())
            for shift in range(neighbPart_num):
                neighbPool_pointer = neighbPool_begining_pointer + shift
                ''' Code for Computation'''
                cached_dist   = self.tiGetObj().tiGet_module_neighbSearch().tiGet_cachedDist(neighbPool_pointer)
                neighbPart_id = self.tiGetObj().tiGet_module_neighbSearch().tiGet_neighbPartId(neighbPool_pointer)

                cached_grad_W = self.tiGetObj().tiGet_module_neighbSearch().tiGet_cachedGradW(neighbPool_pointer)
                k_vis = (self.tiGetObj().tiGetKVis(part_id) + neighb_obj.tiGetKVis(neighbPart_id)) / 2
                A_ij = self.tiGetObj().tiGetVel(part_id) - neighb_obj.tiGetVel(neighbPart_id)
                x_ij = self.tiGetObj().tiGetPos(part_id) - neighb_obj.tiGetPos(neighbPart_id)
                self.tiGetObj().tiAddAcc(part_id, k_vis*2*(2+self.tiGetObj().tiGetWorld().tiGetDim()) * neighb_obj.tiGetVolume(neighbPart_id) * cached_grad_W * A_ij.dot(x_ij) / (cached_dist**2+1e-8))
                ''' End of Code for Computation'''

    @ti.kernel
    def add_acc_gravity(self):
        for i in range(self.tiGetObj().tiGetStackTop()):
            self.tiGetObj().tiAddAcc(i, self.tiGetObj().tiGetWorld().tiGetGravity())

    '''
    harmonic acceleration
    '''
    @ti.kernel
    def add_acc_harmonic(self, axis: ti.i32, dir: ti.f32, period: ti.f32, amplitude: ti.f32, world_time: ti.f32, delay: ti.f32):

        time = world_time - delay
        if time > 0:
            acc = self.chche_1
            acc.fill(0)
            
            angular_frequency = ti.math.pi * 2 / period
            acc[axis] = -amplitude * (angular_frequency ** 2) * ti.math.cos(angular_frequency * time) * dir
            
            for i in range(self.tiGetObj().tiGetStackTop()):
                self.tiGetObj().tiAddAcc(i, acc)

    @ti.kernel
    def acc2vel_adv(self):
        for i in range(self.tiGetObj().tiGetStackTop()):
            self.tiGetObj().tiSetVelAdv(i, self.tiGetObj().tiGetAcc(i) * self.tiGetObj().tiGetWorld().tiGetDt() + self.tiGetObj().tiGetVel(i))
    
    @ti.kernel
    def acc2vel(self):
        for i in range(self.tiGetObj().tiGetStackTop()):
            self.tiGetObj().tiSetVel(i, self.tiGetObj().tiGetAcc(i) * self.tiGetObj().tiGetWorld().tiGetDt() + self.tiGetObj().tiGetVel(i))

    @ti.kernel
    def vel_adv2vel(self):
        for i in range(self.tiGetObj().tiGetStackTop()):
            self.tiGetObj().tiSetVel(i, self.tiGetObj().tiGetVelAdv(i))

    @ti.kernel
    def update_pos(self):
        for i in range(self.tiGetObj().tiGetStackTop()):
            self.tiGetObj().tiAddPos(i, self.tiGetObj().tiGetVel(i) * self.tiGetObj().tiGetWorld().tiGetDt())

    @ti.kernel
    def adv_step(self, in_vel: ti.template(), out_vel_adv: ti.template()):
        for i in range(self.tiGetObj().tiGetStackTop()):
            out_vel_adv[i] = in_vel[i]
            self.tiGetObj().tiSetAcc(i, self.tiGetObj().tiGetWorld().tiGetGravity())
            out_vel_adv[i] += self.tiGetObj().tiGetAcc(i) * self.tiGetObj().tiGetWorld().tiGetDt()

    @ti.kernel
    def clear_array(
        self,
        obj_attr: ti.template(),
        list: ti.types.ndarray(),
    ):
        for i in range(list.shape[0]):
            obj_attr[list[i]] *= 0

    @ti.kernel
    def set_array(
        self,
        obj_attr: ti.template(),
        list: ti.types.ndarray(),
        val: ti.template()
    ):
        for i in range(list.shape[0]):
            obj_attr[list[i]] = val       

    @ti.kernel
    def set_array_all(
        self,
        obj_attr: ti.template(),
        val: ti.template()
    ):
        for i in range(self.tiGetObj().tiGetStackTop()):
            obj_attr[i] = val       

    @ti.kernel
    def clear_vel(self):
        for i in range(self.tiGetObj().tiGetStackTop()):
            self.obj.vel[i] *= 0        

    @ti.kernel
    def obj_move(self,vel: ti.template()):
        for i in range(self.tiGetObj().tiGetStackTop()):
                self.obj.pos[i] += vel * self.tiGetObj().tiGetWorld().tiGetDt()

    @ti.kernel
    def add_pos(
        self,        
        list: ti.types.ndarray(),
        val: ti.template()
    ):
        for i in range(list.shape[0]):
            self.obj.pos[list[i]] += val            
 
    @ti.kernel
    def air_drag(self,lambda_a:ti.template()):
        for i in range(self.tiGetObj().tiGetStackTop()):
                self.obj.vel[i] = (1-lambda_a)*self.obj.vel[i]
