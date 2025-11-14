import taichi as ti
from ....basic_solvers.Solver_adv import Adv_slover
from ....basic_solvers.Solver_df import DF_solver
from ....basic_solvers.Solver_sph import SPH_solver
from ....basic_solvers.Solver_ism import Implicit_mixture_solver
from ....basic_solvers.Solver_elastic import Elastic_solver
from ....basic_solvers.Solver_plastic import plastic_solver
from ....basic_solvers.Solver_porous import Porous_multi_solver

@ti.data_oriented
class Mod_Solvers:
    def __init__(self) -> None:
        self.m_solver_adv = None
        self.m_solver_df = None
        self.m_solver_sph = None
        self.m_solver_wcsph = None
        self.m_solver_ism = None
        self.m_solver_JL21 = None
        self.m_solver_elastic = None
        self.m_solver_plastic = None
        self.m_solver_porous = None

    def add_solver_adv(self):
        self.m_solver_adv = Adv_slover(self)

    def add_solver_sph(self):
        self.m_solver_sph = SPH_solver(self)

    def add_solver_df(self, incompressible_threshold: ti.f32 = 1e-4, div_free_threshold: ti.f32 = 1e-3, incompressible_iter_max: ti.i32 = 100, div_free_iter_max: ti.i32 = 50, incomp_warm_start: bool = False, div_warm_start: bool = False):
        self.m_solver_df = DF_solver(self, incompressible_threshold, div_free_threshold, incompressible_iter_max, div_free_iter_max, incomp_warm_start, div_warm_start)

    def add_solver_wcsph(self, gamma: ti.f32 = 7, stiffness: ti.f32 = 1000):
        self.m_solver_wcsph = WCSPH_solver(self, gamma, stiffness)

    def add_solver_ism(self, Cd, Cf, k_vis_inter, k_vis_inner):
        self.m_solver_ism = Implicit_mixture_solver(self, Cd, Cf, k_vis_inter, k_vis_inner, self.m_world)

    def add_solver_JL21(self, kd, Cf, k_vis):
        self.m_solver_JL21 = JL21_mixture_solver(self, kd, Cf, k_vis, self.m_world)

    def add_solver_elastic(self, lame_lambda, lame_mu):
        self.m_solver_elastic = Elastic_solver(self, lame_lambda, lame_mu)

    def add_solver_plastic(self,isFracture=False,isPlastic=False,psi=1e25,gamma=0.2,alpha=0.5,s_max=0.1,lame_mu=1e4,lame_lambda=1e4,water_effect=1,expansion_effect=0,isAniso=False,effect_phase_index=0):
        self.m_solver_plastic = plastic_solver(self,self.m_world,isFracture,isPlastic,psi,gamma,alpha,s_max,lame_mu,lame_lambda,water_effect,expansion_effect,isAniso,effect_phase_index)    

    def add_solver_porous(self,elastic_part, absorption_constant, porosity, rest_pore_pressure, permeability, capillary, pore_parm,kinematic_viscosity_fluid,fluid_hide,stay_ratio,is_elastic=False,is_ren=False):
        self.m_solver_porous = Porous_multi_solver(self,elastic_part, absorption_constant, porosity, rest_pore_pressure, permeability, capillary, pore_parm,kinematic_viscosity_fluid,fluid_hide,is_elastic,stay_ratio,is_ren,self.m_world)
    

    def getSolverSPH(self)->SPH_solver:
        return self.m_solver_sph
    @ti.func
    def tiGetSolverSPH(self)->SPH_solver:
        return self.m_solver_sph
    @ti.func
    def tiGetSolverAdv(self)->Adv_slover:
        return self.m_solver_adv
    def getSolverAdv(self)->Adv_slover:
        return self.m_solver_adv
    @ti.func
    def tiGetSolverDF(self)->DF_solver:
        return self.m_solver_df
    def getSolverDF(self)->DF_solver:
        return self.m_solver_df
  
    @ti.func
    def tiGetSolverISM(self)->Implicit_mixture_solver:
        return self.m_solver_ism

    
    def getSolverElastic(self)->Elastic_solver:
        return self.m_solver_elastic
    @ti.func
    def tiGetSolverElastic(self)->Elastic_solver:
        return self.m_solver_elastic