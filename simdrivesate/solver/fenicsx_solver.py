"""
FEniCSx核心求解器

基于FEniCSx的有限元求解器，用于热传导方程的数值求解。
"""

from dolfinx import mesh, fem, plot, io
from petsc4py.PETSc import ScalarType
import ufl
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
import numpy as np
import logging
from typing import List, Tuple, Optional, Any

logging.getLogger().setLevel(logging.ERROR)

TOL = 1e-10


class SourceF:
    """通过预生成矩阵定义热源"""

    def __init__(self, F: np.ndarray, length_x: float, length_y: float):
        """
        初始化热源
        
        Args:
            F: 热源矩阵 (shape: (ny+1, nx+1))
            length_x: x方向长度
            length_y: y方向长度
        """
        self.F = F
        self.ndim = F.ndim
        self.length_x = length_x
        self.length_y = length_y

        self.ny_plus_1, self.nx_plus_1 = F.shape  # 网格点数量（包含边界）
        self.nx = self.nx_plus_1 - 1  # x方向网格数
        self.ny = self.ny_plus_1 - 1  # y方向网格数

    def get_source_value(self, x: np.ndarray) -> float:
        """
        根据坐标(x,y)获取热源值
        
        Args:
            x: 坐标点 [x, y]
            
        Returns:
            热源值
        """

        # 计算x方向坐标在网格中的比例位置
        x_ratio = x[0] / self.length_x if self.length_x > 0 else 0.0
        xx = int(np.round(x_ratio * (self.nx_plus_1 - 1)))
        xx = np.clip(xx, 0, self.nx_plus_1 - 1)

        # 计算y方向坐标在网格中的比例位置
        y_ratio = x[1] / self.length_y if self.length_y > 0 else 0.0
        yy = int(np.round(y_ratio * (self.ny_plus_1 - 1)))
        yy = np.clip(yy, 0, self.ny_plus_1 - 1)

        return self.F[yy, xx]


class LineBoundary:
    """线段边界条件处理"""

    def __init__(self, line: Tuple[Tuple[float, float], Tuple[float, float]]):
        """
        初始化线段边界
        
        Args:
            line: 线段端点 ((x1, y1), (x2, y2))
        """
        self.line = line
        (self.lx, self.ly), (self.rx, self.ry) = line
        self.dx = self.rx - self.lx
        self.dy = self.ry - self.ly
        self.len_sq = self.dx ** 2 + self.dy ** 2 if (self.dx != 0 or self.dy != 0) else 1e-8

    def get_boundary(self):
        """获取边界条件函数"""
        def boundary(x):
            if self.len_sq < 1e-16:  # 点边界
                return np.logical_and(
                    np.isclose(x[0], self.lx, atol=TOL),
                    np.isclose(x[1], self.ly, atol=TOL)
                )

            # 计算点到线段的距离
            t = np.clip(
                ((x[0] - self.lx) * self.dx + (x[1] - self.ly) * self.dy) / self.len_sq,
                0.0, 1.0
            )

            proj_x = self.lx + t * self.dx
            proj_y = self.ly + t * self.dy
            dist_sq = (x[0] - proj_x) ** 2 + (x[1] - proj_y) ** 2

            return dist_sq < TOL ** 2

        return boundary


def get_mesh(domain: Tuple[Tuple[float, float], Tuple[float, float]], 
             comm: Any, 
             n_cells: Tuple[int, int]) -> Any:
    """
    创建矩形网格
    
    Args:
        domain: 域定义 ((x_min, y_min), (x_max, y_max))
        comm: MPI通信器
        n_cells: 网格单元数 (nx, ny)
        
    Returns:
        网格对象
    """
    return mesh.create_rectangle(
        comm,
        domain,
        n_cells,
        cell_type=mesh.CellType.triangle
    )


def run_solver(
    ndim: int,
    length_x: float,
    length_y: float,
    bcs: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    u0: float,
    nx: int,
    ny: int,
    F: Optional[np.ndarray] = None,
    kappa: float = 1.0
) -> Tuple[Any, Any]:
    """
    主求解函数
    
    Args:
        ndim: 维度
        length_x: x方向长度
        length_y: y方向长度
        bcs: 边界条件列表
        u0: 边界温度
        nx: x方向网格数
        ny: y方向网格数
        F: 热源矩阵
        kappa: 导热系数
        
    Returns:
        (温度场解, 函数空间)
    """
    comm = MPI.COMM_WORLD

    # 定义区域和网格
    domain = ((0.0, 0.0), (length_x, length_y))
    n_cells = (nx, ny)
    mesh_dom = get_mesh(domain, comm, n_cells)

    # 处理边界条件
    bc_funcs = []
    if len(bcs) > 0 and bcs[0] is not None:
        bc_funcs = [LineBoundary(line).get_boundary() for line in bcs]
    else:
        # 默认边界条件：所有边界都设置为边界温度
        bc_funcs = [lambda x: True]  # 所有边界点都满足条件

    # 处理热源
    if F is None:
        raise ValueError("热源矩阵F不能为空")

    # 确保F矩阵维度与网格数量匹配
    expected_shape = (ny + 1, nx + 1)
    if F.shape != expected_shape:
        raise ValueError(f"热源矩阵维度不匹配: 预期 {expected_shape}, 实际 {F.shape}")

    source = SourceF(F, length_x, length_y)

    # 定义函数空间
    V = fem.functionspace(mesh_dom, ("Lagrange", 1))

    # 热源插值
    f_expr = fem.Function(V)

    def interpolate_source(x):
        values = np.array([source.get_source_value(xi) for xi in x.T], dtype=np.float64)
        return values

    try:
        f_expr.interpolate(interpolate_source)
    except Exception as e:
        print(f"热源插值失败: {e}")
        raise

    # 求解
    u = solver(f_expr, u0, bc_funcs, mesh_dom, V, kappa=kappa)
    return u, V


def solver(f: Any, u_D: float, bc_funs: List, mesh_dom: Any, V: Any, kappa: float = 1.0) -> Any:
    """
    求解器核心
    
    Args:
        f: 热源函数
        u_D: 边界温度
        bc_funs: 边界条件函数列表
        mesh_dom: 网格域
        V: 函数空间
        kappa: 导热系数
        
    Returns:
        温度场解
    """
    bc_objects = []
    for bc_func in bc_funs:
        facets = mesh.locate_entities_boundary(
            mesh_dom,
            mesh_dom.topology.dim - 1,
            bc_func
        )
        if len(facets) == 0:
            logging.warning("未找到符合条件的边界单元")
            continue

        dofs = fem.locate_dofs_topological(V, mesh_dom.topology.dim - 1, facets)
        bc_object = fem.dirichletbc(ScalarType(u_D), dofs, V)
        bc_objects.append(bc_object)

    if not bc_objects:
        raise RuntimeError("未成功创建任何边界条件")

    # 变分问题
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    dx = ufl.Measure("dx", domain=mesh_dom)
    
    # κ∇²u = f
    a = ufl.inner(kappa * ufl.grad(u), ufl.grad(v)) * dx
    L = ufl.inner(f, v) * dx

    # 求解器配置
    petsc_options = {
        "ksp_type": "cg",
        "pc_type": "ilu",
        "ksp_rtol": 1e-8,
        "ksp_atol": 1e-12
    }

    try:
        problem = LinearProblem(a, L, bcs=bc_objects, petsc_options=petsc_options)
        u_sol = problem.solve()
        return u_sol
    except Exception as e:
        print(f"求解过程失败: {e}")
        raise


class FenicsxSolver:
    """FEniCSx求解器封装类"""
    
    def __init__(self, config):
        """
        初始化求解器
        
        Args:
            config: 求解器配置
        """
        self.config = config
        self.temperature_field = None
        self.function_space = None
        self.source_matrix = None
    
    def solve(self, heat_sources: List, boundary_conditions: List = None) -> Tuple[Any, Any]:
        """
        求解温度场
        
        Args:
            heat_sources: 热源列表
            boundary_conditions: 边界条件列表
            
        Returns:
            (温度场解, 函数空间)
        """
        # 生成热源矩阵
        self.source_matrix = self._generate_source_matrix(heat_sources)
        
        # 处理边界条件
        if boundary_conditions is None:
            boundary_conditions = []
        
        bcs = [bc.endpoints for bc in boundary_conditions]
        
        # 调用核心求解器
        u_sol, V = run_solver(
            ndim=2,
            length_x=self.config.layout_domain[0],
            length_y=self.config.layout_domain[1],
            bcs=bcs,
            u0=self.config.boundary_temperature,
            nx=self.config.mesh_size[0],
            ny=self.config.mesh_size[1],
            F=self.source_matrix,
            kappa=self.config.thermal_conductivity
        )
        
        self.temperature_field = u_sol
        self.function_space = V
        
        return u_sol, V
    
    def _generate_source_matrix(self, heat_sources: List) -> np.ndarray:
        """
        生成热源矩阵
        
        Args:
            heat_sources: 热源列表
            
        Returns:
            热源矩阵
        """
        nx, ny = self.config.mesh_size
        F = np.zeros((ny + 1, nx + 1), dtype=np.float64)
        
        # 生成坐标网格
        x_coords = np.linspace(0, self.config.layout_domain[0], nx + 1)
        y_coords = np.linspace(0, self.config.layout_domain[1], ny + 1)
        X, Y = np.meshgrid(x_coords, y_coords, indexing='xy')
        
        # 遍历热源，生成掩码并赋值
        for source in heat_sources:
            if isinstance(source, dict):
                shape = source["shape"]
                cx, cy = source["center"]
                power_density = source["power"]  # JSON中的power字段存储的是功率密度
            else:
                shape = source.shape
                cx, cy = source.center
                power_density = source.power  # HeatSource对象的power字段也是功率密度
            
            tol = self.config.tolerance
            
            if shape == "rect":
                w, h = source.get("width") if isinstance(source, dict) else source.width, \
                       source.get("height") if isinstance(source, dict) else source.height
                mask = (X >= cx - w / 2 + tol) & (X <= cx + w / 2 - tol) & \
                       (Y >= cy - h / 2 + tol) & (Y <= cy + h / 2 - tol)
            
            elif shape == "circle":
                r = source.get("radius") if isinstance(source, dict) else source.radius
                mask = (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2 + tol
            
            elif shape == "capsule":
                length = source.get("length") if isinstance(source, dict) else source.length
                width = source.get("width") if isinstance(source, dict) else source.width
                rotation = source.get("rotation", 0) if isinstance(source, dict) else getattr(source, 'rotation', 0)
                radius = width / 2
                rect_len = length - width
                
                if rotation == 0:  # 横向
                    rect_mask = (X >= cx - rect_len / 2 + tol) & (X <= cx + rect_len / 2 - tol) & \
                                (Y >= cy - radius + tol) & (Y <= cy + radius - tol)
                    left_mask = (X <= cx - rect_len / 2 + tol) & \
                                ((X - (cx - rect_len / 2)) ** 2 + (Y - cy) ** 2 <= radius ** 2 + tol)
                    right_mask = (X >= cx + rect_len / 2 - tol) & \
                                 ((X - (cx + rect_len / 2)) ** 2 + (Y - cy) ** 2 <= radius ** 2 + tol)
                    mask = rect_mask | left_mask | right_mask
                
                elif rotation == 90:  # 纵向
                    rect_mask = (X >= cx - radius + tol) & (X <= cx + radius - tol) & \
                                (Y >= cy - rect_len / 2 + tol) & (Y <= cy + rect_len / 2 - tol)
                    bottom_mask = (Y <= cy - rect_len / 2 + tol) & \
                                  ((X - cx) ** 2 + (Y - (cy - rect_len / 2)) ** 2 <= radius ** 2 + tol)
                    top_mask = (Y >= cy + rect_len / 2 - tol) & \
                               ((X - cx) ** 2 + (Y - (cy + rect_len / 2)) ** 2 <= radius ** 2 + tol)
                    mask = rect_mask | bottom_mask | top_mask
                
                else:
                    raise ValueError(f"不支持的旋转角度: {rotation}，仅支持0和90度")
            
            else:
                raise ValueError(f"不支持的形状: {shape}")
            
            F[mask] = power_density
        
        return F
