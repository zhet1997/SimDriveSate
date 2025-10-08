import os
import yaml
import numpy as np
from typing import List, Dict, Tuple


def load_config(config_path: str) -> Dict:
    """加载配置文件，提取domain范围"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return {
        "domain_min": config["domain"]["min"],
        "domain_max": config["domain"]["max"]
    }


def get_kappa_dim() -> np.ndarray:
    """定义导热率κ的量纲向量 [1,2,-3,-1]"""
    return np.array([1, 2, -3, -1], dtype=np.float64)


def generate_orthogonal_basis(kappa_dim: np.ndarray) -> List[np.ndarray]:
    """生成严格满足与κ量纲向量正交的3个基向量"""
    k = kappa_dim

    # 手动构造正交向量
    v1 = np.array([k[1], -k[0], 0, 0], dtype=np.float64)
    v2 = np.array([0, k[2], -k[1], 0, 0][:4], dtype=np.float64)  # 确保4维
    v3 = np.array([0, 0, k[3], -k[2]], dtype=np.float64)

    # 处理可能的零向量
    basis = [v for v in [v1, v2, v3] if not np.allclose(v, 0)]
    if len(basis) < 3:
        v4 = np.array([k[3], 0, 0, -k[0]], dtype=np.float64)
        basis.append(v4)
        basis = basis[:3]

    # 正交化
    def orthogonalize(vec, others):
        for v in others:
            vec -= (np.dot(vec, v) / np.dot(v, v)) * v
        return vec

    b1 = basis[0] / np.linalg.norm(basis[0])
    b2 = orthogonalize(basis[1], [b1])
    b2 = b2 / np.linalg.norm(b2) if not np.allclose(b2, 0) else basis[1]
    b3 = orthogonalize(basis[2], [b1, b2])
    b3 = b3 / np.linalg.norm(b3) if not np.allclose(b3, 0) else basis[2]

    # 验证正交性
    for i, b in enumerate([b1, b2, b3], 1):
        dot = np.dot(b, k)
        if not np.isclose(dot, 0, atol=1e-9):
            raise ValueError(f"基{i}与κ量纲向量不正交！点积={dot:.9f}")

    return [b1, b2, b3]


def calculate_valid_coefficients(
        basis: List[np.ndarray],
        domain_min: float,
        domain_max: float,
        num_samples: int = 200
) -> Dict:
    """计算满足区域尺寸约束的系数范围"""
    L_min = domain_min / domain_max
    L_max = domain_max / domain_min
    alpha_L_min = np.log(L_min)
    alpha_L_max = np.log(L_max)

    alpha_L_components = [b[1] for b in basis]

    # 扩大系数搜索范围
    c1_range = np.linspace(-10, 10, num_samples)
    c2_range = np.linspace(-10, 10, num_samples)
    c3_range = np.linspace(-10, 10, num_samples)

    valid = []
    for c1 in c1_range:
        for c2 in c2_range:
            for c3 in c3_range:
                alpha_L = c1 * alpha_L_components[0] + c2 * alpha_L_components[1] + c3 * alpha_L_components[2]
                if alpha_L_min - 1e-6 <= alpha_L <= alpha_L_max + 1e-6:
                    valid.append((c1, c2, c3, alpha_L))

    if not valid:
        raise ValueError("未找到有效系数组合！请扩大搜索范围")

    # 解析结果并转换为Python原生类型
    c1_list = [float(v[0]) for v in valid]
    c2_list = [float(v[1]) for v in valid]
    c3_list = [float(v[2]) for v in valid]
    alpha_L_list = [float(v[3]) for v in valid]

    return {
        "c1": {
            "min": float(np.min(c1_list)),
            "max": float(np.max(c1_list)),
            "mean": float(np.mean(c1_list)),
            "count": len(c1_list)
        },
        "c2": {
            "min": float(np.min(c2_list)),
            "max": float(np.max(c2_list)),
            "mean": float(np.mean(c2_list)),
            "count": len(c2_list)
        },
        "c3": {
            "min": float(np.min(c3_list)),
            "max": float(np.max(c3_list)),
            "mean": float(np.mean(c3_list)),
            "count": len(c3_list)
        },
        "alpha_L": {
            "min": float(np.min(alpha_L_list)),
            "max": float(np.max(alpha_L_list))
        },
        "L": {
            "min": float(np.exp(np.min(alpha_L_list))),
            "max": float(np.exp(np.max(alpha_L_list)))
        }
    }


def print_results(results: Dict) -> None:
    """打印结果"""
    print("\n" + "=" * 50)
    print("系数范围分析结果（满足区域尺寸0.5~2m）")
    print("=" * 50)
    print(f"长度缩放系数L范围：[{results['L']['min']:.4f}, {results['L']['max']:.4f}]")

    print("\n系数c1范围：")
    print(f"  最小值: {results['c1']['min']:.4f}")
    print(f"  最大值: {results['c1']['max']:.4f}")
    print(f"  推荐区间: [{round(results['c1']['min'], 2)}, {round(results['c1']['max'], 2)}]")

    print("\n系数c2范围：")
    print(f"  最小值: {results['c2']['min']:.4f}")
    print(f"  最大值: {results['c2']['max']:.4f}")
    print(f"  推荐区间: [{round(results['c2']['min'], 2)}, {round(results['c2']['max'], 2)}]")

    print("\n系数c3范围：")
    print(f"  最小值: {results['c3']['min']:.4f}")
    print(f"  最大值: {results['c3']['max']:.4f}")
    print(f"  推荐区间: [{round(results['c3']['min'], 2)}, {round(results['c3']['max'], 2)}]")

    print(f"\n有效样本数: {results['c1']['count']}")


def save_results(results: Dict, output_path: str) -> None:
    """保存结果（确保所有类型都是Python原生类型）"""

    # 再次确认所有数值都是Python原生类型
    def convert_to_native(obj):
        if isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, float):
            return float(obj)
        elif isinstance(obj, int):
            return int(obj)
        else:
            return obj

    native_results = convert_to_native(results)

    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(native_results, f, indent=2, allow_unicode=True)
    print(f"\n结果已保存到: {output_path}")


def main(config_path: str, output_path: str = "valid_coefficients.yaml") -> None:
    # 1. 加载配置
    config = load_config(config_path)
    domain_min, domain_max = config["domain_min"], config["domain_max"]
    print(f"加载配置：区域尺寸范围 [{domain_min}, {domain_max}]m")

    # 2. 定义导热率量纲向量
    kappa_dim = get_kappa_dim()
    print(f"导热率κ量纲向量: {kappa_dim}")

    # 3. 生成正交基
    print("生成正交基向量（确保与κ正交）...")
    basis = generate_orthogonal_basis(kappa_dim)

    # 打印基向量详情
    dim_labels = ["α_M", "α_L", "α_t", "α_T"]
    print("\n正交基向量详情：")
    for i, b in enumerate(basis, 1):
        vec = [round(float(x), 6) for x in b]
        print(f"基{i}: {vec} → {dict(zip(dim_labels, vec))}")

    # 4. 计算有效系数范围
    print("\n搜索满足区域尺寸约束的系数...")
    results = calculate_valid_coefficients(basis, domain_min, domain_max)

    # 5. 输出结果
    print_results(results)
    save_results(results, output_path)


if __name__ == "__main__":
    CONFIG_PATH = "config_new.yaml"  # 你的配置文件
    OUTPUT_PATH = "valid_coefficients.yaml"
    main(CONFIG_PATH, OUTPUT_PATH)
