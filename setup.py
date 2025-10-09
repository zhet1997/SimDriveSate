"""
SimDriveSate 安装配置
"""

from setuptools import setup, find_packages
import os

# 读取README
readme_path = os.path.join(os.path.dirname(__file__), 'README.md')
if os.path.exists(readme_path):
    with open(readme_path, 'r', encoding='utf-8') as f:
        long_description = f.read()
else:
    long_description = "SimDriveSate - 热传导仿真数据生成包"

setup(
    name="simdrivesate",
    version="1.0.0",
    author="wangqineng",
    author_email="zhet3988009@gmail.com",
    description="热传导仿真数据生成包，用于电子元件布局和温度场求解",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/wangqineng/SimDriveSate",
    packages=find_packages(exclude=['tests', 'examples', 'configs']),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "matplotlib>=3.3.0",
        "scipy>=1.6.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0.0",
            "pytest-cov>=2.12.0",
        ],
        "solver": [
            "fenics-dolfinx>=0.5.0",  # FEniCSx求解器（可选）
        ],
    },
    entry_points={
        "console_scripts": [
            "simdrivesate-layout=examples.layout_example:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)

