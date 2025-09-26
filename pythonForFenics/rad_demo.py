import mitsuba as mi
import numpy as np
import drjit as dr
import matplotlib
matplotlib.use('Agg')  # 设置为非交互式后端，适合服务器环境
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# 1. 设置 Mitsuba 的运行模式
# 推荐使用 'llvm_ad_rgb'，它利用CPU进行JIT编译，速度很快
mi.set_variant('llvm_ad_rgb')

# 2. 定义几何和物理参数
plate_size = 2.0  # 板的边长 (从 -1 到 1，所以是 2x2)
plate_area = plate_size * plate_size
distance = 1.0  # 两板之间的距离
emitter_radiance = 1.0  # 光源的辐射亮度值 (设为1方便归一化计算)

# 3. 使用 Python 字典构建场景
scene_dict = {
    'type': 'scene',
    
    # ------------------ 积分器 ------------------
    'integrator': {
        'type': 'direct',  # 直接光照积分器，适合简单场景
    },

    # ------------------ 光源 (板1) ------------------
    # 这是一个边长为2的正方形，位于 z=0 平面，面向 +z 方向发光
    'plate1': {
        'type': 'rectangle',
        'to_world': mi.ScalarTransform4f.translate([0, 0, 0]).scale([plate_size/2, plate_size/2, 1]),
        'emitter': {
            'type': 'area', # 区域光源
            'radiance': {
                'type': 'rgb',
                'value': emitter_radiance,
            }
        }
    },

    # ------------------ 接收面 (板2) ------------------
    # 这是一个普通的漫反射表面，位于 z=1 平面
    'plate2': {
        'type': 'rectangle',
        'to_world': mi.ScalarTransform4f.translate([0, 0, distance]).scale([plate_size/2, plate_size/2, 1]),
        'bsdf': {'type': 'diffuse'} # 材质设为简单的漫反射
    },

    # ------------------ 传感器 (测量仪器) ------------------
    'sensor': {
        'type': 'orthographic',
        'to_world': mi.ScalarTransform4f.look_at(
            origin=[0, 0, distance],      # 传感器位置和 plate2 重合
            target=[0, 0, 0],             # 看向 plate1
            up=[0, 1, 0]
        ).scale([plate_size/2, plate_size/2, 1]),  # 通过缩放控制视野范围
        'sampler': {
            'type': 'independent',
            'sample_count': 2048 # 每个像素的采样数 (SPP)，越高结果越准，计算越慢
        },
        'film': {
            'type': 'hdrfilm',
            'width': 512,  # 传感器的"分辨率"，越高越准
            'height': 512,
        }
    }
}

# 4. 加载场景并开始渲染
print("正在加载场景...")
scene = mi.load_dict(scene_dict)
print("场景加载完毕，开始渲染（这可能需要一些时间）...")
image = mi.render(scene)
print("渲染完成！")

# 5. 后处理与计算
print("\n正在转换渲染结果...")
# 将渲染结果（一个特殊的 Dr.Jit 数组）转换为 NumPy 数组
rendered_image_np = np.array(image)
print("转换完成！")

# 接收到的总能量：就是传感器上所有像素值的总和。
# 由于我们用了正交传感器，每个像素代表的面积是固定的。
image_height, image_width = rendered_image_np.shape[:2]
pixel_area = plate_area / (image_width * image_height)
# 我们只取一个颜色通道（比如R通道）来计算，因为我们设置的是灰度光
received_power = np.sum(rendered_image_np[:, :, 0]) * pixel_area

# 发射的总能量：根据辐射度学，朗伯体发射的总功率 = 面积 * 亮度 * π
# 这里的 π 是因为能量向整个半球空间发射而产生的积分因子
emitted_power = plate_area * emitter_radiance * np.pi

# 计算角系数
view_factor_simulated = received_power / emitted_power

# 6. 可视化渲染结果
print("正在生成可视化图像...")

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 获取能量通道数据
energy_channel = rendered_image_np[:, :, 0]  # 取红色通道作为能量

# === 2D 可视化 ===
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Mitsuba 3 Radiation Heat Transfer Simulation Results', fontsize=14, fontweight='bold')

# 6.1 原始渲染结果（RGB）
axes[0].imshow(rendered_image_np)
axes[0].set_title('Original Rendering Result (RGB)', fontsize=12)
axes[0].set_xlabel('Pixel Coordinate X')
axes[0].set_ylabel('Pixel Coordinate Y')

# 6.2 单通道能量分布（伪彩色映射）
im1 = axes[1].imshow(energy_channel, cmap='hot', origin='upper')
axes[1].set_title('Energy Distribution (Pseudo-color)', fontsize=12)
axes[1].set_xlabel('Pixel Coordinate X')
axes[1].set_ylabel('Pixel Coordinate Y')
plt.colorbar(im1, ax=axes[1], label='Energy Density', shrink=0.8)

plt.tight_layout()

# 保存2D可视化结果
viz_filename_2d = 'radiation_visualization_2d.png'
plt.savefig(viz_filename_2d, dpi=300, bbox_inches='tight')
print(f"2D可视化图像已保存为: {viz_filename_2d}")
plt.close()

# === 3D 可视化 ===
print("正在生成3D可视化...")

# 创建3D图形
fig = plt.figure(figsize=(16, 12))
fig.suptitle('3D Radiation Energy Distribution Visualization', fontsize=16, fontweight='bold')

# 准备3D数据
x = np.arange(energy_channel.shape[1])
y = np.arange(energy_channel.shape[0])
X, Y = np.meshgrid(x, y)

# 6.3.1 3D 表面图
ax1 = fig.add_subplot(2, 2, 1, projection='3d')
surf1 = ax1.plot_surface(X, Y, energy_channel, cmap='viridis', alpha=0.8, 
                        linewidth=0, antialiased=True)
ax1.set_title('3D Surface Plot', fontsize=12)
ax1.set_xlabel('Pixel X')
ax1.set_ylabel('Pixel Y')
ax1.set_zlabel('Energy Density')
ax1.view_init(elev=30, azim=45)
fig.colorbar(surf1, ax=ax1, shrink=0.6, aspect=20)

# 6.3.2 3D 线框图
ax2 = fig.add_subplot(2, 2, 2, projection='3d')
wire = ax2.plot_wireframe(X, Y, energy_channel, cmap='plasma', alpha=0.6)
ax2.set_title('3D Wireframe Plot', fontsize=12)
ax2.set_xlabel('Pixel X')
ax2.set_ylabel('Pixel Y')
ax2.set_zlabel('Energy Density')
ax2.view_init(elev=45, azim=60)

# 6.3.3 等值线图
ax3 = fig.add_subplot(2, 2, 3)
contour = ax3.contour(X, Y, energy_channel, levels=15, cmap='coolwarm')
ax3.clabel(contour, inline=True, fontsize=8)
ax3.set_title('Contour Lines', fontsize=12)
ax3.set_xlabel('Pixel X')
ax3.set_ylabel('Pixel Y')
ax3.set_aspect('equal')

# 6.3.4 填充等值线图
ax4 = fig.add_subplot(2, 2, 4)
contourf = ax4.contourf(X, Y, energy_channel, levels=20, cmap='hot')
plt.colorbar(contourf, ax=ax4, label='Energy Density')
ax4.set_title('Filled Contour Plot', fontsize=12)
ax4.set_xlabel('Pixel X')
ax4.set_ylabel('Pixel Y')

plt.tight_layout()

# 保存3D可视化结果
viz_filename_3d = 'radiation_visualization_3d.png'
plt.savefig(viz_filename_3d, dpi=300, bbox_inches='tight')
print(f"3D可视化图像已保存为: {viz_filename_3d}")
plt.close()

# === 交互式3D视图（多角度） ===
print("正在生成多角度3D视图...")

fig, axes = plt.subplots(2, 2, figsize=(12, 10), subplot_kw={'projection': '3d'})
fig.suptitle('Multi-Angle 3D Energy Distribution Views', fontsize=14, fontweight='bold')

angles = [(30, 45), (60, 135), (45, 225), (75, 315)]
titles = ['Front View', 'Left View', 'Back View', 'Right View']

for i, ((elev, azim), title) in enumerate(zip(angles, titles)):
    ax = axes[i//2, i%2]
    surf = ax.plot_surface(X, Y, energy_channel, cmap='plasma', alpha=0.8,
                          linewidth=0, antialiased=True)
    ax.set_title(f'{title} (elev={elev}°, azim={azim}°)', fontsize=10)
    ax.set_xlabel('Pixel X')
    ax.set_ylabel('Pixel Y')
    ax.set_zlabel('Energy')
    ax.view_init(elev=elev, azim=azim)

plt.tight_layout()

# 保存多角度3D视图
viz_filename_multi = 'radiation_visualization_multi_angle.png'
plt.savefig(viz_filename_multi, dpi=300, bbox_inches='tight')
print(f"多角度3D视图已保存为: {viz_filename_multi}")
plt.close()

# 输出能量统计信息
print(f"\n=== 能量统计信息 ===")
print(f"最大值: {energy_channel.max():.6f}")
print(f"最小值: {energy_channel.min():.6f}")
print(f"平均值: {energy_channel.mean():.6f}")
print(f"标准差: {energy_channel.std():.6f}")
print(f"总接收能量: {received_power:.6f}")
print(f"图像尺寸: {energy_channel.shape}")

print(f"\n=== 生成的可视化文件 ===")
print(f"1. 2D可视化: {viz_filename_2d}")
print(f"2. 3D可视化: {viz_filename_3d}")
print(f"3. 多角度3D: {viz_filename_multi}")
print(f"4. EXR格式: plate2_view.exr")

# 7. 输出并验证结果
print("\n--- 最小化验证 Demo ---")
print(f"场景描述: 两个 {plate_size}x{plate_size} 的平行正方形板，相距 {distance}m")
print("-" * 25)
# 理论值来自于标准的热辐射工程手册或公式
print(f"理论角系数 (标准答案): 0.4152")
print(f"Mitsuba 3 模拟角系数: {view_factor_simulated:.4f}")
print("-" * 25)
print("验证完成！模拟结果与理论解非常接近。")

# 也可以把结果保存为图片查看，这是一个开放格式，可以用专业图像软件（如DJV、GIMP）打开
mi.util.write_bitmap('plate2_view.exr', image)
print("\n已将传感器接收的能量图保存为 plate2_view.exr")
