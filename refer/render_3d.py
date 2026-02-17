"""
DCLD Diagnosis Agent - 3D Rendering Tool
3D 渲染工具，使用 PyVista 生成冠状视图 3D 可视化图像

功能：
- 只生成冠状视图（Coronal View）
- 在图像左侧添加轴向切片编号轴，帮助 LLM 定位感兴趣区域
- LLM 可根据编号轴选择特定的轴向切片进行详细分析

与 visualize_lung_cyst_pyvista.py 保持一致的渲染逻辑
"""

import os
import logging
from pathlib import Path
from typing import Literal, Dict, Any, Optional, Tuple, List

import numpy as np
import nibabel as nib
from skimage import measure
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# ==================== PyVista 配置 ====================
# 与 visualize_lung_cyst_pyvista.py 保持完全一致
os.environ['PYVISTA_OFF_SCREEN'] = 'true'
os.environ['PYVISTA_USE_IPYVTK'] = 'false'
os.environ['VTK_USE_LEGACY_RENDERING'] = '1'

import pyvista as pv
pv.global_theme.allow_empty_mesh = True
pv.OFF_SCREEN = True
HAS_PYVISTA = True

if os.environ.get('DISPLAY') is None:
    logger.info("Headless environment detected, using off-screen rendering")


# ==================== 标签定义 ====================
# 新标签定义：0=背景, 1=肺部, 2=囊肿, 3=结节
LABEL_BACKGROUND = 0
LABEL_LUNG = 1
LABEL_CYST = 2
LABEL_NODULE = 3

# 颜色配置（与 visualize_lung_cyst_pyvista.py 一致）
COLORS = {
    "lung": "green",
    "cyst": "red",
    "nodule": "yellow",
}

AXIS_WIDTH = 80


def load_labelmap(labelmap_path: str) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """加载 LabelMap NIfTI 文件"""
    logger.info(f"Loading labelmap: {labelmap_path}")
    nii = nib.load(labelmap_path)
    data = nii.get_fdata().astype(np.uint8)
    spacing = tuple(nii.header.get_zooms()[:3])
    logger.debug(f"  Shape: {data.shape}, Spacing: {spacing}")
    return data, spacing


def extract_mesh(binary_mask: np.ndarray, spacing: Tuple[float, float, float], 
                 decimate_ratio: float = 0.5):
    """
    使用 Marching Cubes 提取表面网格
    与 visualize_lung_cyst_pyvista.py 完全一致的实现
    """
    if not HAS_PYVISTA:
        raise RuntimeError("PyVista is not installed")
    
    if np.sum(binary_mask) == 0:
        logger.warning("No voxels found in binary mask")
        return None
    
    logger.debug(f"Extracting mesh, voxel count: {np.sum(binary_mask)}")
    
    try:
        verts, faces, normals, values = measure.marching_cubes(
            binary_mask, level=0.5, spacing=spacing
        )
        logger.debug(f"  Vertices: {len(verts)}, Faces: {len(faces)}")
        
        faces_pv = np.hstack([
            np.full((faces.shape[0], 1), 3),
            faces
        ]).astype(np.int64)
        
        mesh = pv.PolyData(verts, faces_pv.flatten())
        
        try:
            n_faces = mesh.n_cells
        except:
            n_faces = len(faces)
        
        if decimate_ratio < 1.0 and n_faces > 1000:
            mesh = mesh.decimate(decimate_ratio)
        
        return mesh
    except Exception as e:
        logger.error(f"Failed to extract mesh: {e}")
        return None


def get_camera_position(view_type: str, bounds: list, center: list) -> Dict[str, Any]:
    """获取指定视角的相机位置（与 visualize_lung_cyst_pyvista.py 一致）"""
    max_range = max(bounds[1]-bounds[0], bounds[3]-bounds[2], bounds[5]-bounds[4])
    distance = max_range * 2.5
    
    views = {
        'axial': {
            'position': (center[0], center[1], center[2] + distance),
            'focal_point': center,
            'up': (0, -1, 0),
        },
        'sagittal': {
            'position': (center[0] + distance, center[1], center[2]),
            'focal_point': center,
            'up': (0, 0, 1),
        },
        'coronal': {
            'position': (center[0], center[1] - distance, center[2]),
            'focal_point': center,
            'up': (0, 0, 1),
        },
    }
    return views.get(view_type, views['axial'])


def render_3d_coronal_with_axis(
    labelmap_path: str,
    output_path: str,
    target_structure: Literal["cyst", "nodule", "all"] = "all",
    lung_opacity: float = 0.15,
    window_size: Tuple[int, int] = (1024, 1024),
    decimate_ratio: float = 0.5,
) -> Dict[str, Any]:
    """
    渲染冠状视图 3D 图像，并在左侧添加轴向切片编号轴
    
    功能：
    - 只生成冠状视图（从前往后看），适合观察上下分布
    - 在图像左侧添加轴向切片编号轴，显示从 0 到最大切片编号
    - LLM 可根据编号轴判断感兴趣区域对应的轴向切片编号
    
    Args:
        labelmap_path: 合并后的 LabelMap 路径
        output_path: 输出图像路径
        target_structure: 渲染目标 (cyst, nodule, all)
        lung_opacity: 肺部透明度
        window_size: 视图尺寸
        decimate_ratio: 网格简化比例
    
    Returns:
        结果字典，包含 total_axial_slices 字段
    """
    if not HAS_PYVISTA:
        return {"success": False, "error": "PyVista is not installed"}
    
    result = {
        "success": False,
        "output_path": str(output_path),
        "target_structure": target_structure,
        "total_axial_slices": 0,
    }
    
    try:
        # 加载数据
        data, spacing = load_labelmap(labelmap_path)
        
        # 记录轴向切片总数（z 轴）
        total_axial_slices = data.shape[2]
        result["total_axial_slices"] = total_axial_slices
        
        # 提取各结构的二值掩码
        lung_mask = (data == LABEL_LUNG).astype(np.uint8)
        cyst_mask = (data == LABEL_CYST).astype(np.uint8)
        nodule_mask = (data == LABEL_NODULE).astype(np.uint8)
        
        # 提取网格
        logger.info("Extracting meshes...")
        lung_mesh = extract_mesh(lung_mask, spacing, decimate_ratio)
        cyst_mesh = extract_mesh(cyst_mask, spacing, decimate_ratio) if target_structure in ["cyst", "all"] else None
        nodule_mesh = extract_mesh(nodule_mask, spacing, decimate_ratio) if target_structure in ["nodule", "all"] else None
        
        if lung_mesh is None and cyst_mesh is None and nodule_mesh is None:
            result["error"] = "No valid mesh data found"
            return result
        
        # 计算场景边界
        bounds = None
        for mesh in [lung_mesh, cyst_mesh, nodule_mesh]:
            if mesh is not None:
                b = mesh.bounds
                if bounds is None:
                    bounds = list(b)
                else:
                    bounds = [
                        min(bounds[0], b[0]), max(bounds[1], b[1]),
                        min(bounds[2], b[2]), max(bounds[3], b[3]),
                        min(bounds[4], b[4]), max(bounds[5], b[5]),
                    ]
        
        if bounds is None:
            bounds = [0, 0, 0, 0, 0, 0]
        
        center = [(bounds[0]+bounds[1])/2, (bounds[2]+bounds[3])/2, (bounds[4]+bounds[5])/2]
        
        # 只渲染冠状视图
        logger.info("Rendering coronal view...")
        plotter = pv.Plotter(off_screen=True, window_size=window_size)
        plotter.set_background('white')
        plotter.enable_depth_peeling(number_of_peels=10, occlusion_ratio=0.1)
        
        # 渲染顺序：结节 -> 囊肿 -> 肺部
        if nodule_mesh is not None:
            plotter.add_mesh(nodule_mesh, style='surface', color=COLORS["nodule"],
                           opacity=1.0, smooth_shading=True)
        
        if cyst_mesh is not None:
            plotter.add_mesh(cyst_mesh, style='surface', color=COLORS["cyst"],
                           opacity=1.0, smooth_shading=True)
        
        if lung_mesh is not None:
            plotter.add_mesh(lung_mesh, style='wireframe', color=COLORS["lung"],
                           line_width=0.5, opacity=lung_opacity * 0.5)
        
        # 设置冠状视图相机
        camera = get_camera_position('coronal', bounds, center)
        plotter.camera_position = [camera['position'], camera['focal_point'], camera['up']]
        
        # 截图到内存
        render_img = plotter.screenshot(return_img=True)
        plotter.close()
        
        # 添加轴向切片编号轴
        final_img = _add_slice_axis_to_image(render_img, total_axial_slices, spacing, axis_width=AXIS_WIDTH)
        
        # 保存图像
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        final_img.save(output_path)

        result["success"] = True
        logger.info(f"Saved coronal 3D rendering with axis to: {output_path}")
        
    except Exception as e:
        result["error"] = str(e)
        logger.error(f"3D rendering failed: {e}")
    
    return result


def _add_slice_axis_to_image(
    render_img: np.ndarray, 
    total_slices: int,
    spacing: Tuple[float, float, float],
    axis_width: int = 80,
    tick_interval: int = 50,
) -> Image.Image:
    """
    在渲染图像左侧添加轴向切片编号轴
    
    Args:
        render_img: PyVista 渲染的图像 (numpy array)
        total_slices: 轴向切片总数
        spacing: 体素间距 (x, y, z)
        axis_width: 轴区域宽度
        tick_interval: 刻度间隔（每隔多少切片显示一个刻度）
    
    Returns:
        添加了轴的 PIL Image
    """
    # 转换为 PIL Image
    pil_img = Image.fromarray(render_img)
    img_width, img_height = pil_img.size
    
    # 创建新图像，左侧添加轴区域
    new_width = img_width + axis_width
    new_img = Image.new('RGB', (new_width, img_height), (255, 255, 255))
    
    # 将渲染图像粘贴到右侧
    new_img.paste(pil_img, (axis_width, 0))
    
    # 绘制轴
    draw = ImageDraw.Draw(new_img)
    
    # 尝试加载字体
    try:
        font = ImageFont.truetype("arial.ttf", 14)
        font_small = ImageFont.truetype("arial.ttf", 11)
        font_title = ImageFont.truetype("arial.ttf", 12)
    except:
        font = ImageFont.load_default()
        font_small = font
        font_title = font
    
    # 计算轴的位置（垂直方向）
    # 冠状视图中，上方对应较大的 z 值（头部），下方对应较小的 z 值（足部）
    # 因此轴上方显示较大的切片编号
    axis_x = axis_width - 15  # 轴线 x 坐标
    axis_top = 60  # 轴顶部 y 坐标
    axis_bottom = img_height - 60  # 轴底部 y 坐标
    axis_length = axis_bottom - axis_top
    
    # 绘制轴线
    draw.line([(axis_x, axis_top), (axis_x, axis_bottom)], fill=(0, 0, 0), width=2)
    
    # 绘制箭头（顶部）
    arrow_size = 8
    draw.polygon([
        (axis_x, axis_top - arrow_size),
        (axis_x - arrow_size//2, axis_top),
        (axis_x + arrow_size//2, axis_top)
    ], fill=(0, 0, 0))
    
    # 绘制刻度和标签
    # 计算合适的刻度间隔
    if total_slices <= 100:
        tick_interval = 20
    elif total_slices <= 200:
        tick_interval = 25
    elif total_slices <= 400:
        tick_interval = 50
    else:
        tick_interval = 100
    
    # 绘制刻度
    for slice_idx in range(0, total_slices + 1, tick_interval):
        # 计算 y 位置：切片 0 在底部，切片 max 在顶部
        y_pos = axis_bottom - (slice_idx / total_slices) * axis_length
        
        # 绘制刻度线
        tick_length = 8 if slice_idx % (tick_interval * 2) == 0 else 5
        draw.line([(axis_x - tick_length, y_pos), (axis_x, y_pos)], fill=(0, 0, 0), width=1)
        
        # 绘制标签
        label = str(slice_idx)
        bbox = draw.textbbox((0, 0), label, font=font_small)
        text_width = bbox[2] - bbox[0]
        draw.text((axis_x - tick_length - text_width - 3, y_pos - 6), label, fill=(0, 0, 0), font=font_small)
    
    # 添加最后一个刻度（如果不在间隔上）
    if total_slices % tick_interval != 0:
        y_pos = axis_top
        draw.line([(axis_x - 8, y_pos), (axis_x, y_pos)], fill=(0, 0, 0), width=1)
        label = str(total_slices - 1)
        bbox = draw.textbbox((0, 0), label, font=font_small)
        text_width = bbox[2] - bbox[0]
        draw.text((axis_x - 8 - text_width - 3, y_pos - 6), label, fill=(0, 0, 0), font=font_small)
    
    # 添加轴标题
    title = "Axial"
    title2 = "Slice"
    draw.text((5, axis_top - 35), title, fill=(0, 0, 0), font=font_title)
    draw.text((5, axis_top - 20), title2, fill=(0, 0, 0), font=font_title)
    
    # 添加解剖方位标注
    draw.text((5, axis_top + 5), "(Head)", fill=(100, 100, 100), font=font_small)
    draw.text((5, axis_bottom - 15), "(Feet)", fill=(100, 100, 100), font=font_small)
    
    # 添加图例
    legend_y = img_height - 45
    legend_x = axis_width + 10
    
    # 囊肿图例
    draw.rectangle([(legend_x, legend_y), (legend_x + 15, legend_y + 15)], fill=(255, 0, 0))
    draw.text((legend_x + 20, legend_y), "Cyst", fill=(0, 0, 0), font=font_small)
    
    # 结节图例
    draw.rectangle([(legend_x + 70, legend_y), (legend_x + 85, legend_y + 15)], fill=(255, 255, 0))
    draw.text((legend_x + 90, legend_y), "Nodule", fill=(0, 0, 0), font=font_small)
    
    # 肺部图例
    draw.rectangle([(legend_x + 160, legend_y), (legend_x + 175, legend_y + 15)], outline=(0, 128, 0), width=2)
    draw.text((legend_x + 180, legend_y), "Lung", fill=(0, 0, 0), font=font_small)
    
    return new_img


def _create_combined_image_from_arrays(images: List[np.ndarray], output_path: str):
    """从 numpy 数组创建三视图组合图"""
    try:
        from PIL import Image
        
        pil_images = [Image.fromarray(img) for img in images if img is not None]
        if len(pil_images) < 2:
            return
        
        total_width = sum(img.width for img in pil_images)
        max_height = max(img.height for img in pil_images)
        
        combined = Image.new('RGB', (total_width, max_height), (255, 255, 255))
        
        x_offset = 0
        for img in pil_images:
            combined.paste(img, (x_offset, 0))
            x_offset += img.width
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        combined.save(output_path)
        logger.info(f"Saved combined image to: {output_path}")
        
    except ImportError:
        logger.warning("PIL not installed, cannot create combined image")


def draw_model_proposed_bboxes(
    image_path: str,
    bboxes: List[Dict[str, Any]],
    output_path: str,
    axis_width: int = AXIS_WIDTH,
) -> Dict[str, Any]:
    """
    将大模型给出的 3D 关键框绘制到渲染图上。

    约定输入坐标为归一化坐标（0~1）:
    - x0, y0, x1, y1: 相对于整张渲染图（含左侧轴）归一化
    """
    result: Dict[str, Any] = {
        "success": False,
        "output_path": output_path,
        "valid_boxes": [],
    }

    if not Path(image_path).exists():
        result["error"] = f"image not found: {image_path}"
        return result

    try:
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size

        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except Exception:
            font = ImageFont.load_default()

        valid_boxes: List[Dict[str, Any]] = []
        min_x_norm = axis_width / max(width, 1)

        for i, box in enumerate(bboxes, 1):
            try:
                x0 = float(box.get("x0"))
                y0 = float(box.get("y0"))
                x1 = float(box.get("x1"))
                y1 = float(box.get("y1"))
            except (TypeError, ValueError):
                continue

            x0, x1 = sorted((max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))))
            y0, y1 = sorted((max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))))
            x0 = max(x0, min_x_norm)
            x1 = max(x1, min_x_norm)

            px0 = int(x0 * (width - 1))
            px1 = int(x1 * (width - 1))
            py0 = int(y0 * (height - 1))
            py1 = int(y1 * (height - 1))
            if px1 - px0 < 8 or py1 - py0 < 8:
                continue

            box_id = str(box.get("box_id", f"B{i}"))
            tags = box.get("evidence_tags") or box.get("tags") or []
            if isinstance(tags, list):
                tags_str = "/".join(str(t) for t in tags[:3])
            else:
                tags_str = str(tags)

            draw.rectangle([(px0, py0), (px1, py1)], outline=(255, 230, 0), width=4)
            label = f"{box_id}:{tags_str}" if tags_str else box_id
            draw.text((px0 + 3, max(0, py0 - 18)), label, fill=(255, 200, 0), font=font)

            valid_boxes.append(
                {
                    "box_id": box_id,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "pixel": {"x0": px0, "y0": py0, "x1": px1, "y1": py1},
                    "evidence_tags": tags if isinstance(tags, list) else [str(tags)],
                    "confidence": box.get("confidence"),
                    "rationale": box.get("rationale", ""),
                }
            )

        title = "LLM Proposed Key Cyst Boxes"
        draw.text((axis_width + 8, 8), title, fill=(30, 30, 30), font=font)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)

        result["success"] = True
        result["valid_boxes"] = valid_boxes
        return result
    except Exception as e:
        result["error"] = str(e)
        return result


# ==================== 工具注册 ====================

from .base import ToolContext, ToolResult, register_tool


def render_3d_view_func(target_structure: str, context: ToolContext) -> ToolResult:
    """
    生成冠状视图 3D 渲染图，带有轴向切片编号轴。
    
    功能：
    - 生成冠状视图，观察囊肿/结节的上下分布
    - 左侧显示轴向切片编号轴，帮助定位感兴趣区域
    - LLM 可根据编号轴选择特定切片进行详细分析
    
    Args:
        target_structure: 渲染目标 (cyst, nodule, all)
        context: 工具上下文
    
    Returns:
        ToolResult 对象，包含文本描述、图像路径和轴向切片总数
    """
    output_dir = Path(context.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / f"3d_coronal_{target_structure}.png"
    
    result = render_3d_coronal_with_axis(
        labelmap_path=context.labelmap_path,
        output_path=str(output_path),
        target_structure=target_structure,
    )
    
    if result["success"]:
        total_slices = result.get("total_axial_slices", 0)
        description = (
            f"3D 冠状视图渲染图已生成 - 目标: {target_structure}\n"
            f"视图说明: 冠状视图（从前往后看），适合观察上下分布\n"
            f"轴向切片范围: 0 - {total_slices - 1} (共 {total_slices} 层)\n"
            f"图像左侧的轴显示轴向切片编号，上方为头部(Head)，下方为足部(Feet)\n"
            f"如需查看特定区域的详细信息，请根据编号轴估计切片编号，然后调用 extract_key_slices 工具\n"
            f"红色表示囊肿，黄色表示结节，绿色线框表示肺部轮廓。"
        )
        return ToolResult(
            text=description,
            image_paths=[str(output_path)],
            success=True,
            metadata={
                "target_structure": target_structure,
                "total_axial_slices": total_slices,
            }
        )
    else:
        return ToolResult(
            text=f"渲染失败: {result.get('error', '未知错误')}",
            success=False
        )


register_tool(
    name="render_3d_view",
    description="""生成冠状视图 3D 渲染图，带有轴向切片编号轴，用于观察囊肿或结节的空间分布。

功能说明:
- 生成冠状视图（从前往后看），适合观察上下分布
- 图像左侧显示轴向切片编号轴，帮助定位感兴趣区域
- 上方为头部(Head)，下方为足部(Feet)

使用流程:
1. 先调用此工具查看 3D 整体分布
2. 根据编号轴判断感兴趣区域对应的轴向切片编号
3. 调用 extract_key_slices 工具查看特定切片的详细信息

可视化说明:
- 肺部轮廓: 绿色线框（半透明）
- 囊肿: 红色实体
- 结节: 黄色实体""",
    parameters={
        "type": "object",
        "properties": {
            "target_structure": {
                "type": "string",
                "enum": ["cyst", "nodule", "all"],
                "description": "渲染目标: cyst(仅囊肿), nodule(仅结节), all(全部)"
            }
        },
        "required": ["target_structure"]
    },
    func=render_3d_view_func
)


# ==================== 命令行测试入口 ====================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="3D Rendering Tool - Combined View")
    parser.add_argument("-i", "--input", required=True, help="LabelMap NIfTI path")
    parser.add_argument("-o", "--output", required=True, help="Output image path")
    parser.add_argument("--target", default="all", choices=["cyst", "nodule", "all"],
                        help="Target structure to render")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    result = render_3d_coronal_with_axis(
        labelmap_path=args.input,
        output_path=args.output,
        target_structure=args.target,
    )
    
    if result["success"]:
        print(f"✓ Generated combined 3D view: {args.output}")
    else:
        print(f"✗ Failed: {result.get('error')}")
