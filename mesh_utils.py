"""
Общие векторизованные функции для построения 3D-мешей через trimesh + numpy.
Замена медленным Python-циклам из numpy-stl.
"""
import os

import numpy as np
import trimesh
from shapely.geometry import Polygon, Point


def triangulate_polygon(polygon: Polygon) -> tuple:
    """
    Триангулирует shapely.Polygon через trimesh.
    
    Возвращает (vertices, faces):
      - vertices: np.ndarray (N, 2) — 2D-координаты вершин
      - faces: np.ndarray (M, 3) — индексы треугольников
    
    Использует mapbox-earcut (через trimesh.creation.triangulate_polygon).
    Если earcut недоступен — fallback на scipy.spatial.Delaunay с фильтрацией
    треугольников по центроиду внутри полигона.
    """
    # Попытка через trimesh.creation.triangulate_polygon
    try:
        v, f = trimesh.creation.triangulate_polygon(polygon)
        # triangulate_polygon может вернуть 3D-вершины — берём первые 2 координаты
        if v.shape[1] == 3:
            v = v[:, :2]
        return v, f
    except Exception:
        pass
    
    # Fallback: scipy.Delaunay + фильтрация по центроиду
    from scipy.spatial import Delaunay
    coords = np.array(polygon.exterior.coords[:-1])
    # Добавляем точки внутренних контуров (дыры)
    for ring in polygon.interiors:
        coords = np.vstack([coords, np.array(ring.coords[:-1])])
    
    tri = Delaunay(coords)
    faces = []
    for simplex in tri.simplices:
        cx, cy = coords[simplex].mean(axis=0)
        if polygon.contains(Point(cx, cy)):
            faces.append(simplex)
    return coords, np.array(faces)


def boundary_edges_from_faces(faces: np.ndarray) -> np.ndarray:
    """
    Векторизованный поиск граничных рёбер (принадлежащих ровно одному треугольнику).
    
    Параметры:
      faces: np.ndarray (M, 3) — индексы треугольников
    
    Возвращает:
      np.ndarray (K, 2) — массив граничных рёбер (пары индексов вершин)
    
    Реализация через numpy (без Python-циклов):
      1. Собрать все рёбра (3 на треугольник) как (M*3, 2)
      2. Отсортировать каждую пару (min, max) для канонизации
      3. np.unique(return_counts=True) — рёбра с count==1 граничные
    """
    # Все рёбра: (0,1), (1,2), (2,0) для каждого треугольника
    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]],
    ])
    # Канонизация: (min, max)
    edges = np.sort(edges, axis=1)
    # Уникальные рёбра + счётчик
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    # Граничные — count == 1
    boundary = unique_edges[counts == 1]
    return boundary


def build_volume_mesh(top_xy: np.ndarray, top_z: np.ndarray,
                      bottom_z: np.ndarray, faces: np.ndarray,
                      boundary_edges: np.ndarray = None) -> trimesh.Trimesh:
    """
    Собирает замкнутый объёмный меш: верхняя поверхность + нижняя + боковые стены.
    Всё векторизовано через numpy без Python-циклов по граням.
    
    Параметры:
      top_xy: np.ndarray (N, 2) — 2D-координаты вершин (общие для верха и низа)
      top_z: np.ndarray (N,) — высоты верхней поверхности
      bottom_z: np.ndarray (N,) — высоты нижней поверхности (скаляр или массив)
      faces: np.ndarray (M, 3) — индексы треугольников верхней поверхности
      boundary_edges: np.ndarray (K, 2) — граничные рёбра для стен.
                      Если None — вычисляются через boundary_edges_from_faces(faces).
    
    Возвращает:
      trimesh.Trimesh — замкнутый объёмный меш
    
    Логика:
      - Верхние вершины: (x, y, top_z[i]) — индексы 0..N-1
      - Нижние вершины: (x, y, bottom_z[i]) — индексы N..2N-1
      - Верхние грани: faces (CCW, нормаль +Z)
      - Нижние грани: faces с инверсией (CW, нормаль -Z) + смещение N
      - Боковые стены: для каждого граничного ребра (v1, v2) — 2 треугольника
        [v1, v2, N+v1] и [v2, N+v2, N+v1]
    """
    n = len(top_xy)
    
    # bottom_z может быть скаляром
    bottom_z = np.full(n, bottom_z) if np.isscalar(bottom_z) else np.asarray(bottom_z)
    
    # Вершины: верхние + нижние
    top_vertices = np.column_stack([top_xy, top_z])
    bottom_vertices = np.column_stack([top_xy, bottom_z])
    all_vertices = np.vstack([top_vertices, bottom_vertices])
    
    # Граничные рёбра
    if boundary_edges is None:
        boundary_edges = boundary_edges_from_faces(faces)
    
    # Верхние грани (CCW)
    top_faces = faces.copy()
    
    # Нижние грани (инвертированные + смещение N)
    bottom_faces = faces[:, [0, 2, 1]] + n
    
    # Боковые стены (векторизованно)
    v1 = boundary_edges[:, 0]
    v2 = boundary_edges[:, 1]
    wall_faces_1 = np.column_stack([v1, v2, v1 + n])
    wall_faces_2 = np.column_stack([v2, v2 + n, v1 + n])
    
    all_faces = np.vstack([top_faces, bottom_faces, wall_faces_1, wall_faces_2])
    
    mesh = trimesh.Trimesh(vertices=all_vertices, faces=all_faces, process=False)
    return mesh


def combine_meshes(meshes: list) -> trimesh.Trimesh:
    """
    Объединяет список trimesh.Trimesh в один меш.
    Замена ручным циклам combined_stl из myLib.py.
    
    Параметры:
      meshes: список trimesh.Trimesh (пустые отбрасываются)
    
    Возвращает:
      trimesh.Trimesh — объединённый меш
    """
    meshes = [m for m in meshes if m is not None and len(m.vertices) > 0]
    if not meshes:
        return trimesh.Trimesh()
    return trimesh.util.concatenate(meshes)


def save_stl(mesh: trimesh.Trimesh, filename: str):
    """Сохраняет trimesh.Trimesh в STL файл."""
    parent = os.path.dirname(filename)
    if parent:
        os.makedirs(parent, exist_ok=True)
    mesh.export(filename)


def vertices_faces_to_trimesh(vertices: np.ndarray, faces: np.ndarray) -> trimesh.Trimesh:
    """
    Преобразует вершины и грани в trimesh.Trimesh.
    Замена vertices_faces_to_mesh из myLib.py.
    
    Параметры:
      vertices: np.ndarray (N, 3) или (N, 2) — если 2D, z=0
      faces: np.ndarray (M, 3) — индексы
    
    Возвращает:
      trimesh.Trimesh или None если пусто
    """
    if vertices is None or faces is None or len(vertices) == 0 or len(faces) == 0:
        return None
    vertices = np.asarray(vertices, dtype=float)
    if vertices.shape[1] == 2:
        vertices = np.column_stack([vertices, np.zeros(len(vertices))])
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces, dtype=int), process=False)
