# -*- coding: utf-8 -*-
"""
Общие утилиты для подготовки геоданных в preparation/.
Вынесено из make_water_contour.py, make_glaciers_contour.py, make_forest_contour.py
для устранения дублирования.
"""
import os
import logging
import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

logger = logging.getLogger(__name__)


def bbox_cache_path(prefix: str, min_lon: float, min_lat: float,
                     max_lon: float, max_lat: float) -> str:
    """Формирует путь к кеш-файлу на основе bounding box."""
    cache_dir = "cache"
    os.makedirs(cache_dir, exist_ok=True)
    bbox_str = f"{min_lon:.4f}_{min_lat:.4f}_{max_lon:.4f}_{max_lat:.4f}"
    return os.path.join(cache_dir, f"{prefix}_{bbox_str}.geojson")


def load_from_cache(cache_path: str, wgs84_crs: str = "EPSG:4326") -> gpd.GeoDataFrame | None:
    """Пытается загрузить данные из кеш-файла."""
    if os.path.exists(cache_path):
        logger.info(f"Загрузка из кеша: {cache_path}")
        try:
            gdf = gpd.read_file(cache_path)
            if gdf.crs is None:
                gdf.set_crs(wgs84_crs, inplace=True)
            logger.info(f"Загружено {len(gdf)} объектов из кеша")
            return gdf
        except Exception as e:
            logger.warning(f"Не удалось прочитать кеш {cache_path}: {e}")
    return None


def save_to_cache(gdf: gpd.GeoDataFrame, cache_path: str, wgs84_crs: str = "EPSG:4326"):
    """Сохраняет данные в кеш-файл."""
    logger.info(f"Сохранение в кеш: {cache_path}")
    try:
        if gdf.crs is None:
            gdf.set_crs(wgs84_crs, inplace=True)
        gdf.to_file(cache_path, driver='GeoJSON')
    except Exception as e:
        logger.warning(f"Не удалось сохранить кеш {cache_path}: {e}")


def get_contour_bounds(contour_file: str = "contour.geojson",
                       wgs84_crs: str = "EPSG:4326") -> tuple:
    """
    Получает границы из файла контура.
    
    Возвращает:
      (contour_gdf, bounds) — GeoDataFrame с контуром и массив границ
    """
    logger.info(f"Загрузка контура из {contour_file}")
    contour_gdf = gpd.read_file(contour_file)
    if contour_gdf.crs != wgs84_crs:
        logger.info(f"Преобразование контура из {contour_gdf.crs} в {wgs84_crs}")
        contour_gdf = contour_gdf.to_crs(wgs84_crs)
    bounds = contour_gdf.total_bounds
    logger.info(f"Границы контура: min_lon={bounds[0]:.4f}, min_lat={bounds[1]:.4f}, "
                f"max_lon={bounds[2]:.4f}, max_lat={bounds[3]:.4f}")
    return contour_gdf, bounds


def filter_by_contour(gdf: gpd.GeoDataFrame, contour_gdf: gpd.GeoDataFrame,
                      label: str = "объектов") -> gpd.GeoDataFrame:
    """
    Фильтрует объекты, оставляя только те, что пересекают контур,
    и обрезает их по границам контура.
    
    Параметры:
      gdf: GeoDataFrame с объектами
      contour_gdf: GeoDataFrame с контуром
      label: название объектов для логов (напр. "водных", "ледников")
    
    Возвращает:
      GeoDataFrame с отфильтрованными и обрезанными объектами
    """
    logger.info(f"Фильтрация {label} по контуру")
    contour_geometry = contour_gdf.geometry.iloc[0]
    intersecting = gdf[gdf.intersects(contour_geometry)]
    logger.info(f"Найдено {len(intersecting)} {label}, пересекающих контур")
    filtered = intersecting.copy()
    filtered['geometry'] = intersecting['geometry'].intersection(contour_geometry)
    filtered = filtered[~filtered.geometry.is_empty]
    filtered = filtered[~filtered.geometry.isna()]
    logger.info(f"После обрезки: {len(filtered)} {label} внутри контура")
    return filtered


def generalize_geometries(gdf: gpd.GeoDataFrame,
                         buffer_size: float = 0.0,
                         min_area: float = 0.0,
                         simplify_tolerance: float = 0.0,
                         smooth_iterations: int = 0) -> gpd.GeoDataFrame:
    """
    Обобщает геометрии: объединяет близкие/пересекающиеся полигоны в один,
    сглаживает рваные границы, удаляет мелкие фрагменты и упрощает контур.
    
    Алгоритм:
      1. Объединение всех геометрий в одну (dissolve)
      2. Положительный буфер → отрицательный буфер (buffer-in/buffer-out)
      3. Удаление полигонов меньше min_area
      4. Упрощение (Дуглас-Пекер)
      5. Сглаживание Chaikin (smooth_iterations)
    """
    logger.info(f"Обобщение геометрий: buffer={buffer_size}, "
                f"min_area={min_area}, simplify={simplify_tolerance}, "
                f"smooth={smooth_iterations}")
    if gdf.empty:
        return gdf
    
    merged = unary_union(list(gdf.geometry))
    logger.info(f"После объединения: {len(merged.geoms) if hasattr(merged, 'geoms') else 1} компонент(ов)")
    
    if buffer_size > 0:
        merged = merged.buffer(buffer_size).buffer(-buffer_size)
        merged = merged.simplify(0)
    
    if min_area > 0:
        if hasattr(merged, 'geoms'):
            kept = [g for g in merged.geoms if g.area >= min_area]
            merged = type(merged)(kept) if kept else merged.__class__()
        elif merged.area < min_area:
            merged = merged.__class__()
    
    if simplify_tolerance > 0:
        merged = merged.simplify(simplify_tolerance, preserve_topology=True)
    
    if smooth_iterations > 0:
        merged = smooth_geometry_chaikin(merged, iterations=smooth_iterations)
    
    if hasattr(merged, 'geoms'):
        geometries = [g for g in merged.geoms if not g.is_empty]
    else:
        geometries = [merged] if not merged.is_empty else []
    
    logger.info(f"После обобщения: {len(geometries)} связных кластер(ов)")
    return gpd.GeoDataFrame({'geometry': geometries}, crs=gdf.crs)


def smooth_geometry_chaikin(geometry, iterations=3):
    """
    Сглаживает геометрию алгоритмом Chaikin (векторизованно через numpy).
    
    На каждой итерации каждая вершина заменяется двумя точками,
    лежащими на 1/4 и 3/4 отрезка между соседними вершинами.
    """
    def _smooth_ring_np(ring_coords):
        """Векторизованное сглаживание одного кольца через numpy."""
        coords = np.array(ring_coords, dtype=float)
        if len(coords) < 4:
            return coords.tolist()
        
        for _ in range(iterations):
            n = len(coords) - 1  # последняя = первой (замкнутое)
            p0 = coords[:n]       # (n, 2)
            p1 = np.roll(coords[:n], -1, axis=0)  # следующая вершина
            
            # Точка на 1/4: 0.75*p0 + 0.25*p1
            q = 0.75 * p0 + 0.25 * p1
            # Точка на 3/4: 0.25*p0 + 0.75*p1
            r = 0.25 * p0 + 0.75 * p1
            
            # Чередуем q, r для каждого сегмента
            new_coords = np.empty((n * 2, 2), dtype=float)
            new_coords[0::2] = q
            new_coords[1::2] = r
            # Замыкаем
            new_coords = np.vstack([new_coords, new_coords[0:1]])
            coords = new_coords
        
        return coords.tolist()
    
    def _smooth_polygon(poly):
        exterior = _smooth_ring_np(poly.exterior.coords)
        interiors = [_smooth_ring_np(ring.coords) for ring in poly.interiors]
        return Polygon(exterior, interiors)
    
    if hasattr(geometry, 'geoms'):
        smoothed = [_smooth_polygon(g) for g in geometry.geoms if not g.is_empty]
        return MultiPolygon(smoothed) if smoothed else geometry
    else:
        return _smooth_polygon(geometry)
